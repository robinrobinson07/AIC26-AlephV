from __future__ import annotations

import bisect
import difflib
import itertools
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from data_processing.video.keyframes import load_keyframes
from .lexical import BM25Index
from .query import ObjectConstraint, QuerySpec
from data_processing.ocr.search import OCRSearchHit, OCRSearchIndex
from data_processing.visual.embeddings import SigLIP2Encoder, l2_normalize


def _load_jsonl(path: Path | None) -> List[Dict[str, Any]]:
    if not path or not Path(path).exists():
        return []
    out: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict):
                    out.append(row)
    return out


def _minmax(x: Dict[int, float]) -> Dict[int, float]:
    if not x:
        return {}
    vals = np.asarray(list(x.values()), dtype=np.float32)
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo < 1e-9:
        return {k: 1.0 for k in x}
    return {k: (float(v) - lo) / (hi - lo) for k, v in x.items()}


def choose_search_device(requested: str = "auto"):
    import torch
    requested = str(requested or "auto").lower()
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA search requested but torch.cuda.is_available() is False")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def exact_topk_chunked(
    emb: np.ndarray,
    query_vec: np.ndarray,
    k: int,
    *,
    device: str | object = "auto",
    chunk_size: int = 32768,
    context_emb: np.ndarray | None = None,
    context_weight: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact cosine/IP Top-K over a memory-mapped embedding matrix.

    image and query vectors are L2-normalized, therefore inner product is
    cosine similarity.  Only one chunk is copied to GPU at a time, so the full
    440k x 1152 matrix never needs to fit in VRAM.
    """
    import torch

    if emb.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got {emb.shape}")
    q = l2_normalize(np.asarray(query_vec, dtype=np.float32).reshape(1, -1))[0]
    if q.shape[0] != emb.shape[1]:
        raise ValueError(f"Query dim {q.shape[0]} != embedding dim {emb.shape[1]}")
    if context_emb is not None and context_emb.shape != emb.shape:
        raise ValueError("Context embedding shape mismatch")

    n = int(emb.shape[0])
    k = max(0, min(int(k), n))
    if k == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    dev = choose_search_device(device) if isinstance(device, str) else device
    cw = max(0.0, min(1.0, float(context_weight))) if context_emb is not None else 0.0
    chunk_size = max(1024, int(chunk_size))

    best_scores = np.full(k, -np.inf, dtype=np.float32)
    best_ids = np.full(k, -1, dtype=np.int64)
    q_dev = torch.from_numpy(q).to(dev, dtype=torch.float16 if dev.type == "cuda" else torch.float32)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        if dev.type == "cuda":
            # emb is a read-only memmap; materialize a writable host chunk before
            # torch.from_numpy() to avoid undefined-behaviour warnings.
            block_np = np.array(emb[start:end], dtype=np.float16, copy=True)
            block = torch.from_numpy(block_np).to(dev, dtype=torch.float16)
        else:
            block_np = np.array(emb[start:end], dtype=np.float32, copy=True)
            block = torch.from_numpy(block_np)
        with torch.inference_mode():
            score_t = torch.mv(block, q_dev)
            if cw > 0.0:
                if dev.type == "cuda":
                    ctx_np = np.array(context_emb[start:end], dtype=np.float16, copy=True)
                    ctx = torch.from_numpy(ctx_np).to(dev, dtype=torch.float16)
                else:
                    ctx_np = np.array(context_emb[start:end], dtype=np.float32, copy=True)
                    ctx = torch.from_numpy(ctx_np)
                score_t = (1.0 - cw) * score_t + cw * torch.mv(ctx, q_dev)
        scores = score_t.float().cpu().numpy()
        local_k = min(k, scores.size)
        if local_k == scores.size:
            local_idx = np.arange(scores.size, dtype=np.int64)
        else:
            local_idx = np.argpartition(scores, -local_k)[-local_k:].astype(np.int64)
        merged_scores = np.concatenate((best_scores, scores[local_idx]))
        merged_ids = np.concatenate((best_ids, local_idx + start))
        if k == merged_scores.size:
            keep = np.arange(k)
        else:
            keep = np.argpartition(merged_scores, -k)[-k:]
        best_scores = merged_scores[keep]
        best_ids = merged_ids[keep]

    valid = best_ids >= 0
    best_scores, best_ids = best_scores[valid], best_ids[valid]
    order = np.argsort(best_scores)[::-1]
    return best_ids[order], best_scores[order]


def exact_topk_multi_chunked(
    emb: np.ndarray,
    query_mat: np.ndarray,
    k: int,
    *,
    device: str | object = "auto",
    chunk_size: int = 32768,
    context_emb: np.ndarray | None = None,
    context_weight: float = 0.0,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Exact Top-K for several text queries in one embedding-matrix scan.

    Detail-facet retrieval may use 4-8 short prompts. Running one full 440k
    scan per facet is wasteful; this function performs a chunk x facets matrix
    multiply and maintains an independent Top-K heap per facet.
    """
    import torch

    if emb.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got {emb.shape}")
    qmat = l2_normalize(np.asarray(query_mat, dtype=np.float32), axis=1)
    if qmat.ndim != 2 or qmat.shape[1] != emb.shape[1]:
        raise ValueError(f"Query matrix shape {qmat.shape} incompatible with embedding dim {emb.shape[1]}")
    if context_emb is not None and context_emb.shape != emb.shape:
        raise ValueError("Context embedding shape mismatch")

    n = int(emb.shape[0])
    m = int(qmat.shape[0])
    k = max(0, min(int(k), n))
    if m == 0 or k == 0:
        return [(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)) for _ in range(m)]

    dev = choose_search_device(device) if isinstance(device, str) else device
    cw = max(0.0, min(1.0, float(context_weight))) if context_emb is not None else 0.0
    chunk_size = max(1024, int(chunk_size))
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    q_dev = torch.from_numpy(qmat).to(dev, dtype=dtype)

    best_scores = [np.full(k, -np.inf, dtype=np.float32) for _ in range(m)]
    best_ids = [np.full(k, -1, dtype=np.int64) for _ in range(m)]

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        block_np = np.array(
            emb[start:end],
            dtype=np.float16 if dev.type == "cuda" else np.float32,
            copy=True,
        )
        block = torch.from_numpy(block_np).to(dev, dtype=dtype) if dev.type == "cuda" else torch.from_numpy(block_np)
        with torch.inference_mode():
            score_t = block @ q_dev.T
            if cw > 0.0:
                ctx_np = np.array(
                    context_emb[start:end],
                    dtype=np.float16 if dev.type == "cuda" else np.float32,
                    copy=True,
                )
                ctx = torch.from_numpy(ctx_np).to(dev, dtype=dtype) if dev.type == "cuda" else torch.from_numpy(ctx_np)
                score_t = (1.0 - cw) * score_t + cw * (ctx @ q_dev.T)
        score_np = score_t.float().cpu().numpy()

        for j in range(m):
            scores = score_np[:, j]
            local_k = min(k, scores.size)
            if local_k == scores.size:
                local_idx = np.arange(scores.size, dtype=np.int64)
            else:
                local_idx = np.argpartition(scores, -local_k)[-local_k:].astype(np.int64)
            merged_scores = np.concatenate((best_scores[j], scores[local_idx]))
            merged_ids = np.concatenate((best_ids[j], local_idx + start))
            keep = np.arange(k) if k == merged_scores.size else np.argpartition(merged_scores, -k)[-k:]
            best_scores[j] = merged_scores[keep]
            best_ids[j] = merged_ids[keep]

    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for ids, scores in zip(best_ids, best_scores):
        valid = ids >= 0
        ids, scores = ids[valid], scores[valid]
        order = np.argsort(scores)[::-1]
        out.append((ids[order], scores[order]))
    return out


def diversify_candidates(
    raw_ids: Sequence[int],
    raw_scores: Sequence[float],
    frames,
    *,
    top_k: int,
    max_per_scene: int = 1,
    max_per_video: int = 4,
) -> List[Tuple[int, float]]:
    """Coverage-friendly scene/video diversification.

    First pass enforces both scene and video caps.  If that cannot fill Top-K,
    a second pass relaxes only the video cap; scene duplicates remain blocked.
    This is a *soft* video cap, not a destructive index filter.
    """
    top_k = max(0, int(top_k))
    if top_k == 0:
        return []
    max_per_scene = max(1, int(max_per_scene))
    max_per_video = max(1, int(max_per_video))
    pairs = [(int(g), float(s)) for g, s in zip(raw_ids, raw_scores) if int(g) >= 0]
    selected: List[Tuple[int, float]] = []
    selected_gids: set[int] = set()
    scene_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    video_counts: Dict[str, int] = defaultdict(int)

    def can_take(gid: int, *, enforce_video: bool) -> bool:
        f = frames[gid]
        sk = (str(f.video_id), str(f.scene_id))
        if scene_counts[sk] >= max_per_scene:
            return False
        if enforce_video and video_counts[str(f.video_id)] >= max_per_video:
            return False
        return True

    def take(gid: int, score: float) -> None:
        f = frames[gid]
        selected.append((gid, score))
        selected_gids.add(gid)
        scene_counts[(str(f.video_id), str(f.scene_id))] += 1
        video_counts[str(f.video_id)] += 1

    for gid, score in pairs:
        if gid >= len(frames) or gid in selected_gids:
            continue
        if can_take(gid, enforce_video=True):
            take(gid, score)
            if len(selected) >= top_k:
                return selected

    for gid, score in pairs:
        if gid >= len(frames) or gid in selected_gids:
            continue
        if can_take(gid, enforce_video=False):
            take(gid, score)
            if len(selected) >= top_k:
                break
    return selected


def diversify_ranked_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    top_k: int,
    max_per_scene: int = 1,
    max_per_video: int = 4,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Diversify *after* multimodal reranking.

    Candidate diversification alone is not sufficient because a later score sort
    can make one video dominate the final output again. This final pass preserves
    score order while enforcing scene and video coverage. The video cap is soft:
    it is relaxed only when the strict pass cannot fill ``top_k``.
    """
    top_k = max(0, int(top_k))
    max_per_scene = max(1, int(max_per_scene))
    max_per_video = max(1, int(max_per_video))
    if top_k == 0:
        return [], {
            "strict_count": 0,
            "relaxed_added": 0,
            "video_cap_relaxed": False,
            "max_per_scene": max_per_scene,
            "max_per_video": max_per_video,
        }

    selected: List[Dict[str, Any]] = []
    selected_gids: set[int] = set()
    scene_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    video_counts: Dict[str, int] = defaultdict(int)

    def can_take(row: Dict[str, Any], *, enforce_video: bool) -> bool:
        gid = int(row["global_frame_id"])
        if gid in selected_gids:
            return False
        sk = (str(row["video_id"]), str(row["scene_id"]))
        if scene_counts[sk] >= max_per_scene:
            return False
        if enforce_video and video_counts[str(row["video_id"])] >= max_per_video:
            return False
        return True

    def take(row: Dict[str, Any]) -> None:
        gid = int(row["global_frame_id"])
        selected.append(row)
        selected_gids.add(gid)
        scene_counts[(str(row["video_id"]), str(row["scene_id"]))] += 1
        video_counts[str(row["video_id"])] += 1

    for row in rows:
        if can_take(row, enforce_video=True):
            take(row)
            if len(selected) >= top_k:
                break

    strict_count = len(selected)
    relaxed_added = 0

    if len(selected) < top_k:
        for row in rows:
            if can_take(row, enforce_video=False):
                take(row)
                relaxed_added += 1
                if len(selected) >= top_k:
                    break

    return selected, {
        "strict_count": int(strict_count),
        "relaxed_added": int(relaxed_added),
        "video_cap_relaxed": bool(relaxed_added > 0),
        "max_per_scene": int(max_per_scene),
        "max_per_video": int(max_per_video),
        "returned": int(len(selected)),
    }


def portfolio_diversify_ranked_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    top_k: int,
    max_per_scene: int = 1,
    checkpoints: Sequence[Tuple[int, int, float]] | None = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build a submission portfolio for the official AIC Top-k metric.

    The preliminary-round score is averaged over R@{1,5,20,50,100}, where
    R@k only cares whether *any* answer among the first k is correct.  A flat
    ``max_per_video`` cap therefore wastes ranking budget in two opposite ways:

    - too loose at Top-5: one high-scoring video can monopolize the most
      valuable checkpoint;
    - too strict at Top-50/100: it prevents useful localization hypotheses for
      strong videos.

    This helper builds the result list incrementally at the official
    checkpoints.  Earlier ranks are never reordered.  Each tier uses:
      (target_rank, soft_max_per_video, min_same_video_time_separation_seconds)

    Defaults:
      Top-1   : best row untouched
      Top-5   : <=2 rows/video, >=2.0 s apart
      Top-20  : <=4 rows/video, >=1.5 s apart
      Top-50  : <=6 rows/video, >=1.0 s apart
      Top-100 : <=10 rows/video, >=0.5 s apart

    Caps/separation are soft.  If a tier cannot be filled, relaxation happens
    deterministically in this order:
      1) drop temporal separation;
      2) double the video cap;
      3) drop the video cap entirely.

    Scene duplication remains blocked throughout because two rows from the same
    canonical scene are almost always redundant for sparse KIS output.
    """
    top_k = max(0, int(top_k))
    max_per_scene = max(1, int(max_per_scene))
    if top_k == 0:
        return [], {
            "mode": "official_topk_portfolio",
            "returned": 0,
            "checkpoints": [],
            "max_per_scene": max_per_scene,
        }

    if checkpoints is None:
        checkpoints = (
            (1, 1, 0.0),
            (5, 2, 2.0),
            (20, 4, 1.5),
            (50, 6, 1.0),
            (100, 10, 0.5),
        )

    # Normalize + append a tail tier when the UI requests >100 rows.
    tiers: List[Tuple[int, int, float]] = []
    for target, cap, sep in checkpoints:
        target = max(1, int(target))
        if target > top_k:
            target = top_k
        if tiers and target <= tiers[-1][0]:
            continue
        tiers.append((target, max(1, int(cap)), max(0.0, float(sep))))
        if target >= top_k:
            break
    if not tiers or tiers[-1][0] < top_k:
        tail_cap = max(10, int(round(top_k * 0.12)))
        tiers.append((top_k, tail_cap, 0.0))

    selected: List[Dict[str, Any]] = []
    selected_gids: set[int] = set()
    scene_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    video_counts: Dict[str, int] = defaultdict(int)
    video_times: Dict[str, List[float]] = defaultdict(list)
    tier_trace: List[Dict[str, Any]] = []

    def _eligible(
        row: Dict[str, Any],
        *,
        video_cap: int | None,
        min_sep_s: float,
    ) -> bool:
        gid = int(row["global_frame_id"])
        if gid in selected_gids:
            return False
        vid = str(row["video_id"])
        scene = str(row["scene_id"])
        if scene_counts[(vid, scene)] >= max_per_scene:
            return False
        if video_cap is not None and video_counts[vid] >= video_cap:
            return False
        if min_sep_s > 0.0:
            ts = float(row.get("timestamp", 0.0) or 0.0)
            if any(abs(ts - prev) < min_sep_s for prev in video_times[vid]):
                return False
        return True

    def _take(row: Dict[str, Any], *, tier_target: int, relaxation: str) -> None:
        copied = dict(row)
        copied["portfolio_checkpoint"] = int(tier_target)
        copied["portfolio_relaxation"] = str(relaxation)
        gid = int(copied["global_frame_id"])
        vid = str(copied["video_id"])
        scene = str(copied["scene_id"])
        ts = float(copied.get("timestamp", 0.0) or 0.0)
        selected.append(copied)
        selected_gids.add(gid)
        scene_counts[(vid, scene)] += 1
        video_counts[vid] += 1
        video_times[vid].append(ts)

    def _fill(
        target: int,
        *,
        video_cap: int | None,
        min_sep_s: float,
        relaxation: str,
    ) -> int:
        before = len(selected)
        if len(selected) >= target:
            return 0
        for row in rows:
            if _eligible(row, video_cap=video_cap, min_sep_s=min_sep_s):
                _take(row, tier_target=target, relaxation=relaxation)
                if len(selected) >= target:
                    break
        return len(selected) - before

    for target, base_cap, base_sep in tiers:
        target = min(top_k, int(target))
        if len(selected) >= target:
            continue

        start_count = len(selected)
        strict_added = _fill(
            target,
            video_cap=base_cap,
            min_sep_s=base_sep,
            relaxation="strict",
        )
        no_sep_added = 0
        doubled_cap_added = 0
        unlimited_added = 0

        if len(selected) < target:
            no_sep_added = _fill(
                target,
                video_cap=base_cap,
                min_sep_s=0.0,
                relaxation="drop_time_separation",
            )

        if len(selected) < target:
            doubled_cap_added = _fill(
                target,
                video_cap=max(base_cap + 1, base_cap * 2),
                min_sep_s=0.0,
                relaxation="double_video_cap",
            )

        if len(selected) < target:
            unlimited_added = _fill(
                target,
                video_cap=None,
                min_sep_s=0.0,
                relaxation="drop_video_cap",
            )

        tier_trace.append({
            "target": int(target),
            "start_count": int(start_count),
            "end_count": int(len(selected)),
            "base_video_cap": int(base_cap),
            "base_min_time_separation_s": float(base_sep),
            "strict_added": int(strict_added),
            "drop_time_separation_added": int(no_sep_added),
            "double_video_cap_added": int(doubled_cap_added),
            "drop_video_cap_added": int(unlimited_added),
            "unique_videos_at_checkpoint": int(len({str(r["video_id"]) for r in selected[:target]})),
        })

        if len(selected) >= top_k:
            break

    # A pathological candidate pool may contain too few distinct scenes.  Return
    # what is safely available rather than reintroducing same-scene duplicates.
    selected = selected[:top_k]
    return selected, {
        "mode": "official_topk_portfolio",
        "metric_checkpoints": [1, 5, 20, 50, 100],
        "returned": int(len(selected)),
        "max_per_scene": int(max_per_scene),
        "tiers": tier_trace,
        "unique_videos": int(len({str(r["video_id"]) for r in selected})),
        "video_counts": {
            vid: int(count)
            for vid, count in sorted(
                Counter(str(r["video_id"]) for r in selected).items(),
                key=lambda kv: (-kv[1], kv[0]),
            )
        },
    }


def bounded_detail_promotion(
    detail_score: float,
    *,
    weight: float,
    threshold: float = 0.55,
    max_bonus: float = 0.025,
) -> float:
    """Promotion-only detail evidence for production defaults."""
    d = max(0.0, min(1.0, float(detail_score)))
    w = max(0.0, float(weight))
    t = max(0.0, min(0.99, float(threshold)))
    if d <= t or w <= 0.0:
        return 0.0
    return float(min(max(0.0, float(max_bonus)), w * ((d - t) / max(1.0 - t, 1e-8))))


def preserve_backbone_recall(
    diversified_rows: Sequence[Dict[str, Any]],
    scored_rows: Sequence[Dict[str, Any]],
    backbone_rank: Dict[int, int],
    *,
    top_k: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Reserve a few slots for strongest coarse SigLIP hypotheses."""
    top_k = max(0, int(top_k))
    if top_k == 0:
        return [], {"protect_n": 0, "protected": [], "inserted": []}

    protect_n = 1 if top_k < 5 else (2 if top_k < 20 else 5)
    by_gid = {int(r["global_frame_id"]): dict(r) for r in scored_rows}
    protected = [
        int(gid)
        for gid, rank in sorted(backbone_rank.items(), key=lambda kv: kv[1])
        if int(rank) <= protect_n and int(gid) in by_gid
    ]
    protected_set = set(protected)

    out = [dict(r) for r in diversified_rows[:top_k]]
    present = {int(r["global_frame_id"]) for r in out}
    inserted: List[int] = []

    for gid in protected:
        if gid in present:
            continue
        candidate = dict(by_gid[gid])
        candidate["recall_guard"] = True

        replace_idx = None
        for i in range(len(out) - 1, -1, -1):
            if int(out[i]["global_frame_id"]) not in protected_set:
                replace_idx = i
                break

        if replace_idx is None:
            if len(out) < top_k:
                out.append(candidate)
            else:
                continue
        else:
            present.discard(int(out[replace_idx]["global_frame_id"]))
            out[replace_idx] = candidate

        present.add(gid)
        inserted.append(gid)

    return out[:top_k], {
        "protect_n": int(protect_n),
        "protected": protected,
        "inserted": inserted,
    }


class RetrievalIndex:
    """Canonical SigLIP2 index with conditional candidate-only reranking."""

    def __init__(
        self,
        manifest_path: Path,
        embeddings_path: Path,
        *,
        context_embeddings_path: Path | None = None,
        objects_path: Path | None = None,
        ocr_search_path: Path | None = None,
        ocr_path: Path | None = None,
        transcripts_path: Path | None = None,
        model_name: str = "google/siglip2-so400m-patch14-384",
        encoder: SigLIP2Encoder | None = None,
        encoder_device: str = "cpu",
        search_device: str = "auto",
        chunk_size: int = 32768,
    ):
        self.frames = load_keyframes(manifest_path)
        self.emb = np.load(embeddings_path, mmap_mode="r")
        if len(self.frames) != self.emb.shape[0]:
            raise ValueError("keyframe manifest and embedding matrix are misaligned")
        for i, rec in enumerate(self.frames):
            if rec.global_frame_id != i:
                raise ValueError(f"global_frame_id mismatch at row {i}: {rec.global_frame_id}")
        self.context = None
        if context_embeddings_path and Path(context_embeddings_path).exists():
            self.context = np.load(context_embeddings_path, mmap_mode="r")
            if self.context.shape != self.emb.shape:
                raise ValueError("Context embedding shape mismatch")

        self.encoder = encoder or SigLIP2Encoder(model_name=model_name, device=encoder_device)
        self.search_device = str(search_device)
        self.chunk_size = int(chunk_size)
        self.by_video: Dict[str, List[int]] = defaultdict(list)
        self.by_scene: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        for i, f in enumerate(self.frames):
            self.by_video[str(f.video_id)].append(i)
            self.by_scene[(str(f.video_id), str(f.scene_id))].append(i)
        self.video_times: Dict[str, List[float]] = {
            vid: [float(self.frames[gid].timestamp) for gid in gids]
            for vid, gids in self.by_video.items()
        }
        self._yoloe_verifier = None

        self.objects_by_gid: Dict[int, Dict[str, Any]] = {}
        for row in _load_jsonl(objects_path):
            try:
                raw = row.get("objects") or {}
                # Native schema is a class-name -> aggregate mapping.  Also
                # accept a list of aggregates for easier external generation.
                if isinstance(raw, list):
                    raw = {str(x.get("class_name", x.get("class", ""))): x for x in raw if isinstance(x, dict)}
                self.objects_by_gid[int(row["global_frame_id"])] = raw if isinstance(raw, dict) else {}
            except Exception:
                continue

        # Production OCR is a dedicated SQLite lexical+trigram index built from
        # the frozen canonical ocr_full.jsonl artifact.  Keep the old JSONL
        # BM25 path only as a compatibility fallback for legacy/local fixtures.
        self.ocr_search: OCRSearchIndex | None = None
        if ocr_search_path and Path(ocr_search_path).exists():
            self.ocr_search = OCRSearchIndex(Path(ocr_search_path))

        self.ocr_rows = _load_jsonl(ocr_path) if self.ocr_search is None else []
        self.ocr_index = BM25Index([str(x.get("normalized_text", x.get("text", ""))) for x in self.ocr_rows]) if self.ocr_rows else None
        self.ocr_gid_by_row = [int(x.get("global_frame_id", -1)) for x in self.ocr_rows]

        self.asr_rows = _load_jsonl(transcripts_path)
        self.asr_index = BM25Index([str(x.get("normalized_text", x.get("text", ""))) for x in self.asr_rows]) if self.asr_rows else None

    def encode_texts(self, prompts: Sequence[str]) -> np.ndarray:
        return self.encoder.encode_texts(list(prompts))

    def topk_vector(self, q: np.ndarray, *, k: int, context_weight: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        return exact_topk_chunked(
            self.emb,
            q,
            k,
            device=self.search_device,
            chunk_size=self.chunk_size,
            context_emb=self.context,
            context_weight=context_weight,
        )

    def topk_vectors(
        self,
        qmat: np.ndarray,
        *,
        k: int,
        context_weight: float = 0.0,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        return exact_topk_multi_chunked(
            self.emb,
            qmat,
            k,
            device=self.search_device,
            chunk_size=self.chunk_size,
            context_emb=self.context,
            context_weight=context_weight,
        )

    def score_vector(self, q: np.ndarray, *, context_weight: float = 0.0) -> np.ndarray:
        """Compatibility full score vector; avoid in latency-sensitive paths."""
        q = l2_normalize(np.asarray(q, dtype=np.float32).reshape(1, -1))[0]
        base = np.asarray(self.emb, dtype=np.float32) @ q
        cw = max(0.0, min(1.0, float(context_weight)))
        if cw > 0 and self.context is not None:
            return (1.0 - cw) * base + cw * (np.asarray(self.context, dtype=np.float32) @ q)
        return base

    def visual_candidates(
        self,
        prompts: Sequence[str],
        *,
        prompt_weights: Dict[str, float] | None = None,
        encoded_prompts: np.ndarray | None = None,
        raw_pool_k: int = 500,
        candidate_k: int = 200,
        context_weight: float = 0.0,
        max_per_scene: int = 1,
        max_per_video: int = 4,
    ) -> Tuple[Dict[int, float], Dict[str, Any]]:
        prompts = [str(x).strip() for x in prompts if str(x).strip()]
        if not prompts:
            return {}, {"prompts": []}
        if encoded_prompts is None:
            qmat = self.encode_texts(prompts)
        else:
            qmat = np.asarray(encoded_prompts, dtype=np.float32)
            if qmat.ndim != 2 or qmat.shape[0] != len(prompts) or qmat.shape[1] != self.emb.shape[1]:
                raise ValueError(
                    f"encoded_prompts shape {qmat.shape} is incompatible with "
                    f"{len(prompts)} prompts and embedding dim {self.emb.shape[1]}"
                )
        weights = {str(k): max(0.0, float(v)) for k, v in (prompt_weights or {}).items()}
        acc: Dict[int, float] = {}
        trace = []
        for prompt, q in zip(prompts, qmat):
            pweight = weights.get(str(prompt), 1.0)
            ids, scores = self.topk_vector(q, k=max(raw_pool_k, candidate_k), context_weight=context_weight)
            trace.append({
                "prompt": prompt,
                "weight": float(pweight),
                "top": [{"gid": int(g), "score": float(s)} for g, s in zip(ids[:20], scores[:20])],
            })
            for gid, score in zip(ids, scores):
                gid, score = int(gid), float(score)
                weighted = float(pweight) * score
                if gid in acc:
                    # Same embedding space -> cosine scores are comparable.  Use
                    # the strongest weighted prompt as the base and only a small
                    # agreement bonus for a second prompt.  This ports the
                    # legacy specific/relaxed prompt weighting without reviving
                    # the old giant cross-modality RRF.
                    hi, lo = max(acc[gid], weighted), min(acc[gid], weighted)
                    acc[gid] = hi + 0.12 * lo
                else:
                    acc[gid] = weighted

        ordered = sorted(acc.items(), key=lambda kv: kv[1], reverse=True)
        raw_ids = [x[0] for x in ordered]
        raw_scores = [x[1] for x in ordered]
        diverse = diversify_candidates(
            raw_ids,
            raw_scores,
            self.frames,
            top_k=candidate_k,
            max_per_scene=max_per_scene,
            max_per_video=max_per_video,
        )
        return dict(diverse), {
            "prompts": trace,
            "raw_union": len(acc),
            "raw_pool_k": int(raw_pool_k),
            "candidate_k": int(candidate_k),
            "max_per_scene": int(max_per_scene),
            "max_per_video": int(max_per_video),
        }


    @staticmethod
    def _language_rank_support(rank: int | None, *, rrf_k: float = 60.0) -> float:
        if rank is None or int(rank) <= 0:
            return 0.0
        return (float(rrf_k) + 1.0) / (float(rrf_k) + float(rank))

    def bilingual_visual_candidates(
        self,
        prompts_vi: Sequence[str],
        prompts_en: Sequence[str],
        *,
        prompt_weights_vi: Dict[str, float] | None = None,
        prompt_weights_en: Dict[str, float] | None = None,
        encoded_vi: np.ndarray | None = None,
        encoded_en: np.ndarray | None = None,
        raw_pool_k: int = 500,
        candidate_k: int = 200,
        context_weight: float = 0.0,
        max_per_scene: int = 1,
        max_per_video: int = 4,
        rrf_k: float = 60.0,
        agreement_bonus: float = 0.18,
    ) -> Tuple[Dict[int, float], Dict[str, Any]]:
        """VI/EN visual retrieval fused by rank support.

        Either language can rescue a candidate. Agreement is rewarded, but one
        weak language branch never vetoes the stronger one. Candidate ordering
        uses RRF-style support; the stored visual score stays on the established
        cosine scale by taking the strongest branch cosine.
        """
        prompts_vi = [str(x).strip() for x in prompts_vi if str(x).strip()]
        prompts_en = [str(x).strip() for x in prompts_en if str(x).strip()]

        if not prompts_en:
            visual, trace = self.visual_candidates(
                prompts_vi,
                prompt_weights=prompt_weights_vi,
                encoded_prompts=encoded_vi,
                raw_pool_k=raw_pool_k,
                candidate_k=candidate_k,
                context_weight=context_weight,
                max_per_scene=max_per_scene,
                max_per_video=max_per_video,
            )
            trace["mode"] = "single_language_vi"
            return visual, trace

        branch_k = max(int(candidate_k) * 2, 300)
        branch_video_cap = max(int(max_per_video) * 2, 8)

        vi, vi_trace = self.visual_candidates(
            prompts_vi,
            prompt_weights=prompt_weights_vi,
            encoded_prompts=encoded_vi,
            raw_pool_k=max(int(raw_pool_k), branch_k),
            candidate_k=branch_k,
            context_weight=context_weight,
            max_per_scene=max_per_scene,
            max_per_video=branch_video_cap,
        )
        en, en_trace = self.visual_candidates(
            prompts_en,
            prompt_weights=prompt_weights_en,
            encoded_prompts=encoded_en,
            raw_pool_k=max(int(raw_pool_k), branch_k),
            candidate_k=branch_k,
            context_weight=context_weight,
            max_per_scene=max_per_scene,
            max_per_video=branch_video_cap,
        )

        vi_rank = {int(g): r for r, g in enumerate(vi.keys(), 1)}
        en_rank = {int(g): r for r, g in enumerate(en.keys(), 1)}
        a = max(0.0, float(agreement_bonus))

        fused: List[Tuple[int, float, float]] = []
        diag: Dict[int, Dict[str, Any]] = {}
        for gid in set(vi) | set(en):
            rv = self._language_rank_support(vi_rank.get(gid), rrf_k=rrf_k)
            re_ = self._language_rank_support(en_rank.get(gid), rrf_k=rrf_k)
            support = (max(rv, re_) + a * min(rv, re_)) / (1.0 + a)
            cosines = [
                float(v) for v in (vi.get(gid), en.get(gid))
                if v is not None
            ]
            best_cos = max(cosines) if cosines else 0.0
            fused.append((int(gid), float(support), float(best_cos)))
            diag[int(gid)] = {
                "vi_rank": int(vi_rank[gid]) if gid in vi_rank else None,
                "en_rank": int(en_rank[gid]) if gid in en_rank else None,
                "vi_cosine": float(vi[gid]) if gid in vi else None,
                "en_cosine": float(en[gid]) if gid in en else None,
                "rrf_support": float(support),
            }

        fused.sort(key=lambda x: (x[1], x[2]), reverse=True)
        diverse = diversify_candidates(
            [g for g, _, _ in fused],
            [s for _, s, _ in fused],
            self.frames,
            top_k=int(candidate_k),
            max_per_scene=max_per_scene,
            max_per_video=max_per_video,
        )
        cosine_by_gid = {g: c for g, _, c in fused}
        out = {
            int(gid): float(cosine_by_gid[int(gid)])
            for gid, _ in diverse
        }

        top_diag = []
        for gid in list(out.keys())[:50]:
            row = dict(diag.get(int(gid), {}))
            row["gid"] = int(gid)
            top_diag.append(row)

        return out, {
            "mode": "bilingual_rank_fusion",
            "rrf_k": float(rrf_k),
            "agreement_bonus": float(a),
            "vi_candidates": int(len(vi)),
            "en_candidates": int(len(en)),
            "union_candidates": int(len(set(vi) | set(en))),
            "vi": vi_trace,
            "en": en_trace,
            "top_fused": top_diag,
        }

    def _score_gids_bilingual(
        self,
        gids: Sequence[int],
        prompts_vi: Sequence[str],
        qmat_vi: np.ndarray,
        prompts_en: Sequence[str],
        qmat_en: np.ndarray,
        *,
        prompt_weights_vi: Dict[str, float] | None = None,
        prompt_weights_en: Dict[str, float] | None = None,
        context_weight: float = 0.0,
    ) -> Dict[int, float]:
        """Strongest VI/EN cosine for externally sourced OCR/facet candidates."""
        vi = self._score_gids_from_encoded_prompts(
            gids,
            prompts_vi,
            qmat_vi,
            prompt_weights=prompt_weights_vi,
            context_weight=context_weight,
        )
        if not prompts_en:
            return vi
        en = self._score_gids_from_encoded_prompts(
            gids,
            prompts_en,
            qmat_en,
            prompt_weights=prompt_weights_en,
            context_weight=context_weight,
        )
        out = dict(vi)
        for gid, score in en.items():
            out[int(gid)] = max(
                float(out.get(int(gid), float("-inf"))),
                float(score),
            )
        return out


    def _score_gids_from_encoded_prompts(
        self,
        gids: Sequence[int],
        prompts: Sequence[str],
        qmat: np.ndarray,
        *,
        prompt_weights: Dict[str, float] | None = None,
        context_weight: float = 0.0,
    ) -> Dict[int, float]:
        """Score a small externally-sourced candidate set in SigLIP space.

        OCR candidate union must not receive an invented visual score.  This
        helper computes the same weighted-prompt cosine logic used by the coarse
        visual retriever, but only for the handful of OCR-union GIDs.
        """
        clean = sorted({int(g) for g in gids if 0 <= int(g) < len(self.frames)})
        if not clean:
            return {}
        prompts = [str(x).strip() for x in prompts if str(x).strip()]
        qmat = np.asarray(qmat, dtype=np.float32)
        if qmat.shape != (len(prompts), self.emb.shape[1]):
            raise ValueError("prompt matrix shape mismatch while scoring OCR union")

        rows = np.asarray(self.emb[clean], dtype=np.float32)
        cw = max(0.0, min(1.0, float(context_weight))) if self.context is not None else 0.0
        ctx = np.asarray(self.context[clean], dtype=np.float32) if cw > 0 else None
        weights = {str(k): max(0.0, float(v)) for k, v in (prompt_weights or {}).items()}
        acc: Dict[int, float] = {}
        for prompt, q in zip(prompts, qmat):
            q = l2_normalize(np.asarray(q, dtype=np.float32).reshape(1, -1))[0]
            scores = rows @ q
            if ctx is not None:
                scores = (1.0 - cw) * scores + cw * (ctx @ q)
            pweight = weights.get(str(prompt), 1.0)
            for gid, score in zip(clean, scores):
                weighted = float(pweight) * float(score)
                if gid in acc:
                    hi, lo = max(acc[gid], weighted), min(acc[gid], weighted)
                    acc[gid] = hi + 0.12 * lo
                else:
                    acc[gid] = weighted
        return acc

    @staticmethod
    def _normalize_facet_score(score: float, reference_scores: Sequence[float]) -> float:
        refs = np.asarray(list(reference_scores), dtype=np.float32)
        if refs.size == 0:
            return 0.0
        hi = float(refs[0])
        # Rank ~80 is a useful corpus-level weak-match baseline; for smaller
        # fixtures use the last available score.
        lo = float(refs[min(79, refs.size - 1)])
        if hi - lo < 1e-6:
            return 1.0 if float(score) >= hi else 0.0
        return float(np.clip((float(score) - lo) / (hi - lo), 0.0, 1.0))

    def _facet_candidate_union(
        self,
        facets: Sequence[str],
        facet_weights: Dict[str, float],
        qmat: np.ndarray,
        existing_gids: set[int],
        *,
        per_facet_k: int = 120,
        union_k: int = 96,
        max_per_video: int = 3,
        context_weight: float = 0.0,
    ) -> Tuple[List[int], List[Tuple[np.ndarray, np.ndarray]], List[Dict[str, Any]]]:
        facets = [str(x).strip() for x in facets if str(x).strip()]
        if not facets:
            return [], [], []
        tops = self.topk_vectors(qmat, k=max(20, int(per_facet_k)), context_weight=context_weight)
        if union_k <= 0:
            return [], tops, []
        proposals: Dict[int, Tuple[float, int, float]] = {}
        for fi, (facet, (ids, scores)) in enumerate(zip(facets, tops)):
            fw = max(0.0, float(facet_weights.get(facet, 1.0)))
            for rank, (gid, score) in enumerate(zip(ids, scores), start=1):
                gid = int(gid)
                quality = self._normalize_facet_score(float(score), scores)
                # Rank prior makes top-10 matches clearly stronger than long-tail
                # facet matches even when cosine ranges are compressed.
                rank_prior = 1.0 / (1.0 + (rank - 1) / 24.0)
                proposal = fw * (0.72 * quality + 0.28 * rank_prior)
                prev = proposals.get(gid)
                if prev is None or proposal > prev[0]:
                    proposals[gid] = (proposal, fi, float(score))

        selected: List[int] = []
        detail: List[Dict[str, Any]] = []
        seen = set(existing_gids)
        scene_seen: set[Tuple[str, str]] = set()
        per_video: Dict[str, int] = defaultdict(int)
        for gid, (proposal, fi, raw_score) in sorted(proposals.items(), key=lambda kv: kv[1][0], reverse=True):
            if gid in seen or gid < 0 or gid >= len(self.frames):
                continue
            f = self.frames[gid]
            vid, scene = str(f.video_id), str(f.scene_id)
            if per_video[vid] >= max(1, int(max_per_video)):
                continue
            if (vid, scene) in scene_seen:
                continue
            seen.add(gid)
            scene_seen.add((vid, scene))
            per_video[vid] += 1
            selected.append(gid)
            detail.append({
                "gid": gid,
                "video_id": vid,
                "scene_id": scene,
                "facet": facets[fi],
                "proposal_score": float(proposal),
                "raw_cosine": float(raw_score),
            })
            if len(selected) >= max(0, int(union_k)):
                break
        return selected, tops, detail

    def _facet_detail_scores(
        self,
        candidate_gids: Sequence[int],
        facets: Sequence[str],
        facet_weights: Dict[str, float],
        qmat: np.ndarray,
        facet_tops: Sequence[Tuple[np.ndarray, np.ndarray]],
        *,
        temporal_video_mode: bool,
    ) -> Tuple[Dict[int, float], Dict[int, Dict[str, Any]]]:
        gids = sorted({int(g) for g in candidate_gids if 0 <= int(g) < len(self.frames)})
        facets = [str(x).strip() for x in facets if str(x).strip()]
        if not gids or not facets:
            return {}, {}
        weights = np.asarray([max(0.05, float(facet_weights.get(f, 1.0))) for f in facets], dtype=np.float32)
        weights /= max(float(weights.sum()), 1e-8)

        # Global reference distributions are already available from the facet
        # candidate scan.  They calibrate per-facet cosine scales.
        refs = [scores for _ids, scores in facet_tops]
        details: Dict[int, Dict[str, Any]] = {}
        out: Dict[int, float] = {}

        if temporal_video_mode:
            # Multi-event KIS descriptions do not require all details in one
            # keyframe.  Let different frames within the same video satisfy
            # different facets, then use video-level facet coverage as a boost.
            video_facet = defaultdict(lambda: np.zeros(len(facets), dtype=np.float32))
            for fi, ((ids, scores), ref) in enumerate(zip(facet_tops, refs)):
                for gid, score in zip(ids, scores):
                    gid = int(gid)
                    vid = str(self.frames[gid].video_id)
                    norm = self._normalize_facet_score(float(score), ref)
                    if norm > video_facet[vid][fi]:
                        video_facet[vid][fi] = norm
            for gid in gids:
                vals = video_facet[str(self.frames[gid].video_id)]
                mean = float(np.dot(vals, weights))
                bottleneck = float(np.quantile(vals, 0.25)) if len(vals) > 1 else float(vals[0])
                score = 0.82 * mean + 0.18 * bottleneck
                out[gid] = score
                details[gid] = {
                    "mode": "video_facet_coverage",
                    "mean": mean,
                    "bottleneck": bottleneck,
                    "facet_scores": {f: float(v) for f, v in zip(facets, vals)},
                }
            return out, details

        rows = np.asarray(self.emb[gids], dtype=np.float32)
        q = l2_normalize(np.asarray(qmat, dtype=np.float32), axis=1)
        raw = rows @ q.T
        for ri, gid in enumerate(gids):
            vals = np.asarray([
                self._normalize_facet_score(float(raw[ri, fi]), refs[fi])
                for fi in range(len(facets))
            ], dtype=np.float32)
            mean = float(np.dot(vals, weights))
            bottleneck = float(np.quantile(vals, 0.25)) if len(vals) > 1 else float(vals[0])
            # Mean rewards broad detail agreement; lower-quartile pressure keeps
            # a candidate that only matches one flashy colour/object from winning.
            score = 0.78 * mean + 0.22 * bottleneck
            out[gid] = score
            details[gid] = {
                "mode": "frame_facet_late_interaction",
                "mean": mean,
                "bottleneck": bottleneck,
                "facet_scores": {f: float(v) for f, v in zip(facets, vals)},
            }
        return out, details

    def _ocr_search_hits(
        self,
        terms: Sequence[str],
        *,
        per_term_k: int = 120,
    ) -> List[Tuple[str, OCRSearchHit]]:
        if self.ocr_search is None or not terms:
            return []
        out: List[Tuple[str, OCRSearchHit]] = []
        seen: set[Tuple[str, int]] = set()
        for term in terms:
            term = str(term or "").strip()
            if not term:
                continue
            hits = self.ocr_search.search(term, limit=max(1, int(per_term_k)))
            for hit in hits:
                key = (term.casefold(), int(hit.span_id))
                if key in seen:
                    continue
                seen.add(key)
                out.append((term, hit))
        return out

    @staticmethod
    def _ocr_hit_strength(hit: OCRSearchHit) -> str:
        """strong = may rescue; weak = corroboration-only; reject = ignore."""
        if hit.match_kind in {"phrase", "all_terms"}:
            return "strong"
        if (
            hit.match_kind == "fuzzy"
            and float(hit.token_coverage) >= 0.50
            and float(hit.fuzzy_similarity) >= 0.75
            and float(hit.search_score) >= 0.56
        ):
            return "strong"
        if (
            hit.match_kind in {"partial", "fuzzy"}
            and float(hit.token_coverage) >= 0.50
            and float(hit.search_score) >= 0.35
        ):
            return "weak"
        return "reject"

    @staticmethod
    def _ocr_weak_scale(hit: OCRSearchHit) -> float:
        coverage = max(0.0, min(1.0, float(hit.token_coverage)))
        fuzzy = max(0.0, min(1.0, float(hit.fuzzy_similarity)))
        if coverage >= 0.75:
            return min(0.26, 0.14 + 0.12 * coverage + 0.03 * fuzzy)
        if coverage >= 0.50:
            return min(0.18, 0.08 + 0.12 * (coverage - 0.50) / 0.50 + 0.02 * fuzzy)
        return 0.0

    @staticmethod
    def _is_effective_ocr_hit(hit: OCRSearchHit) -> bool:
        return RetrievalIndex._ocr_hit_strength(hit) == "strong"

    @classmethod
    def _is_strong_ocr_union_hit(cls, hit: OCRSearchHit) -> bool:
        return cls._is_effective_ocr_hit(hit)

    def _select_ocr_union_gids(
        self,
        term_hits: Sequence[Tuple[str, OCRSearchHit]],
        existing_gids: set[int],
        *,
        union_k: int = 24,
        max_per_video: int = 3,
    ) -> Tuple[List[int], List[Dict[str, Any]]]:
        union_k = max(0, int(union_k))
        max_per_video = max(1, int(max_per_video))
        if union_k == 0:
            return [], []

        ranked = sorted(
            term_hits,
            key=lambda x: (
                self._is_strong_ocr_union_hit(x[1]),
                float(x[1].search_score),
                float(x[1].best_rec_score),
            ),
            reverse=True,
        )
        selected: List[int] = []
        detail: List[Dict[str, Any]] = []
        seen_gids = set(existing_gids)
        per_video: Dict[str, int] = defaultdict(int)
        for term, hit in ranked:
            if not self._is_strong_ocr_union_hit(hit):
                continue
            gid = int(hit.best_gid)
            if gid < 0 or gid >= len(self.frames) or gid in seen_gids:
                continue
            video_id = str(self.frames[gid].video_id)
            if per_video[video_id] >= max_per_video:
                continue
            seen_gids.add(gid)
            per_video[video_id] += 1
            selected.append(gid)
            detail.append({
                "term": term,
                "gid": gid,
                "video_id": video_id,
                "scene_id": str(self.frames[gid].scene_id),
                "ocr_score": float(hit.search_score),
                "match_kind": str(hit.match_kind),
                "coverage": float(hit.token_coverage),
                "fuzzy": float(hit.fuzzy_similarity),
                "text": str(hit.text),
            })
            if len(selected) >= union_k:
                break
        return selected, detail

    def _ocr_scores_with_evidence(
        self,
        term_hits: Sequence[Tuple[str, OCRSearchHit]],
        candidate_gids: set[int],
        *,
        window_s: float = 5.0,
    ) -> Tuple[Dict[int, float], Dict[int, Dict[str, Any]]]:
        if not term_hits or not candidate_gids:
            return {}, {}

        by_video: Dict[str, List[int]] = defaultdict(list)
        for gid in candidate_gids:
            if 0 <= int(gid) < len(self.frames):
                by_video[str(self.frames[int(gid)].video_id)].append(int(gid))

        strong_scales = {"phrase": 1.0, "all_terms": 0.92, "fuzzy": 0.62}
        window_s = max(0.25, float(window_s))
        out: Dict[int, float] = defaultdict(float)
        evidence: Dict[int, Dict[str, Any]] = {}

        for term, hit in term_hits:
            strength = self._ocr_hit_strength(hit)
            if strength == "reject":
                continue

            if strength == "strong":
                scale = strong_scales.get(str(hit.match_kind), 0.0)
                standalone_rescue = True
            else:
                scale = self._ocr_weak_scale(hit)
                standalone_rescue = False
            if scale <= 0:
                continue

            base = max(0.0, min(1.0, float(hit.search_score))) * scale
            for gid in by_video.get(str(hit.video_id), []):
                if gid == int(hit.best_gid):
                    dist = 0.0
                    sc = base
                else:
                    ts = float(self.frames[gid].timestamp)
                    if ts < float(hit.start_time):
                        dist = float(hit.start_time) - ts
                    elif ts > float(hit.end_time):
                        dist = ts - float(hit.end_time)
                    else:
                        dist = 0.0
                    if dist > window_s:
                        continue
                    sc = base * math.exp(-dist / window_s)

                if sc > out[gid]:
                    out[gid] = sc
                    evidence[gid] = {
                        "term": str(term),
                        "text": str(hit.text),
                        "video_id": str(hit.video_id),
                        "scene_id": str(hit.scene_id_start),
                        "start_time": float(hit.start_time),
                        "end_time": float(hit.end_time),
                        "best_gid": int(hit.best_gid),
                        "match_kind": str(hit.match_kind),
                        "strength": strength,
                        "standalone_rescue": standalone_rescue,
                        "coverage": float(hit.token_coverage),
                        "fuzzy": float(hit.fuzzy_similarity),
                        "search_score": float(hit.search_score),
                        "score": float(sc),
                        "distance_s": float(dist),
                        "accepted": True,
                    }
        return dict(out), evidence

    def _ocr_scores_from_hits(self, term_hits: Sequence[Tuple[str, OCRSearchHit]], candidate_gids: set[int], *, window_s: float = 5.0) -> Dict[int, float]:
        scores,_=self._ocr_scores_with_evidence(term_hits,candidate_gids,window_s=window_s)
        return scores

    def _legacy_ocr_scores(self, terms: Sequence[str], candidate_gids: set[int]) -> Dict[int, float]:
        """Compatibility fallback for normalized OCR JSONL fixtures."""
        if self.ocr_index is None or not terms or not candidate_gids:
            return {}
        out: Dict[int, float] = defaultdict(float)
        for term in terms:
            scores = self.ocr_index.scores(str(term))
            for row_idx in np.where(scores > 0)[0]:
                gid = self.ocr_gid_by_row[int(row_idx)]
                if gid in candidate_gids:
                    out[gid] = max(out[gid], float(scores[row_idx]))
        return _minmax(dict(out))

    def _nearest_gid_in_video(self, video_id: str, timestamp: float) -> int | None:
        gids = self.by_video.get(str(video_id)) or []
        times = self.video_times.get(str(video_id)) or []
        if not gids:
            return None
        pos = bisect.bisect_left(times, float(timestamp))
        choices = []
        if 0 <= pos < len(gids): choices.append(pos)
        if pos - 1 >= 0: choices.append(pos - 1)
        if not choices: return int(gids[0])
        best_pos = min(choices, key=lambda i: abs(float(times[i]) - float(timestamp)))
        return int(gids[best_pos])

    @staticmethod
    def _lexical_normalize(text: str, *, ascii_fold: bool = False) -> str:
        text = unicodedata.normalize("NFKC", str(text or "")).casefold()
        if ascii_fold:
            text = text.replace("đ", "d")
            text = unicodedata.normalize("NFD", text)
            text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
            text = unicodedata.normalize("NFKC", text)
        out = []
        for ch in text:
            cat = unicodedata.category(ch)
            out.append(ch if cat and cat[0] in {"L", "N", "M"} else " ")
        return " ".join("".join(out).split())

    @classmethod
    def _lexical_tokens(cls, text: str, *, ascii_fold: bool = False) -> List[str]:
        return [x for x in cls._lexical_normalize(text, ascii_fold=ascii_fold).split() if x]

    @staticmethod
    def _token_similarity(a: str, b: str) -> float:
        if not a or not b:
            return 0.0
        if a == b:
            return 1.0
        return float(difflib.SequenceMatcher(None, a, b).ratio())

    @classmethod
    def _asr_match_quality(cls, term: str, transcript: str) -> Dict[str, Any]:
        """Balanced ASR lexical calibration.

        Strong evidence may rescue a video. Weak evidence is diagnostic/
        corroborative only and can rerank an already-existing candidate, but
        it never creates an ASR candidate or video prior by itself.
        """
        tn = cls._lexical_normalize(term)
        xn = cls._lexical_normalize(transcript)
        qt = cls._lexical_tokens(term)
        ct = cls._lexical_tokens(transcript)
        if not qt or not ct:
            return {
                "accepted": False,
                "strength": "reject",
                "standalone_rescue": False,
                "match_kind": "rejected",
                "coverage": 0.0,
                "fuzzy": 0.0,
                "phrase_match": False,
                "quality": 0.0,
            }

        # Do not accent-fold Vietnamese for exact evidence: Hồ != họ.
        phrase = bool(tn and tn in xn)
        cset = set(ct)
        matched = sum(1 for token in qt if token in cset)
        coverage = matched / len(qt)

        def fuzzy_score(q, c):
            vals = [
                max(cls._token_similarity(x, y) for y in c)
                for x in q
            ]
            return sum(vals) / len(vals) if vals else 0.0

        fz = fuzzy_score(qt, ct)
        n = len(qt)

        if phrase:
            return {
                "accepted": True,
                "strength": "strong",
                "standalone_rescue": True,
                "match_kind": "phrase",
                "coverage": 1.0,
                "fuzzy": 1.0,
                "phrase_match": True,
                "quality": 1.0,
            }

        if coverage >= 0.999999:
            return {
                "accepted": True,
                "strength": "strong",
                "standalone_rescue": True,
                "match_kind": "all_terms",
                "coverage": 1.0,
                "fuzzy": float(fz),
                "phrase_match": False,
                "quality": 0.90,
            }

        # Single-token typo rescue is deliberately strict.
        if n == 1 and len(qt[0]) >= 5 and fz >= 0.92:
            quality = min(0.76, 0.58 + 2.25 * max(0.0, fz - 0.92))
            return {
                "accepted": True,
                "strength": "strong",
                "standalone_rescue": True,
                "match_kind": "fuzzy",
                "coverage": float(coverage),
                "fuzzy": float(fz),
                "phrase_match": False,
                "quality": float(quality),
            }

        # Multi-token typo rescue: all but at most one token exact, with very
        # high average token similarity. Missing a whole word is usually weak,
        # while one misspelled word can still be strong.
        required_coverage = (n - 1) / n if n >= 2 else 1.0
        if n >= 2 and coverage >= required_coverage and fz >= 0.86:
            quality = min(0.80, 0.60 + 1.43 * max(0.0, fz - 0.86))
            return {
                "accepted": True,
                "strength": "strong",
                "standalone_rescue": True,
                "match_kind": "fuzzy",
                "coverage": float(coverage),
                "fuzzy": float(fz),
                "phrase_match": False,
                "quality": float(quality),
            }

        # Balanced weak evidence. It is intentionally small and only useful
        # when visual/OCR/facet evidence has already kept the candidate alive.
        if matched > 0:
            if coverage >= 0.75:
                quality = min(0.24, 0.14 + 0.10 * coverage)
                kind = "weak_high_coverage"
            elif coverage >= 0.50:
                quality = min(0.18, 0.06 + 0.18 * (coverage - 0.50) / 0.50)
                kind = "weak_partial"
            else:
                # e.g. one token of a 3-token proper name: non-zero for
                # diagnostics/corroboration, but almost irrelevant to ranking.
                quality = min(0.05, 0.012 + 0.07 * coverage)
                kind = "weak_partial"
            return {
                "accepted": True,
                "strength": "weak",
                "standalone_rescue": False,
                "match_kind": kind,
                "coverage": float(coverage),
                "fuzzy": float(fz),
                "phrase_match": False,
                "quality": float(quality),
            }

        return {
            "accepted": False,
            "strength": "reject",
            "standalone_rescue": False,
            "match_kind": "rejected",
            "coverage": float(coverage),
            "fuzzy": float(fz),
            "phrase_match": False,
            "quality": 0.0,
        }

    def _asr_adjacent_rescue(self, term: str, row_idx: int, *, max_gap_s: float = 3.0) -> Dict[str, Any] | None:
        if row_idx < 0 or row_idx >= len(self.asr_rows):
            return None
        cur=self.asr_rows[row_idx]; vid=str(cur.get("video_id","")); candidates=[]
        if not vid:return None
        for li,ri in ((row_idx-1,row_idx),(row_idx,row_idx+1)):
            if li<0 or ri>=len(self.asr_rows):continue
            l=self.asr_rows[li]; rr=self.asr_rows[ri]
            if str(l.get("video_id",""))!=vid or str(rr.get("video_id",""))!=vid:continue
            lend=float(l.get("end_time",l.get("start_time",0.0))); rstart=float(rr.get("start_time",lend))
            if rstart-lend>max_gap_s:continue
            text=(str(l.get("text","")).strip()+" "+str(rr.get("text","")).strip()).strip()
            q=self._asr_match_quality(term,text)
            if not q.get("accepted") or q.get("strength") != "strong":
                continue
            st=float(l.get("start_time",0.0)); en=float(rr.get("end_time",rstart))
            candidates.append({"term":term,"video_id":vid,"row_idx":row_idx,"row_idx_start":li,"row_idx_end":ri,"start_time":st,"end_time":en,"mid_time":(st+en)/2.0,"text":text,"match_kind":"adjacent_span","coverage":float(q.get("coverage",0)),"fuzzy":float(q.get("fuzzy",0)),"phrase_match":bool(q.get("phrase_match",False)),"quality":min(.78,.86*float(q.get("quality",0)))})
        return max(candidates,key=lambda x:x["quality"]) if candidates else None

    def _asr_search_hits(
        self,
        terms: Sequence[str],
        *,
        per_term_k: int = 80,
    ) -> List[Dict[str, Any]]:
        """Broad BM25 retrieval with balanced strong/weak lexical gating.

        Weak hits are retained only so they can corroborate candidates that
        already exist. They do not consume the strong-hit quota and therefore
        cannot crowd true strong evidence out of the BM25 candidate pool.
        """
        # Diagnostic payload compatibility:
        # "start_time": float(row.get("start_time", mid))
        # "end_time": float(row.get("end_time", mid))
        if self.asr_index is None or not terms:
            return []

        out: List[Dict[str, Any]] = []
        seen: set[Tuple[str, int, int]] = set()
        per_term_k = max(1, int(per_term_k))

        for term in terms:
            term = str(term or "").strip()
            if not term:
                continue

            scores = np.asarray(
                self.asr_index.scores(term),
                dtype=np.float32,
            )
            positive = np.where(scores > 0)[0]
            if positive.size == 0:
                continue

            candidate_cap = min(
                int(positive.size),
                max(per_term_k * 4, 240),
            )
            if candidate_cap < positive.size:
                local = positive[
                    np.argpartition(
                        scores[positive],
                        -candidate_cap,
                    )[-candidate_cap:]
                ]
            else:
                local = positive
            local = local[
                np.argsort(scores[local])[::-1]
            ]

            strong_rank = 0
            weak_rank = 0
            for row_idx_raw in local:
                row_idx = int(row_idx_raw)
                row = self.asr_rows[row_idx]
                text = str(row.get("text", ""))
                quality = self._asr_match_quality(
                    term,
                    text,
                )
                hit: Dict[str, Any] | None = None

                if quality.get("accepted"):
                    start_time = float(
                        row.get("start_time", 0.0)
                    )
                    end_time = float(
                        row.get(
                            "end_time",
                            start_time,
                        )
                    )
                    mid = float(
                        row.get(
                            "mid_time",
                            (start_time + end_time) / 2.0,
                        )
                    )
                    hit = {
                        "term": term,
                        "row_idx": row_idx,
                        "row_idx_start": row_idx,
                        "row_idx_end": row_idx,
                        "video_id": str(
                            row.get("video_id", "")
                        ),
                        "start_time": float(
                            row.get("start_time", mid)
                        ),
                        "end_time": float(
                            row.get("end_time", mid)
                        ),
                        "mid_time": mid,
                        "text": text,
                        "match_kind": str(
                            quality.get("match_kind", "")
                        ),
                        "strength": str(
                            quality.get("strength", "reject")
                        ),
                        "standalone_rescue": bool(
                            quality.get(
                                "standalone_rescue",
                                False,
                            )
                        ),
                        "coverage": float(
                            quality.get("coverage", 0.0)
                        ),
                        "fuzzy": float(
                            quality.get("fuzzy", 0.0)
                        ),
                        "phrase_match": bool(
                            quality.get("phrase_match", False)
                        ),
                        "quality": float(
                            quality.get("quality", 0.0)
                        ),
                        "bm25_raw": float(scores[row_idx]),
                    }
                else:
                    hit = self._asr_adjacent_rescue(
                        term,
                        row_idx,
                    )
                    if hit is not None:
                        hit.setdefault("strength", "strong")
                        hit.setdefault("standalone_rescue", True)
                        hit["bm25_raw"] = float(
                            scores[row_idx]
                        )

                if hit is None:
                    continue

                key = (
                    term.casefold(),
                    int(hit.get("row_idx_start", row_idx)),
                    int(hit.get("row_idx_end", row_idx)),
                )
                if key in seen:
                    continue
                seen.add(key)

                if bool(hit.get("standalone_rescue", False)):
                    if strong_rank >= per_term_k:
                        continue
                    strong_rank += 1
                    rank_prior = 1.0 / (
                        1.0 + (strong_rank - 1) / 20.0
                    )
                else:
                    # Keep a limited weak set for local corroboration, but do
                    # not let it consume the strong quota.
                    if weak_rank >= per_term_k:
                        continue
                    weak_rank += 1
                    rank_prior = 1.0 / (
                        1.0 + (weak_rank - 1) / 40.0
                    )

                hit["score"] = float(
                    max(
                        0.0,
                        min(
                            1.0,
                            float(hit.get("quality", 0.0))
                            * (0.90 + 0.10 * rank_prior),
                        ),
                    )
                )
                out.append(hit)

        out.sort(
            key=lambda x: (
                bool(x.get("standalone_rescue", False)),
                float(x.get("score", 0.0)),
                float(x.get("coverage", 0.0)),
                float(x.get("fuzzy", 0.0)),
            ),
            reverse=True,
        )
        return out

    def _select_asr_union_gids(self, hits: Sequence[Dict[str, Any]], existing_gids: set[int], *, union_k: int = 18,
                               max_per_video: int = 2, min_score: float = 0.58) -> Tuple[List[int], List[Dict[str, Any]]]:
        selected: List[int] = []
        detail: List[Dict[str, Any]] = []
        seen = set(existing_gids)
        per_video: Dict[str, int] = defaultdict(int)
        for hit in hits:
            if not bool(hit.get("standalone_rescue", False)):
                continue
            if float(hit.get("score", 0.0)) < float(min_score): continue
            vid = str(hit.get("video_id", ""))
            if not vid or per_video[vid] >= max(1, int(max_per_video)): continue
            gid = self._nearest_gid_in_video(vid, float(hit.get("mid_time", 0.0)))
            if gid is None or gid in seen: continue
            seen.add(gid); per_video[vid] += 1; selected.append(int(gid))
            detail.append({**dict(hit), "gid": int(gid), "scene_id": str(self.frames[int(gid)].scene_id)})
            if len(selected) >= max(0, int(union_k)): break
        return selected, detail

    def _asr_scores_with_evidence(self, terms: Sequence[str], candidate_gids: set[int], *, window_s: float = 14.0, accepted_hits: Sequence[Dict[str, Any]] | None = None) -> Tuple[Dict[int, float], Dict[int, Dict[str, Any]]]:
        if self.asr_index is None or not terms or not candidate_gids:
            return {}, {}
        hits=list(accepted_hits) if accepted_hits is not None else self._asr_search_hits(terms,per_term_k=160)
        by_video=defaultdict(list)
        for hit in hits:
            vid=str(hit.get("video_id",""))
            if vid:by_video[vid].append(dict(hit))
        scores={}; evidence={}
        for gid in candidate_gids:
            if gid<0 or gid>=len(self.frames):continue
            f=self.frames[gid]; ft=float(f.timestamp)
            nearby=[h for h in by_video.get(str(f.video_id),[]) if abs(float(h.get("mid_time",0))-ft)<=float(window_s)]
            if not nearby:continue
            best=max(nearby,key=lambda h:(float(h.get("score",0)),-abs(float(h.get("mid_time",0))-ft)))
            sc=float(max(0.0,min(1.0,float(best.get("score",0)))))
            if sc<=0:continue
            scores[gid]=sc; evidence[gid]={**best,"frame_time":ft,"delta_s":float(best.get("mid_time",0))-ft,"window_s":float(window_s),"normalized_score":sc,"calibration":"absolute lexical quality; no candidate-set minmax"}
        return scores,evidence

    def _asr_scores(
        self,
        terms: Sequence[str],
        candidate_gids: set[int],
        *,
        window_s: float = 14.0,
    ) -> Dict[int, float]:
        scores, _ = self._asr_scores_with_evidence(
            terms,
            candidate_gids,
            window_s=window_s,
        )
        return scores

    @staticmethod
    def _best_asr_video_evidence(
        asr_hits: Sequence[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """Strongest ASR hit anywhere in each video used by video prior."""
        best: Dict[str, Dict[str, Any]] = {}
        for hit in asr_hits:
            if not bool(hit.get("standalone_rescue", False)):
                continue
            vid = str(hit.get("video_id", ""))
            if not vid:
                continue
            if (
                vid not in best
                or float(hit.get("score", 0.0))
                > float(best[vid].get("score", 0.0))
            ):
                best[vid] = dict(hit)
        return best

    @staticmethod
    def _name_similarity(a: str, b: str) -> float:
        a, b = str(a).casefold().strip(), str(b).casefold().strip()
        aliases = {"motorbike": "motorcycle", "bike": "bicycle", "people": "person", "man": "person", "woman": "person"}
        a, b = aliases.get(a, a), aliases.get(b, b)
        return 1.0 if a == b else difflib.SequenceMatcher(None, a, b).ratio()


    @staticmethod
    def _is_cycling_query(text: str) -> bool:
        return bool(re.search(
            r"\b(?:xe\s+đạp|đua\s+xe\s+đạp|tay\s+đua|vận\s+động\s+viên|"
            r"ghi-?đông|mũ\s+bảo\s+hiểm|cyclist|cycling|bicycle)\b",
            str(text or ""),
            re.I,
        ))

    def _cycling_context_score(
        self,
        gid: int,
        *,
        window_s: float = 8.0,
    ) -> float:
        if gid < 0 or gid >= len(self.frames):
            return 0.0
        frame = self.frames[gid]
        vid = str(frame.video_id)
        gids = self.by_video.get(vid) or []
        times = self.video_times.get(vid) or []
        if not gids:
            return 0.0

        center = float(frame.timestamp)
        left = bisect.bisect_left(
            times,
            center - float(window_s),
        )
        right = bisect.bisect_right(
            times,
            center + float(window_s),
        )

        best_bicycle = 0.0
        best_people = 0.0
        supporting = 0
        checked = 0
        for local_idx in range(left, right):
            ngid = int(gids[local_idx])
            objs = self.objects_by_gid.get(
                ngid,
                {},
            ) or {}
            bike = objs.get(
                "bicycle",
                {},
            ) or {}
            person = objs.get(
                "person",
                {},
            ) or {}

            bike_conf = float(
                bike.get(
                    "max_confidence",
                    bike.get(
                        "max_conf",
                        0.0,
                    ),
                )
                or 0.0
            )
            bike_count = int(
                bike.get(
                    "count",
                    0,
                )
                or 0
            )
            person_conf = float(
                person.get(
                    "max_confidence",
                    person.get(
                        "max_conf",
                        0.0,
                    ),
                )
                or 0.0
            )
            person_count = int(
                person.get(
                    "count",
                    0,
                )
                or 0
            )

            best_bicycle = max(
                best_bicycle,
                bike_conf
                * min(
                    1.0,
                    bike_count / 2.0,
                ),
            )
            best_people = max(
                best_people,
                person_conf
                * min(
                    1.0,
                    person_count / 3.0,
                ),
            )
            if (
                bike_count >= 1
                and person_count >= 1
            ):
                supporting += 1
            checked += 1

        persistence = (
            supporting / checked
            if checked
            else 0.0
        )
        return self._clip01(
            0.62 * best_bicycle
            + 0.23 * best_people
            + 0.15 * persistence
        )

    @staticmethod
    def _pixel_colour_score(
        rgb: np.ndarray,
        colour: str,
    ) -> float:
        if rgb.size == 0:
            return 0.0
        arr = rgb.reshape(
            -1,
            3,
        ).astype(
            np.float32
        )
        R = arr[:, 0]
        G = arr[:, 1]
        B = arr[:, 2]
        mean = (
            R + G + B
        ) / 3.0
        spread = (
            np.maximum.reduce(
                [R, G, B]
            )
            - np.minimum.reduce(
                [R, G, B]
            )
        )
        key = str(
            colour or ""
        ).casefold()

        if "trắng" in key:
            mask = (
                (mean >= 175)
                & (spread <= 65)
            )
        elif "đen" in key:
            mask = mean <= 75
        elif "đỏ" in key:
            mask = (
                (R >= 105)
                & (R >= 1.25 * G)
                & (R >= 1.25 * B)
            )
        elif "cam" in key:
            mask = (
                (R >= 135)
                & (G >= 55)
                & (G <= 185)
                & (B <= 120)
                & (R > G)
            )
        elif "vàng" in key:
            mask = (
                (R >= 145)
                & (G >= 120)
                & (B <= 135)
                & (R >= G * 0.85)
            )
        elif "xanh lá" in key:
            mask = (
                (G >= 85)
                & (G >= 1.15 * R)
                & (G >= 1.10 * B)
            )
        elif "xanh" in key:
            dark = (
                "đậm" in key
            )
            mask = (
                (
                    B >= (
                        65
                        if dark
                        else 90
                    )
                )
                & (B >= 1.10 * R)
                & (B >= 1.05 * G)
            )
            if dark:
                mask &= (
                    mean <= 155
                )
        elif "tím" in key:
            mask = (
                (R >= 70)
                & (B >= 80)
                & (B >= 1.05 * G)
                & (R >= 0.75 * B)
            )
        elif "hồng" in key:
            mask = (
                (R >= 145)
                & (B >= 90)
                & (R >= 1.10 * G)
            )
        else:
            return 0.0

        return float(
            max(
                0.0,
                min(
                    1.0,
                    float(mask.mean())
                    / 0.22,
                ),
            )
        )

    def _role_colour_score(
        self,
        frame_path: str,
        yoloe_detail: Dict[str, Any],
        role_slots: Sequence[Dict[str, str]],
    ) -> Tuple[float, Dict[str, Any]]:
        roles = [
            dict(row)
            for row in role_slots
            if isinstance(row, dict)
            and any(
                str(
                    row.get(
                        key,
                        "",
                    )
                ).strip()
                for key in (
                    "torso_color_vi",
                    "head_color_vi",
                    "bottom_color_vi",
                )
            )
        ][:4]
        if not roles:
            return 0.0, {
                "reason": (
                    "no colour-bearing roles"
                )
            }

        detections = list(
            (yoloe_detail or {}).get(
                "detections",
                [],
            )
        )
        persons = [
            row
            for row in detections
            if str(
                row.get(
                    "class_name",
                    "",
                )
            ).casefold()
            in {
                "person",
                "cyclist",
                "rider",
            }
            and float(
                row.get(
                    "confidence",
                    0.0,
                )
            )
            >= 0.15
        ][:10]
        if not persons:
            return 0.0, {
                "reason": (
                    "no YOLOE person boxes"
                )
            }

        try:
            from PIL import Image
            image = np.asarray(
                Image.open(
                    frame_path
                ).convert("RGB")
            )
        except Exception as exc:
            return 0.0, {
                "reason": (
                    f"image load failed: "
                    f"{type(exc).__name__}: "
                    f"{exc}"
                )
            }

        h, w = image.shape[:2]
        prepared = []
        for person in persons:
            x1, y1, x2, y2 = [
                int(
                    round(
                        float(v)
                    )
                )
                for v in person.get(
                    "xyxy",
                    [0, 0, 0, 0],
                )
            ]
            x1 = max(
                0,
                min(
                    w - 1,
                    x1,
                ),
            )
            x2 = max(
                x1 + 1,
                min(
                    w,
                    x2,
                ),
            )
            y1 = max(
                0,
                min(
                    h - 1,
                    y1,
                ),
            )
            y2 = max(
                y1 + 1,
                min(
                    h,
                    y2,
                ),
            )
            ph = max(
                1,
                y2 - y1,
            )
            pad_x = int(
                (x2 - x1)
                * 0.12
            )
            cx1 = min(
                x2 - 1,
                x1 + pad_x,
            )
            cx2 = max(
                cx1 + 1,
                x2 - pad_x,
            )
            prepared.append({
                "bbox": [
                    x1,
                    y1,
                    x2,
                    y2,
                ],
                "confidence": float(
                    person.get(
                        "confidence",
                        0.0,
                    )
                ),
                "head": image[
                    y1:
                    y1
                    + max(
                        1,
                        int(
                            ph * 0.30
                        ),
                    ),
                    cx1:cx2,
                ],
                "torso": image[
                    y1
                    + int(
                        ph * 0.25
                    ):
                    y1
                    + max(
                        int(
                            ph * 0.70
                        ),
                        int(
                            ph * 0.25
                        )
                        + 1,
                    ),
                    cx1:cx2,
                ],
                "bottom": image[
                    y1
                    + int(
                        ph * 0.60
                    ):
                    y2,
                    cx1:cx2,
                ],
            })

        matrix = []
        details = []
        for role in roles:
            row_scores = []
            row_details = []
            for person in prepared:
                total = 0.0
                denom = 0.0
                detail = {}
                for field, region, weight in (
                    (
                        "head_color_vi",
                        "head",
                        0.35,
                    ),
                    (
                        "torso_color_vi",
                        "torso",
                        0.45,
                    ),
                    (
                        "bottom_color_vi",
                        "bottom",
                        0.20,
                    ),
                ):
                    colour = str(
                        role.get(
                            field,
                            "",
                        )
                    ).strip()
                    if not colour:
                        continue
                    score = (
                        self._pixel_colour_score(
                            person[region],
                            colour,
                        )
                    )
                    detail[field] = {
                        "colour": colour,
                        "score": float(
                            score
                        ),
                    }
                    total += (
                        weight * score
                    )
                    denom += weight
                score = (
                    total / denom
                    if denom
                    else 0.0
                )
                score *= (
                    0.80
                    + 0.20
                    * self._clip01(
                        person[
                            "confidence"
                        ]
                    )
                )
                row_scores.append(
                    float(score)
                )
                row_details.append(
                    detail
                )
            matrix.append(
                row_scores
            )
            details.append(
                row_details
            )

        assign_count = min(
            len(roles),
            len(prepared),
        )
        best_score = 0.0
        best_assignment = []
        for chosen_roles in itertools.combinations(
            range(len(roles)),
            assign_count,
        ):
            for person_perm in itertools.permutations(
                range(len(prepared)),
                assign_count,
            ):
                values = [
                    matrix[role_idx][
                        person_idx
                    ]
                    for role_idx, person_idx
                    in zip(
                        chosen_roles,
                        person_perm,
                    )
                ]
                if not values:
                    continue
                score = (
                    0.68
                    * (
                        sum(values)
                        / len(values)
                    )
                    + 0.32
                    * min(values)
                )
                if score > best_score:
                    best_score = float(
                        score
                    )
                    best_assignment = [
                        {
                            "role": roles[
                                role_idx
                            ],
                            "bbox": prepared[
                                person_idx
                            ]["bbox"],
                            "score": float(
                                matrix[
                                    role_idx
                                ][
                                    person_idx
                                ]
                            ),
                            "detail": details[
                                role_idx
                            ][
                                person_idx
                            ],
                        }
                        for (
                            role_idx,
                            person_idx,
                        )
                        in zip(
                            chosen_roles,
                            person_perm,
                        )
                    ]

        coverage = (
            assign_count
            / max(
                len(roles),
                1,
            )
        )
        final = self._clip01(
            best_score
            * (
                0.75
                + 0.25 * coverage
            )
        )
        return final, {
            "roles": roles,
            "person_count": int(
                len(prepared)
            ),
            "coverage": float(
                coverage
            ),
            "assignment": (
                best_assignment
            ),
        }


    def _object_constraint_score(self, gid: int, constraints: Sequence[ObjectConstraint]) -> Tuple[float, bool, Dict[str, Any]]:
        if not constraints:
            return 0.0, True, {}
        objs = self.objects_by_gid.get(gid, {}) or {}
        parts, hard_ok, detail = [], True, {}
        for c in constraints:
            best_name, best_sim, best_obj = None, 0.0, None
            for name, obj in objs.items():
                sim = self._name_similarity(c.name, name)
                if sim > best_sim:
                    best_name, best_sim, best_obj = name, sim, obj
            obj = best_obj or {}
            conf = float(obj.get("max_confidence", obj.get("max_conf", 0.0)) or 0.0)
            count = int(obj.get("count", 0) or 0)
            area = float(obj.get("total_area", 0.0) or 0.0)
            presence = best_sim * conf
            score = presence
            if c.count is not None:
                target = max(0, int(c.count))
                if c.comparator == "greater_than":
                    count_match = 1.0 if count > target else count / max(target + 1, 1)
                elif c.comparator == "at_least":
                    count_match = 1.0 if count >= target else count / max(target, 1)
                else:
                    count_match = math.exp(-abs(count - target) / max(target, 1))
                score = 0.55 * presence + 0.45 * count_match
            if c.min_total_area is not None:
                score = 0.7 * score + 0.3 * min(1.0, area / max(float(c.min_total_area), 1e-6))
            ok = best_sim >= 0.72 and conf >= float(c.min_confidence)
            if c.hard and not ok:
                hard_ok = False
            parts.append(score)
            detail[c.name] = {
                "matched": best_name,
                "similarity": best_sim,
                "confidence": conf,
                "count": count,
                "total_area": area,
                "score": score,
            }
        return float(sum(parts) / max(len(parts), 1)), hard_ok, detail

    @staticmethod
    def _clip01(value: float) -> float:
        return float(max(0.0, min(1.0, float(value))))

    def _aggregate_video_priors(
        self,
        visual: Dict[int, float],
        *,
        ocr_hits: Sequence[Tuple[str, OCRSearchHit]],
        asr_hits: Sequence[Dict[str, Any]],
        facet_union_detail: Sequence[Dict[str, Any]],
        top_videos: int = 8,
    ) -> List[Dict[str, Any]]:
        comps: Dict[str, Dict[str, float]] = defaultdict(
            lambda: {"visual": 0.0, "ocr": 0.0, "asr": 0.0, "facet": 0.0}
        )
        visual_counts: Dict[str, int] = defaultdict(int)
        for rank, (gid, _score) in enumerate(
            sorted(visual.items(), key=lambda item: float(item[1]), reverse=True),
            start=1,
        ):
            vid = str(self.frames[int(gid)].video_id)
            comps[vid]["visual"] = max(
                comps[vid]["visual"],
                float(self._language_rank_support(rank, rrf_k=60.0)),
            )
            visual_counts[vid] += 1
        for _term, hit in ocr_hits:
            if not self._is_effective_ocr_hit(hit):
                continue
            scale = {"phrase": 1.0, "all_terms": 0.94, "fuzzy": 0.70}.get(
                str(hit.match_kind), 0.0
            )
            vid = str(hit.video_id)
            comps[vid]["ocr"] = max(
                comps[vid]["ocr"], self._clip01(hit.search_score) * scale
            )
        for hit in asr_hits:
            if not bool(hit.get("standalone_rescue", False)):
                continue
            vid = str(hit.get("video_id", ""))
            if vid:
                comps[vid]["asr"] = max(
                    comps[vid]["asr"], self._clip01(hit.get("score", 0.0))
                )
        for row in facet_union_detail:
            vid = str(row.get("video_id", ""))
            if vid:
                comps[vid]["facet"] = max(
                    comps[vid]["facet"], self._clip01(row.get("proposal_score", 0.0))
                )

        ranked: List[Dict[str, Any]] = []
        for vid, values in comps.items():
            nonzero = sorted([float(v) for v in values.values() if float(v) > 0], reverse=True)
            if not nonzero:
                continue
            strongest = nonzero[0]
            second = nonzero[1] if len(nonzero) > 1 else 0.0
            agreement = sum(1 for v in nonzero if v >= 0.45)
            score = (
                0.72 * strongest
                + 0.20 * second
                + 0.04 * min(agreement, 2)
                + 0.04 * min(visual_counts.get(vid, 0) / 3.0, 1.0)
            )
            ranked.append({
                "video_id": vid,
                "score": self._clip01(score),
                "primary_source": max(values, key=lambda key: values[key]),
                "components": {k: float(v) for k, v in values.items()},
                "visual_candidate_count": int(visual_counts.get(vid, 0)),
            })
        ranked.sort(key=lambda row: float(row["score"]), reverse=True)
        return ranked[: max(1, int(top_videos))]

    def _canonical_video_rescan(
        self,
        video_priors: Sequence[Dict[str, Any]],
        *,
        prompts: Sequence[str],
        qmat: np.ndarray,
        prompts_en: Sequence[str],
        qmat_en: np.ndarray,
        prompt_weights_vi: Dict[str, float],
        prompt_weights_en: Dict[str, float],
        facets: Sequence[str],
        facet_weights: Dict[str, float],
        facet_qmat: np.ndarray,
        facet_tops: Sequence[Tuple[np.ndarray, np.ndarray]],
        query_mode: str,
        context_weight: float,
        per_video: int = 3,
        max_total: int = 24,
    ) -> Tuple[List[int], Dict[int, float], List[Dict[str, Any]]]:
        selected: List[int] = []
        local_scores: Dict[int, float] = {}
        trace: List[Dict[str, Any]] = []
        for prior in video_priors:
            vid = str(prior.get("video_id", ""))
            gids = list(self.by_video.get(vid) or [])
            if not gids:
                continue
            base = self._score_gids_bilingual(
                gids, prompts, qmat, prompts_en, qmat_en,
                prompt_weights_vi=prompt_weights_vi,
                prompt_weights_en=prompt_weights_en,
                context_weight=context_weight,
            )
            detail_scores: Dict[int, float] = {}
            if facets and len(facet_tops) == len(facets):
                detail_scores, _ = self._facet_detail_scores(
                    gids, facets, facet_weights, facet_qmat, facet_tops,
                    temporal_video_mode=False,
                )
            detail_scale = 0.11 if str(query_mode) == "structured_single" else 0.065
            prior_score = self._clip01(prior.get("score", 0.0))
            combined = [
                (
                    int(gid),
                    float(base.get(gid, -1e9))
                    + detail_scale * float(detail_scores.get(gid, 0.0))
                    + 0.025 * prior_score,
                )
                for gid in gids
            ]
            combined.sort(key=lambda item: item[1], reverse=True)
            scene_seen = set()
            local_rows = []
            for local_rank, (gid, score) in enumerate(combined, start=1):
                scene = str(self.frames[gid].scene_id)
                if scene in scene_seen:
                    continue
                scene_seen.add(scene)
                selected.append(gid)
                local_scores[gid] = float(score)
                local_rows.append({
                    "gid": int(gid),
                    "scene_id": scene,
                    "timestamp": float(self.frames[gid].timestamp),
                    "raw_frame_idx": int(self.frames[gid].raw_frame_idx),
                    "local_score": float(score),
                    "visual_score": float(base.get(gid, 0.0)),
                    "detail_score": float(detail_scores.get(gid, 0.0)),
                    "local_rank": int(local_rank),
                })
                if len(local_rows) >= max(1, int(per_video)):
                    break
            trace.append({**dict(prior), "canonical_keyframes": len(gids), "rescanned": local_rows})
            if len(selected) >= max(1, int(max_total)):
                break
        return selected[: max(1, int(max_total))], local_scores, trace

    def search(
        self,
        spec: QuerySpec,
        *,
        raw_pool_k: int = 500,
        candidate_k: int = 200,
        output_k: int = 100,
        context_weight: float = 0.0,
        max_per_scene: int = 1,
        max_per_video: int = 4,
        ocr_weight: float | None = None,
        asr_weight: float | None = None,
        weak_asr_weight: float | None = None,
        object_weight: float | None = None,
        asr_window_s: float = 14.0,
        asr_candidate_per_term: int = 80,
        asr_union_k: int = 18,
        asr_union_per_video: int = 2,
        ocr_evidence_window_s: float = 5.0,
        ocr_candidate_per_term: int = 120,
        ocr_union_k: int = 24,
        ocr_union_per_video: int = 3,
        facet_weight: float | None = None,
        facet_candidate_per_prompt: int = 120,
        facet_union_k: int = 0,
        facet_union_per_video: int = 3,
        yoloe_weight: float = 0.050,
        yoloe_top_n: int = 16,
        video_rescan: bool = True,
        video_prior_top_videos: int = 8,
        video_rescan_per_video: int = 3,
        video_rescan_max_total: int = 24,
        video_prior_weight: float = 0.035,
        video_rescan_weight: float = 0.025,
        local_ocr_weight: float = 0.18,
        cycling_context_weight: float = 0.040,
        role_colour_weight: float = 0.055,
        submission_portfolio: bool = True,
    ) -> List[Dict[str, Any]]:
        """SigLIP2 coarse retrieval -> selective candidate union -> rerank.

        does not perform blind global multimodal fusion.  Visual SigLIP2 is
        the coarse backbone.  OCR/ASR/objects are routed conditionally.  Strong
        OCR phrase/all-token (and only high-confidence fuzzy) hits may *add* a
        small number of candidates before reranking so small text missed by
        SigLIP is still recoverable; weaker OCR hits can only provide evidence
        to candidates already in the union.
        """
        facet_weight_explicit = facet_weight is not None
        prompts = [str(x).strip() for x in (spec.visual_prompts or [spec.raw_text]) if str(x).strip()]
        if not prompts:
            prompts = [str(spec.raw_text).strip()]
        prompts_en = [
            str(x).strip()
            for x in getattr(spec, "visual_prompts_en", [])
            if str(x).strip()
        ]

        qmat = self.encode_texts(prompts)
        qmat_en = (
            self.encode_texts(prompts_en)
            if prompts_en
            else np.empty((0, self.emb.shape[1]), dtype=np.float32)
        )
        visual, visual_trace = self.bilingual_visual_candidates(
            prompts,
            prompts_en,
            prompt_weights_vi=spec.visual_prompt_weights,
            prompt_weights_en=getattr(spec, "visual_prompt_weights_en", {}),
            encoded_vi=qmat,
            encoded_en=qmat_en if prompts_en else None,
            raw_pool_k=raw_pool_k,
            candidate_k=max(candidate_k, output_k),
            context_weight=context_weight,
            max_per_scene=max_per_scene,
            max_per_video=max_per_video,
        )
        visual_trace["visual_language"] = dict(
            getattr(spec, "visual_language_trace", {}) or {}
        )
        if not visual:
            return []

        backbone_rank = {
            int(gid): int(rank)
            for rank, gid in enumerate(list(visual.keys()), start=1)
        }

        # --- Fine-grained visual facets --------------------------------------
        facets = [str(x).strip() for x in spec.visual_facets if str(x).strip()]
        facet_qmat = self.encode_texts(facets) if facets else np.empty((0, self.emb.shape[1]), dtype=np.float32)
        facet_union_gids: List[int] = []
        facet_union_detail: List[Dict[str, Any]] = []
        facet_tops: List[Tuple[np.ndarray, np.ndarray]] = []
        if facets and int(facet_union_k) <= 0 and str(spec.query_mode) == "structured_single":
            facet_union_k = 72
            facet_candidate_per_prompt = max(int(facet_candidate_per_prompt), 180)

        if facets:
            facet_union_gids, facet_tops, facet_union_detail = self._facet_candidate_union(
                facets,
                spec.visual_facet_weights,
                facet_qmat,
                set(visual),
                per_facet_k=max(20, int(facet_candidate_per_prompt)),
                union_k=max(0, int(facet_union_k)),
                max_per_video=max(1, int(facet_union_per_video)),
                context_weight=context_weight,
            )
            if facet_union_gids:
                union_visual = self._score_gids_bilingual(
                    facet_union_gids,
                    prompts,
                    qmat,
                    prompts_en,
                    qmat_en,
                    prompt_weights_vi=spec.visual_prompt_weights,
                    prompt_weights_en=getattr(spec, "visual_prompt_weights_en", {}),
                    context_weight=context_weight,
                )
                for gid in facet_union_gids:
                    if gid not in visual and gid in union_visual:
                        visual[gid] = float(union_visual[gid])

        has_ocr = bool(spec.ocr_terms and (self.ocr_search is not None or self.ocr_index is not None))
        has_asr = bool(spec.asr_terms and self.asr_index is not None)
        has_weak_asr = bool(getattr(spec, "asr_weak_terms", []) and self.asr_index is not None)
        has_obj = bool(spec.object_constraints and self.objects_by_gid)
        if ocr_weight is None:
            routed = max(
                0.0,
                min(1.0, float(spec.channel_weights.get("ocr", 1.0 if spec.ocr_terms else 0.0) or 0.0)),
            )
            ocr_weight = (0.15 if has_asr else 0.30) * routed if has_ocr else 0.0
        if asr_weight is None:
            routed = max(
                0.0,
                min(1.0, float(spec.channel_weights.get("asr", 1.0 if spec.asr_terms else 0.0) or 0.0)),
            )
            asr_weight = (0.15 if has_ocr else 0.30) * routed if has_asr else 0.0
        if weak_asr_weight is None:
            routed_weak = max(
                0.0,
                min(1.0, float(spec.channel_weights.get("asr_weak", 1.0 if getattr(spec, "asr_weak_terms", []) else 0.0) or 0.0)),
            )
            weak_asr_weight = 0.060 * routed_weak if has_weak_asr else 0.0
        if object_weight is None:
            object_weight = 0.12 if has_obj else 0.0
        if str(spec.query_mode) == "structured_single":
            object_weight = min(
                float(object_weight),
                0.050,
            )
            yoloe_weight = min(
                float(yoloe_weight),
                0.025,
            )

        # --- OCR candidate generation / union ---------------------------------
        ocr_term_hits: List[Tuple[str, OCRSearchHit]] = []
        ocr_union_gids: List[int] = []
        ocr_union_detail: List[Dict[str, Any]] = []
        ocr_error: str | None = None
        if float(ocr_weight) > 0.0 and self.ocr_search is not None:
            try:
                ocr_term_hits = self._ocr_search_hits(
                    spec.ocr_terms,
                    per_term_k=max(1, int(ocr_candidate_per_term)),
                )
                ocr_union_gids, ocr_union_detail = self._select_ocr_union_gids(
                    ocr_term_hits,
                    set(visual),
                    union_k=max(0, int(ocr_union_k)),
                    max_per_video=max(1, int(ocr_union_per_video)),
                )
                if ocr_union_gids:
                    # Score externally sourced OCR candidates in the exact same
                    # SigLIP query space.  No artificial visual floor is assigned.
                    union_visual = self._score_gids_bilingual(
                        ocr_union_gids,
                        prompts,
                        qmat,
                        prompts_en,
                        qmat_en,
                        prompt_weights_vi=spec.visual_prompt_weights,
                        prompt_weights_en=getattr(spec, "visual_prompt_weights_en", {}),
                        context_weight=context_weight,
                    )
                    for gid in ocr_union_gids:
                        if gid not in visual and gid in union_visual:
                            visual[gid] = float(union_visual[gid])
            except Exception as exc:
                # OCR is an auxiliary evidence channel. One malformed/expensive
                # lexical query must never take down an otherwise valid KIS search.
                ocr_error = f"{type(exc).__name__}: {exc}"
                ocr_term_hits = []
                ocr_union_gids = []
                ocr_union_detail = []

        # --- ASR candidate generation / union ---------------------------------
        asr_term_hits: List[Dict[str, Any]] = []
        asr_union_gids: List[int] = []
        asr_union_detail: List[Dict[str, Any]] = []
        if float(asr_weight) > 0.0 and self.asr_index is not None:
            try:
                asr_term_hits = self._asr_search_hits(spec.asr_terms, per_term_k=max(1, int(asr_candidate_per_term)))
                asr_union_gids, asr_union_detail = self._select_asr_union_gids(
                    asr_term_hits, set(visual), union_k=max(0, int(asr_union_k)),
                    max_per_video=max(1, int(asr_union_per_video)),
                )
                if asr_union_gids:
                    union_visual = self._score_gids_bilingual(
                        asr_union_gids, prompts, qmat, prompts_en, qmat_en,
                        prompt_weights_vi=spec.visual_prompt_weights,
                        prompt_weights_en=getattr(spec, "visual_prompt_weights_en", {}),
                        context_weight=context_weight,
                    )
                    for gid in asr_union_gids:
                        if gid not in visual and gid in union_visual:
                            visual[gid] = float(union_visual[gid])
            except Exception as exc:
                visual_trace["asr_union_error"] = f"{type(exc).__name__}: {exc}"
                asr_term_hits = []; asr_union_gids = []; asr_union_detail = []

        # --- Weak ASR corroboration -------------------------------------------
        weak_asr_term_hits: List[Dict[str, Any]] = []
        if float(weak_asr_weight) > 0.0 and self.asr_index is not None and getattr(spec, "asr_weak_terms", None):
            try:
                weak_asr_term_hits = self._asr_search_hits(
                    spec.asr_weak_terms,
                    per_term_k=max(1, int(asr_candidate_per_term)),
                )
                for hit in weak_asr_term_hits:
                    hit["source_strength"] = str(hit.get("strength", ""))
                    hit["source_standalone_rescue"] = bool(hit.get("standalone_rescue", False))
                    hit["strength"] = "weak_route"
                    hit["standalone_rescue"] = False
            except Exception as exc:
                visual_trace["weak_asr_error"] = f"{type(exc).__name__}: {exc}"
                weak_asr_term_hits = []

        # --- Hierarchical video prior + canonical within-video rescan ---------
        video_prior_rows: List[Dict[str, Any]] = []
        video_rescan_gids: List[int] = []
        video_rescan_scores: Dict[int, float] = {}
        video_rescan_trace: List[Dict[str, Any]] = []
        video_prior_by_video: Dict[str, float] = {}
        visual_before_video_rescan = set(visual)
        should_video_rescan = bool(
            video_rescan
            and (
                str(spec.query_mode) in {
                    "structured_single", "complex_single", "temporal_multi",
                    "temporal_multi_llm", "temporal_multi_fallback",
                }
                or bool(spec.ocr_terms)
                or bool(getattr(spec, "ocr_local_terms", []))
                or bool(spec.asr_terms)
            )
        )
        if should_video_rescan:
            try:
                video_prior_rows = self._aggregate_video_priors(
                    visual,
                    ocr_hits=ocr_term_hits,
                    asr_hits=asr_term_hits,
                    facet_union_detail=facet_union_detail,
                    top_videos=max(1, int(video_prior_top_videos)),
                )
                video_prior_by_video = {
                    str(row["video_id"]): float(row["score"])
                    for row in video_prior_rows
                }
                video_rescan_gids, video_rescan_scores, video_rescan_trace = self._canonical_video_rescan(
                    video_prior_rows,
                    prompts=prompts, qmat=qmat,
                    prompts_en=prompts_en, qmat_en=qmat_en,
                    prompt_weights_vi=spec.visual_prompt_weights,
                    prompt_weights_en=getattr(spec, "visual_prompt_weights_en", {}),
                    facets=facets,
                    facet_weights=spec.visual_facet_weights,
                    facet_qmat=facet_qmat,
                    facet_tops=facet_tops,
                    query_mode=str(spec.query_mode),
                    context_weight=context_weight,
                    per_video=max(1, int(video_rescan_per_video)),
                    max_total=max(1, int(video_rescan_max_total)),
                )
                if video_rescan_gids:
                    local_visual = self._score_gids_bilingual(
                        video_rescan_gids,
                        prompts, qmat, prompts_en, qmat_en,
                        prompt_weights_vi=spec.visual_prompt_weights,
                        prompt_weights_en=getattr(spec, "visual_prompt_weights_en", {}),
                        context_weight=context_weight,
                    )
                    for gid in video_rescan_gids:
                        if gid not in visual and gid in local_visual:
                            visual[gid] = float(local_visual[gid])
            except Exception as exc:
                visual_trace["video_rescan_error"] = f"{type(exc).__name__}: {exc}"
                video_prior_rows = []
                video_rescan_gids = []
                video_rescan_scores = {}
                video_rescan_trace = []
                video_prior_by_video = {}
        visual_trace["video_prior"] = {
            "enabled": bool(should_video_rescan),
            "top_videos": video_prior_rows,
            "rescan": video_rescan_trace,
            "rescan_count": int(len(video_rescan_gids)),
            "prior_weight": float(video_prior_weight),
            "rescan_weight": float(video_rescan_weight),
        }
        video_rescan_new_set = set(video_rescan_gids) - visual_before_video_rescan

        # Local-only OCR after the candidate-video list is known.
        local_ocr_hits: List[
            Tuple[str, OCRSearchHit]
        ] = []
        local_ocr_union_gids: List[int] = []
        local_ocr_union_detail: List[
            Dict[str, Any]
        ] = []
        local_ocr_scores: Dict[
            int,
            float,
        ] = {}
        local_ocr_evidence: Dict[int, Dict[str, Any]] = {}

        if (
            self.ocr_search is not None
            and getattr(
                spec,
                "ocr_local_terms",
                None,
            )
            and video_prior_rows
        ):
            candidate_video_ids = [
                str(
                    row.get(
                        "video_id",
                        "",
                    )
                )
                for row in video_prior_rows
                if str(
                    row.get(
                        "video_id",
                        "",
                    )
                )
            ]
            try:
                for term in list(
                    spec.ocr_local_terms
                ):
                    local_ocr_hits.extend(
                        (
                            str(term),
                            hit,
                        )
                        for hit
                        in self.ocr_search.search_in_videos(
                            str(term),
                            candidate_video_ids,
                            limit=120,
                        )
                    )

                (
                    local_ocr_union_gids,
                    local_ocr_union_detail,
                ) = (
                    self._select_ocr_union_gids(
                        local_ocr_hits,
                        set(visual),
                        union_k=16,
                        max_per_video=3,
                    )
                )

                if local_ocr_union_gids:
                    union_visual = (
                        self._score_gids_bilingual(
                            local_ocr_union_gids,
                            prompts,
                            qmat,
                            prompts_en,
                            qmat_en,
                            prompt_weights_vi=(
                                spec.visual_prompt_weights
                            ),
                            prompt_weights_en=(
                                getattr(
                                    spec,
                                    "visual_prompt_weights_en",
                                    {},
                                )
                            ),
                            context_weight=(
                                context_weight
                            ),
                        )
                    )
                    for gid in local_ocr_union_gids:
                        if (
                            gid not in visual
                            and gid
                            in union_visual
                        ):
                            visual[gid] = float(
                                union_visual[
                                    gid
                                ]
                            )

                local_ocr_scores, local_ocr_evidence = self._ocr_scores_with_evidence(
                    local_ocr_hits,
                    set(visual),
                    window_s=max(3.0, float(ocr_evidence_window_s)),
                )
            except Exception as exc:
                visual_trace[
                    "local_ocr_error"
                ] = (
                    f"{type(exc).__name__}: "
                    f"{exc}"
                )
                local_ocr_hits = []
                local_ocr_union_gids = []
                local_ocr_union_detail = []
                local_ocr_scores = {}
                local_ocr_evidence = {}

        visual_trace["local_ocr"] = {
            "terms": list(
                getattr(
                    spec,
                    "ocr_local_terms",
                    [],
                )
                or []
            ),
            "weight": float(
                local_ocr_weight
            ),
            "candidate_videos": [
                str(
                    row.get(
                        "video_id",
                        "",
                    )
                )
                for row
                in video_prior_rows
            ],
            "hits": int(
                len(local_ocr_hits)
            ),
            "union_count": int(
                len(
                    local_ocr_union_gids
                )
            ),
            "union": (
                local_ocr_union_detail[
                    :30
                ]
            ),
        }

        visual_order = list(visual.keys())
        gids = set(visual_order)

        if facet_weight is None:
            if str(spec.query_mode) == "structured_single" and facets:
                facet_weight = 0.085
            else:
                facet_weight = 0.045 if len(facets) >= 2 else (0.03 if facets else 0.0)
        facet_scores, facet_detail = self._facet_detail_scores(
            visual_order,
            facets,
            spec.visual_facet_weights,
            facet_qmat,
            facet_tops,
            temporal_video_mode=bool(spec.temporal or spec.query_mode == "temporal_multi"),
        ) if facets else ({}, {})
        if facets:
            visual_trace["facets"] = {
                "mode": "video" if (spec.temporal or spec.query_mode == "temporal_multi") else "frame",
                "weight": float(facet_weight),
                "facets": [
                    {"text": f, "weight": float(spec.visual_facet_weights.get(f, 1.0))}
                    for f in facets
                ],
                "union_count": int(len(facet_union_gids)),
                "union_enabled": bool(int(facet_union_k) > 0),
                "scoring_policy": (
                    "explicit_weight_legacy_strength"
                    if facet_weight_explicit
                    else "bounded_promotion_only"
                ),
                "union": facet_union_detail[:30],
            }

        # --- Conditional evidence scores --------------------------------------
        if float(ocr_weight) > 0.0 and self.ocr_search is not None and not ocr_error:
            try:
                ocr, ocr_evidence = self._ocr_scores_with_evidence(
                    ocr_term_hits,
                    gids,
                    window_s=ocr_evidence_window_s,
                )
            except Exception as exc:
                ocr_error = f"{type(exc).__name__}: {exc}"
                ocr = {}
                ocr_evidence = {}
        elif float(ocr_weight) > 0.0:
            ocr = self._legacy_ocr_scores(spec.ocr_terms, gids)
            ocr_evidence = {}
        else:
            ocr = {}
            ocr_evidence = {}

        if asr_weight:
            asr, asr_local_evidence = self._asr_scores_with_evidence(
                spec.asr_terms,
                gids,
                window_s=asr_window_s,
                accepted_hits=asr_term_hits,
            )
        else:
            asr = {}
            asr_local_evidence = {}

        if float(weak_asr_weight) > 0.0 and weak_asr_term_hits:
            weak_asr, weak_asr_local_evidence = self._asr_scores_with_evidence(
                getattr(spec, "asr_weak_terms", []),
                gids,
                window_s=asr_window_s,
                accepted_hits=weak_asr_term_hits,
            )
        else:
            weak_asr = {}
            weak_asr_local_evidence = {}

        asr_video_evidence = self._best_asr_video_evidence(
            asr_term_hits
        )

        # Keep the OCR trace compact but sufficient for benchmark/debugging.
        if self.ocr_search is not None and spec.ocr_terms:
            top_ocr = sorted(
                ocr_term_hits,
                key=lambda x: (float(x[1].search_score), float(x[1].best_rec_score)),
                reverse=True,
            )[:20]
            visual_trace["ocr"] = {
                "terms": list(spec.ocr_terms),
                "weight": float(ocr_weight),
                "candidate_hits": int(len(ocr_term_hits)),
                "union_count": int(len(ocr_union_gids)),
                "union": ocr_union_detail,
                "error": ocr_error,
                "top_hits": [
                    {
                        "term": term,
                        "gid": int(hit.best_gid),
                        "video_id": str(hit.video_id),
                        "scene_id": str(hit.scene_id_start),
                        "score": float(hit.search_score),
                        "kind": str(hit.match_kind),
                        "coverage": float(hit.token_coverage),
                        "fuzzy": float(hit.fuzzy_similarity),
                        "text": str(hit.text),
                        "accepted_for_scoring": bool(self._ocr_hit_strength(hit) != "reject"),
                        "strength": self._ocr_hit_strength(hit),
                        "standalone_rescue": bool(self._ocr_hit_strength(hit) == "strong"),
                    }
                    for term, hit in top_ocr
                ],
            }

        if spec.asr_terms:
            visual_trace["asr"] = {
                "terms": list(spec.asr_terms),
                "weight": float(asr_weight),
                "candidate_hits": int(len(asr_term_hits)),
                "union_count": int(len(asr_union_gids)),
                "union": asr_union_detail[:30],
                "video_best": list(asr_video_evidence.values())[:30],
                "evidence_policy": (
                    "BM25 is candidate generation only. Strong phrase/all-terms/strong-fuzzy/"
                    "adjacent-span hits may affect union + video prior. Weak partial hits receive a "
                    "small corroboration-only local score on candidates already kept by other evidence; "
                    "they never rescue a video alone. No candidate-set minmax."
                ),
            }

        if getattr(spec, "asr_weak_terms", []):
            visual_trace["asr_weak"] = {
                "terms": list(getattr(spec, "asr_weak_terms", [])),
                "weight": float(weak_asr_weight),
                "candidate_hits": int(len(weak_asr_term_hits)),
                "union_count": 0,
                "video_prior": False,
                "policy": "corroboration-only on already-kept candidates; never candidate union; never hierarchical video prior",
                "top_hits": weak_asr_term_hits[:20],
            }

        rows: List[Dict[str, Any]] = []
        ocr_union_set = set(ocr_union_gids)
        asr_union_set = set(asr_union_gids)
        video_rescan_set = set(video_rescan_gids)
        local_ocr_union_set = set(
            local_ocr_union_gids
        )
        for gid in visual_order:
            obj_score, hard_ok, obj_detail = self._object_constraint_score(gid, spec.object_constraints)
            if not hard_ok:
                continue
            detail_score = float(facet_scores.get(gid, 0.0))
            detail_bonus = (
                float(facet_weight) * detail_score
                if facet_weight_explicit
                else bounded_detail_promotion(
                    detail_score,
                    weight=float(facet_weight),
                )
            )
            video_prior_score = float(
                video_prior_by_video.get(str(self.frames[gid].video_id), 0.0)
            )
            local_rescan_score = 1.0 if gid in video_rescan_set else 0.0
            local_raw = float(video_rescan_scores.get(gid, 0.0))
            local_ocr_score = float(
                local_ocr_scores.get(
                    gid,
                    0.0,
                )
            )
            global_ocr_ev = dict(ocr_evidence.get(gid, {}))
            local_ocr_ev = dict(local_ocr_evidence.get(gid, {}))
            if local_ocr_ev and float(local_ocr_ev.get("score", 0.0)) > float(global_ocr_ev.get("score", 0.0)):
                row_ocr_evidence = {**local_ocr_ev, "scope": "local_video"}
            elif global_ocr_ev:
                row_ocr_evidence = {**global_ocr_ev, "scope": "global"}
            else:
                row_ocr_evidence = {}
            cycling_context_score = (
                self._cycling_context_score(
                    gid
                )
                if self._is_cycling_query(
                    spec.raw_text
                )
                else 0.0
            )
            final = (
                float(visual[gid])
                + float(detail_bonus)
                + float(ocr_weight)
                * float(
                    ocr.get(
                        gid,
                        0.0,
                    )
                )
                + float(asr_weight)
                * float(
                    asr.get(
                        gid,
                        0.0,
                    )
                )
                + float(weak_asr_weight)
                * float(
                    weak_asr.get(
                        gid,
                        0.0,
                    )
                )
                + float(object_weight)
                * float(
                    obj_score
                )
                + float(
                    video_prior_weight
                )
                * video_prior_score
                + float(
                    video_rescan_weight
                )
                * local_rescan_score
                + float(
                    local_ocr_weight
                )
                * local_ocr_score
                + float(
                    cycling_context_weight
                )
                * cycling_context_score
            )
            f = self.frames[gid]
            rows.append({
                "rank": 0,
                "global_frame_id": int(gid),
                "keyframe_id": f.keyframe_id,
                "video_id": f.video_id,
                "scene_id": f.scene_id,
                "raw_frame_idx": int(f.raw_frame_idx),
                "timestamp": float(f.timestamp),
                "frame_path": f.image_path,
                "score": float(final),
                "visual_score": float(visual[gid]),
                "ocr_score": float(ocr.get(gid, 0.0)),
                "ocr_evidence": row_ocr_evidence,
                "asr_score": float(asr.get(gid, 0.0)),
                "asr_local_evidence": dict(
                    asr_local_evidence.get(gid, {})
                ),
                "asr_weak_score": float(weak_asr.get(gid, 0.0)),
                "asr_weak_bonus": float(weak_asr_weight * float(weak_asr.get(gid, 0.0))),
                "asr_weak_evidence": dict(weak_asr_local_evidence.get(gid, {})),
                "asr_video_evidence": dict(
                    asr_video_evidence.get(str(f.video_id), {})
                ),
                "object_score": float(obj_score),
                "object_detail": obj_detail,
                "detail_score": float(detail_score),
                "detail_weight": float(facet_weight),
                "detail_bonus": float(detail_bonus),
                "detail_info": facet_detail.get(gid, {}),
                "video_prior_score": float(video_prior_score),
                "video_rescan_score": float(local_rescan_score),
                "video_rescan_raw_score": float(local_raw),
                "local_ocr_score": float(
                    local_ocr_score
                ),
                "cycling_context_score": float(
                    cycling_context_score
                ),
                "backbone_rank": int(backbone_rank.get(int(gid), 0) or 0),
                "recall_guard": False,
                "candidate_source": "+".join([
                    "visual",
                    *(["ocr_union"] if gid in ocr_union_set else []),
                    *(["asr_union"] if gid in asr_union_set else []),
                    *(["facet_union"] if gid in set(facet_union_gids) else []),
                    *(["video_rescan"] if gid in video_rescan_new_set else []),
                    *(["local_ocr"] if gid in local_ocr_union_set else []),
                ]),
            })
        # --- YOLOE open-vocabulary candidate-only verifier --------------------
        yoloe_terms = [
            str(x).strip()
            for x in getattr(
                spec,
                "open_vocab_objects",
                [],
            )
            if str(x).strip()
        ]
        if getattr(
            spec,
            "role_slots",
            None,
        ):
            yoloe_terms.append(
                "person"
            )
        if self._is_cycling_query(
            spec.raw_text
        ):
            yoloe_terms.extend(
                [
                    "person",
                    "bicycle",
                ]
            )
        yoloe_terms = list(
            dict.fromkeys(
                yoloe_terms
            )
        )[:8]
        yoloe_trace: Dict[str, Any] = {"enabled": False, "terms": yoloe_terms, "weight": float(yoloe_weight),
                                             "top_n": int(yoloe_top_n), "scored": 0}
        if yoloe_terms and float(yoloe_weight) > 0 and rows:
            try:
                from .yoloe_verifier import YOLOECandidateVerifier
                if YOLOECandidateVerifier.enabled():
                    if self._yoloe_verifier is None:
                        self._yoloe_verifier = YOLOECandidateVerifier()
                    prelim = sorted(rows, key=lambda row: (float(row["score"]), float(row["visual_score"])), reverse=True)
                    top_rows = prelim[:max(1, int(yoloe_top_n))]
                    verified = self._yoloe_verifier.score_paths([str(row["frame_path"]) for row in top_rows], yoloe_terms)
                    for row, vr in zip(
                        top_rows,
                        verified,
                    ):
                        bonus = (
                            float(
                                yoloe_weight
                            )
                            * float(
                                vr.score
                            )
                        )
                        row["score"] = (
                            float(
                                row["score"]
                            )
                            + bonus
                        )
                        row[
                            "yoloe_score"
                        ] = float(
                            vr.score
                        )
                        row[
                            "yoloe_bonus"
                        ] = float(
                            bonus
                        )
                        row[
                            "yoloe_detail"
                        ] = dict(
                            vr.detail
                        )

                        (
                            role_score,
                            role_detail,
                        ) = (
                            self._role_colour_score(
                                str(
                                    row[
                                        "frame_path"
                                    ]
                                ),
                                dict(
                                    vr.detail
                                ),
                                getattr(
                                    spec,
                                    "role_slots",
                                    [],
                                )
                                or [],
                            )
                        )
                        role_bonus = (
                            float(
                                role_colour_weight
                            )
                            * float(
                                role_score
                            )
                        )
                        row["score"] = (
                            float(
                                row["score"]
                            )
                            + role_bonus
                        )
                        row[
                            "role_colour_score"
                        ] = float(
                            role_score
                        )
                        row[
                            "role_colour_bonus"
                        ] = float(
                            role_bonus
                        )
                        row[
                            "role_colour_detail"
                        ] = role_detail
                    yoloe_trace.update({"enabled": True, "scored": int(len(verified)),
                                        "model": getattr(self._yoloe_verifier, "model_name", "")})
            except Exception as exc:
                yoloe_trace["error"] = f"{type(exc).__name__}: {exc}"
        for row in rows:
            row.setdefault(
                "yoloe_score",
                0.0,
            )
            row.setdefault(
                "yoloe_bonus",
                0.0,
            )
            row.setdefault(
                "yoloe_detail",
                {},
            )
            row.setdefault(
                "role_colour_score",
                0.0,
            )
            row.setdefault(
                "role_colour_bonus",
                0.0,
            )
            row.setdefault(
                "role_colour_detail",
                {},
            )
        yoloe_trace[
            "role_colour_weight"
        ] = float(
            role_colour_weight
        )
        yoloe_trace[
            "role_slots"
        ] = list(
            getattr(
                spec,
                "role_slots",
                [],
            )
            or []
        )
        visual_trace[
            "yoloe"
        ] = yoloe_trace
        visual_trace[
            "cycling_context"
        ] = {
            "enabled": bool(
                self._is_cycling_query(
                    spec.raw_text
                )
            ),
            "weight": float(
                cycling_context_weight
            ),
        }
        rows.sort(key=lambda row: (row["score"], row["visual_score"]), reverse=True)
        all_scored_rows = [dict(row) for row in rows]

        # Scoring/reranking can undo coarse candidate diversification.  The
        # official preliminary metric evaluates R@1/5/20/50/100, so production
        # UI search uses a checkpoint-aware submission portfolio instead of one
        # flat video cap.  The legacy flat helper remains available for tests and
        # controlled ablations.
        if submission_portfolio:
            rows, final_diversity = portfolio_diversify_ranked_rows(
                rows,
                top_k=int(output_k),
                max_per_scene=max_per_scene,
            )
        else:
            rows, final_diversity = diversify_ranked_rows(
                rows,
                top_k=int(output_k),
                max_per_scene=max_per_scene,
                max_per_video=max_per_video,
            )
        visual_trace["final_diversification"] = final_diversity

        rows, recall_guard_trace = preserve_backbone_recall(
            rows,
            all_scored_rows,
            backbone_rank,
            top_k=int(output_k),
        )
        visual_trace["backbone_recall_guard"] = recall_guard_trace

        for rank, row in enumerate(rows, start=1):
            row["rank"] = rank
            if rank == 1:
                row["trace"] = visual_trace
        return rows
    def search_event_aware(
        self,
        spec: QuerySpec,
        *,
        raw_pool_k: int = 1200,
        candidate_k: int = 400,
        output_k: int = 100,
        event_top_k: int = 5000,
        temporal_top_videos: int = 200,
        per_event_video_cap: int = 12,
        global_weight: float = 0.35,
        temporal_weight: float = 0.65,
        rrf_k: float = 60.0,
        gap_penalty: float = 0.01,
        min_coverage_ratio: float = 0.66,
        max_per_scene: int = 1,
        max_per_video: int = 8,
        object_weight: float | None = None,
    ) -> List[Dict[str, Any]]:
        """Event-aware KIS/QA retrieval: visual backbone + event-video temporal rerank.

        The result pool remains the only frame pool that can be submitted by
        this method. Temporal retrieval therefore changes *which existing candidates rise*, not the submitted frame identity itself. This is a
        deliberate recall guard: event search can rescue a correct video that is
        already in the broad pool without introducing a poorly localized
        event-only frame. Raw-frame refinement still happens afterwards.
        """
        pool_k = max(int(output_k) * 5, 100)
        base_rows = self.search(
            spec,
            raw_pool_k=max(int(raw_pool_k), int(candidate_k)),
            candidate_k=max(int(candidate_k), pool_k),
            output_k=pool_k,
            max_per_scene=max(1, int(max_per_scene)),
            max_per_video=max(4, int(max_per_video)),
            object_weight=object_weight,
            submission_portfolio=False,
        )
        event_specs = list(getattr(spec, "event_specs", []) or [])
        if len(event_specs) < 2 or not base_rows:
            rows, portfolio_trace = portfolio_diversify_ranked_rows(
                base_rows,
                top_k=max(1, int(output_k)),
                max_per_scene=max(1, int(max_per_scene)),
            )
            if rows:
                tr = dict(rows[0].get("trace", {}) or {})
                tr["event_aware"] = {
                    "enabled": False,
                    "reason": "fewer_than_two_events" if len(event_specs) < 2 else "no_base_rows",
                    "event_count": len(event_specs),
                    "portfolio": portfolio_trace,
                }
                rows[0]["trace"] = tr
            for rank, row in enumerate(rows, start=1):
                row["rank"] = rank
                row["global_rank_before_temporal"] = rank
                row["temporal_video_rank"] = None
                row["temporal_rrf_support"] = 0.0
                row["event_coverage_fraction"] = 0.0
                row["event_alignment_complete"] = False
            return rows

        from .temporal import align_event_specs

        temporal_rows, temporal_trace = align_event_specs(
            self,
            event_specs,
            event_top_k=max(200, int(event_top_k)),
            top_videos=max(10, int(temporal_top_videos)),
            per_video_cap=max(2, int(per_event_video_cap)),
            gap_penalty=float(gap_penalty),
            min_coverage_ratio=float(min_coverage_ratio),
            include_partial=True,
            paths_per_video=1,
            return_trace=True,
        )

        # Best temporal hypothesis per video. Ranking, rather than raw temporal
        # score, is fused with the global rank because the two score families are
        # not calibrated to each other.
        best_by_video: Dict[str, Dict[str, Any]] = {}
        for row in temporal_rows:
            vid = str(row.get("video_id", ""))
            if not vid or vid in best_by_video:
                continue
            best_by_video[vid] = row
        temporal_video_rank = {
            vid: rank for rank, vid in enumerate(best_by_video.keys(), start=1)
        }

        g_weight = max(0.0, float(global_weight))
        t_weight = max(0.0, float(temporal_weight))
        denom = max(g_weight + t_weight, 1e-9)
        backbone_rank: Dict[int, int] = {}
        fused_rows: List[Dict[str, Any]] = []
        for base_rank, row in enumerate(base_rows, start=1):
            copied = dict(row)
            gid = int(copied["global_frame_id"])
            vid = str(copied["video_id"])
            backbone_rank[gid] = int(base_rank)
            global_support = self._language_rank_support(base_rank, rrf_k=float(rrf_k))
            trank = temporal_video_rank.get(vid)
            temporal_support = self._language_rank_support(trank, rrf_k=float(rrf_k))
            fused_support = (g_weight * global_support + t_weight * temporal_support) / denom
            trow = best_by_video.get(vid, {})
            copied["global_rank_before_temporal"] = int(base_rank)
            copied["temporal_video_rank"] = int(trank) if trank is not None else None
            copied["global_rrf_support"] = float(global_support)
            copied["temporal_rrf_support"] = float(temporal_support)
            copied["event_fusion_support"] = float(fused_support)
            copied["event_coverage_count"] = int(trow.get("event_coverage_count", 0) or 0)
            copied["event_coverage_fraction"] = float(trow.get("event_coverage_fraction", 0.0) or 0.0)
            copied["event_alignment_complete"] = bool(trow.get("complete", False))
            copied["event_alignment_score"] = trow.get("alignment_score")
            copied["event_temporal_score"] = float(trow.get("temporal_score", 0.0) or 0.0)

            # metadata-only export. KIS ranking is unchanged.
            # QA can reuse the temporal path that KIS already computed instead
            # of running a second per-event visual search for every candidate.
            copied["event_global_frame_ids"] = [
                int(x) for x in list(trow.get("global_frame_ids", []) or [])
            ]
            copied["event_raw_frame_ids"] = [
                int(x) for x in list(trow.get("raw_frame_ids", []) or [])
            ]
            copied["event_timestamps"] = [
                float(x) for x in list(trow.get("timestamps", []) or [])
            ]
            copied["event_frame_paths"] = [
                str(x) for x in list(trow.get("frame_paths", []) or [])
            ]
            copied["event_supports"] = [
                float(x) for x in list(trow.get("event_supports", []) or [])
            ]
            copied["candidate_source"] = (
                str(copied.get("candidate_source", "visual")) + "+temporal_video"
                if trank is not None else str(copied.get("candidate_source", "visual"))
            )
            fused_rows.append(copied)

        fused_rows.sort(
            key=lambda r: (
                float(r.get("event_fusion_support", 0.0)),
                float(r.get("score", 0.0)),
                -int(r.get("global_rank_before_temporal", 10**9)),
            ),
            reverse=True,
        )
        all_fused_rows = [dict(r) for r in fused_rows]
        rows, portfolio_trace = portfolio_diversify_ranked_rows(
            fused_rows,
            top_k=max(1, int(output_k)),
            max_per_scene=max(1, int(max_per_scene)),
        )
        rows, guard_trace = preserve_backbone_recall(
            rows,
            all_fused_rows,
            backbone_rank,
            top_k=max(1, int(output_k)),
        )

        trace = dict(base_rows[0].get("trace", {}) or {}) if base_rows else {}
        trace["event_aware"] = {
            "enabled": True,
            "event_count": len(event_specs),
            "events": [e.to_dict() for e in event_specs],
            "global_weight": float(g_weight),
            "temporal_weight": float(t_weight),
            "rrf_k": float(rrf_k),
            "base_pool": int(len(base_rows)),
            "temporal_video_count": int(len(best_by_video)),
            "temporal": temporal_trace,
            "portfolio": portfolio_trace,
            "backbone_recall_guard": guard_trace,
        }
        for rank, row in enumerate(rows, start=1):
            row["rank"] = rank
            if rank == 1:
                row["trace"] = trace
        return rows

