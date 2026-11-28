from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from source.pipeline import pipeline_env
from data_processing.video.frames import CatalogVideo, load_video_catalog
from source.pipeline.paths import PipelinePaths
from .query import QuerySpec
from .index import RetrievalIndex

logger = logging.getLogger("aic_kis_refine")


@dataclass(frozen=True)
class RefineHypothesis:
    raw_frame_idx: int
    timestamp: float
    local_score: float


@dataclass(frozen=True)
class RefineResult:
    global_frame_id: int
    video_id: str
    scene_id: str
    anchor_frame_idx: int
    anchor_timestamp: float
    refined_frame_idx: int
    refined_timestamp: float
    refined_frame_path: str
    local_score: float
    anchor_local_score: float
    coarse_peak_frame: int
    window_start_frame: int
    window_end_frame: int
    plateau_start_frame: int
    plateau_end_frame: int
    hypotheses: Tuple[RefineHypothesis, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "global_frame_id": int(self.global_frame_id),
            "video_id": str(self.video_id),
            "scene_id": str(self.scene_id),
            "anchor_frame_idx": int(self.anchor_frame_idx),
            "anchor_timestamp": float(self.anchor_timestamp),
            "refined_frame_idx": int(self.refined_frame_idx),
            "refined_timestamp": float(self.refined_timestamp),
            "refined_frame_path": str(self.refined_frame_path),
            "local_score": float(self.local_score),
            "anchor_local_score": float(self.anchor_local_score),
            "score_gain": float(self.local_score - self.anchor_local_score),
            "coarse_peak_frame": int(self.coarse_peak_frame),
            "window_start_frame": int(self.window_start_frame),
            "window_end_frame": int(self.window_end_frame),
            "plateau_start_frame": int(self.plateau_start_frame),
            "plateau_end_frame": int(self.plateau_end_frame),
            "hypotheses": [
                {
                    "raw_frame_idx": int(h.raw_frame_idx),
                    "timestamp": float(h.timestamp),
                    "local_score": float(h.local_score),
                }
                for h in self.hypotheses
            ],
        }


def plateau_center(
    frame_ids: Sequence[int],
    scores: Sequence[float],
    *,
    tolerance: float = 0.015,
) -> Tuple[int, int, int]:
    """Return (chosen_frame, plateau_start, plateau_end).

    Ported from the useful legacy VideoRefiner idea: avoid submitting a noisy
    one-frame similarity spike. Around the best local score, choose the middle of
    the contiguous near-maximum plateau.
    """
    if len(frame_ids) != len(scores) or not frame_ids:
        raise ValueError("frame_ids/scores must be non-empty and aligned")

    ids = [int(x) for x in frame_ids]
    vals = [float(x) for x in scores]
    best_i = int(np.argmax(np.asarray(vals, dtype=np.float32)))
    threshold = vals[best_i] - max(0.0, float(tolerance))

    lo = best_i
    while lo > 0 and vals[lo - 1] >= threshold and ids[lo] - ids[lo - 1] == 1:
        lo -= 1

    hi = best_i
    while hi + 1 < len(ids) and vals[hi + 1] >= threshold and ids[hi + 1] - ids[hi] == 1:
        hi += 1

    chosen = ids[(lo + hi) // 2]
    return int(chosen), int(ids[lo]), int(ids[hi])


def separated_hypotheses(
    frame_ids: Sequence[int],
    scores: Sequence[float],
    *,
    fps: float,
    max_hypotheses: int = 3,
    min_separation_frames: int = 8,
) -> Tuple[RefineHypothesis, ...]:
    """Keep a few distinct local frame hypotheses for later metric-aware packing."""
    pairs = sorted(
        [(int(fid), float(score)) for fid, score in zip(frame_ids, scores)],
        key=lambda x: (-x[1], x[0]),
    )
    chosen: List[RefineHypothesis] = []
    gap = max(1, int(min_separation_frames))
    fps = max(float(fps), 1e-6)
    for fid, score in pairs:
        if any(abs(fid - h.raw_frame_idx) < gap for h in chosen):
            continue
        chosen.append(
            RefineHypothesis(
                raw_frame_idx=fid,
                timestamp=float(fid) / fps,
                local_score=score,
            )
        )
        if len(chosen) >= max(1, int(max_hypotheses)):
            break
    return tuple(chosen)


class KISRawFrameRefiner:
    """Coarse-to-fine raw-MP4 localization for KIS.

    Sparse canonical keyframes remain the retrieval authority. This class never
    changes the candidate video/scene ranking; it only replaces the submitted
    frame inside the strongest candidate scenes.

    Design:
      canonical anchor
        -> bounded local raw-video window
        -> coarse scan every N frames
        -> fine every-frame scan around best coarse peak
        -> near-max plateau center
        -> persist chosen JPEG for the existing UI

    Raw decoding uses ONE OpenCV seek to the beginning of each local pass and
    then sequential grab/retrieve. It does not repeatedly seek for every frame.
    """

    def __init__(
        self,
        root: Path,
        index: RetrievalIndex,
        *,
        video_catalog_path: Path | None = None,
        output_dir: Path | None = None,
        radius_s: float = 2.5,
        coarse_step: int = 10,
        fine_radius: int = 10,
        batch_size: int = 4,
        plateau_tolerance: float = 0.015,
        max_hypotheses: int = 3,
        encoder_device: str | None = None,
    ):
        self.root = Path(root)
        self.index = index
        catalog_path = (
            Path(video_catalog_path)
            if video_catalog_path
            else PipelinePaths(self.root).processed / "videos.jsonl"
        )
        self.video_catalog = load_video_catalog(catalog_path) if catalog_path.exists() else {}
        self.output_dir = Path(
            output_dir
            or PipelinePaths(self.root).processed / "kis_refined"
        )

        self.radius_s = max(0.5, float(radius_s))
        self.coarse_step = max(2, int(coarse_step))
        self.fine_radius = max(4, int(fine_radius))
        self.batch_size = max(1, int(batch_size))
        self.plateau_tolerance = max(0.0, float(plateau_tolerance))
        self.max_hypotheses = max(1, int(max_hypotheses))

        requested = str(
            encoder_device
            or pipeline_env("REFINE_DEVICE", "auto")
        ).strip().lower()

        if requested in {"", "auto"}:
            try:
                import torch
                requested = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                requested = "cpu"

        allow_cpu = str(
            pipeline_env("REFINE_ALLOW_CPU", "0")
        ).strip().lower() in {"1", "true", "yes", "on"}

        if requested == "cpu" and not allow_cpu:
            self.encoder = None
            self.encoder_mode = "disabled:no_cuda"
            self.disabled_reason = (
                "CUDA unavailable; CPU SO400M refinement is disabled by default "
                "because it can take many minutes. Set AIC_REFINE_ALLOW_CPU=1 "
                "only for deliberate offline use."
            )
        elif requested in {"reuse", "same"}:
            self.encoder = self.index.encoder
            self.encoder_mode = f"reuse:{getattr(self.index.encoder, 'device_name', 'unknown')}"
            self.disabled_reason = ""
        else:
            from data_processing.visual.embeddings import SigLIP2Encoder
            self.encoder = SigLIP2Encoder(
                model_name=self.index.encoder.model_name,
                device=requested,
                dtype="fp16" if requested.startswith("cuda") else "fp32",
            )
            self.encoder_mode = (
                f"separate:{requested}:fp16"
                if requested.startswith("cuda")
                else f"separate:{requested}"
            )
            self.disabled_reason = ""

    @staticmethod
    def _scene_frame_window(
        video: CatalogVideo,
        *,
        anchor_frame: int,
        anchor_timestamp: float,
        scene_start_time: float,
        scene_end_time: float,
        radius_s: float,
    ) -> Tuple[int, int]:
        fps = max(float(video.fps), 1e-6)
        radius_frames = max(1, int(round(float(radius_s) * fps)))

        lo = max(0, int(anchor_frame) - radius_frames)
        hi = int(anchor_frame) + radius_frames

        # Respect scene boundaries when they are meaningful, but do not rely on
        # very long scenes as the localization window.
        if math.isfinite(scene_start_time):
            lo = max(lo, int(math.floor(max(0.0, float(scene_start_time)) * fps)))
        if math.isfinite(scene_end_time) and scene_end_time >= scene_start_time:
            hi = min(hi, int(math.ceil(float(scene_end_time) * fps)))

        if int(video.frame_count) > 0:
            hi = min(hi, int(video.frame_count) - 1)
        lo = min(lo, hi)
        return int(lo), int(hi)

    @staticmethod
    def _decode_selected_local(
        video_path: Path | str,
        frame_ids: Sequence[int],
    ) -> List[Tuple[int, Any]]:
        """One seek to local start, then forward-only decode for selected IDs."""
        import cv2

        wanted = sorted({int(x) for x in frame_ids if int(x) >= 0})
        if not wanted:
            return []

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        start = wanted[0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        current = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
        # Some codecs seek to a nearby keyframe. Trust the decoder's reported
        # position and move forward sequentially.
        current = max(0, current)

        out: List[Tuple[int, Any]] = []
        try:
            for target in wanted:
                while current < target:
                    if not cap.grab():
                        raise RuntimeError(
                            f"Video ended before frame {target}: {video_path}"
                        )
                    current += 1

                if current > target:
                    # Rare imprecise seek overshoot. One corrective seek per pass
                    # is acceptable; never seek once per requested frame.
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(target))
                    current = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))

                if not cap.grab():
                    raise RuntimeError(
                        f"Video ended before frame {target}: {video_path}"
                    )
                ok, frame = cap.retrieve()
                current += 1
                if not ok or frame is None:
                    raise RuntimeError(
                        f"Could not retrieve frame {target}: {video_path}"
                    )
                out.append((target, frame))
        finally:
            cap.release()

        return out

    @staticmethod
    def _to_pil(frames: Sequence[Any]) -> List[Any]:
        from PIL import Image
        import cv2

        return [
            Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            for frame in frames
        ]

    def _encode_image_batch_safe(self, pil_images: Sequence[Any]) -> np.ndarray:
        if self.encoder is None:
            raise RuntimeError(getattr(self, "disabled_reason", "raw refiner disabled"))
        try:
            return np.asarray(
                self.encoder.encode_images(list(pil_images)),
                dtype=np.float32,
            )
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or len(pil_images) <= 1:
                raise
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            mid = max(1, len(pil_images) // 2)
            return np.concatenate(
                [
                    self._encode_image_batch_safe(pil_images[:mid]),
                    self._encode_image_batch_safe(pil_images[mid:]),
                ],
                axis=0,
            )

    def _encode_frames(
        self,
        decoded: Sequence[Tuple[int, Any]],
    ) -> Tuple[List[int], np.ndarray]:
        if not decoded:
            return [], np.empty((0, self.index.emb.shape[1]), dtype=np.float32)

        ids: List[int] = []
        chunks: List[np.ndarray] = []
        for start in range(0, len(decoded), self.batch_size):
            batch = decoded[start : start + self.batch_size]
            ids.extend(int(x[0]) for x in batch)
            pil = self._to_pil([x[1] for x in batch])
            chunks.append(self._encode_image_batch_safe(pil))
        return ids, np.concatenate(chunks, axis=0)

    @staticmethod
    def _prompt_weights(
        prompts: Sequence[str],
        weights: Mapping[str, float] | None,
    ) -> np.ndarray:
        vals = [
            max(0.05, float((weights or {}).get(str(p), 1.0)))
            for p in prompts
        ]
        return np.asarray(vals, dtype=np.float32)

    @staticmethod
    def _score_images(
        image_emb: np.ndarray,
        q_vi: np.ndarray,
        q_en: np.ndarray,
        w_vi: np.ndarray,
        w_en: np.ndarray,
    ) -> np.ndarray:
        """Local frame score; VI/EN can independently rescue the exact frame."""
        if image_emb.size == 0:
            return np.empty((0,), dtype=np.float32)

        vi = None
        en = None
        if q_vi.size:
            sim = image_emb @ q_vi.T
            sim = sim * w_vi.reshape(1, -1)
            vi = np.max(sim, axis=1)
        if q_en.size:
            sim = image_emb @ q_en.T
            sim = sim * w_en.reshape(1, -1)
            en = np.max(sim, axis=1)

        if vi is None:
            return np.asarray(en, dtype=np.float32)
        if en is None:
            return np.asarray(vi, dtype=np.float32)

        hi = np.maximum(vi, en)
        lo = np.minimum(vi, en)
        return np.asarray(hi + 0.08 * lo, dtype=np.float32)

    def _query_bundle(
        self,
        spec: QuerySpec,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        prompts_vi = [
            str(x).strip()
            for x in (spec.visual_prompts or [spec.raw_text])
            if str(x).strip()
        ][:8]
        prompts_en = [
            str(x).strip()
            for x in getattr(spec, "visual_prompts_en", [])
            if str(x).strip()
        ][:8]

        q_vi = (
            np.asarray(self.index.encode_texts(prompts_vi), dtype=np.float32)
            if prompts_vi
            else np.empty((0, self.index.emb.shape[1]), dtype=np.float32)
        )
        q_en = (
            np.asarray(self.index.encode_texts(prompts_en), dtype=np.float32)
            if prompts_en
            else np.empty((0, self.index.emb.shape[1]), dtype=np.float32)
        )
        w_vi = self._prompt_weights(prompts_vi, spec.visual_prompt_weights)
        w_en = self._prompt_weights(
            prompts_en,
            getattr(spec, "visual_prompt_weights_en", {}),
        )
        return q_vi, q_en, w_vi, w_en

    def _persist_frame(
        self,
        video_id: str,
        raw_frame_idx: int,
        frame: Any,
    ) -> Path:
        import cv2

        out_dir = self.output_dir / str(video_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{video_id}_{int(raw_frame_idx):09d}.jpg"
        if not path.exists():
            ok = cv2.imwrite(
                str(path),
                frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), 94],
            )
            if not ok:
                raise RuntimeError(f"Could not write refined KIS frame: {path}")
        return path

    def _refine_one(
        self,
        row: Mapping[str, Any],
        *,
        scene_start: float,
        scene_end: float,
        q_vi: np.ndarray,
        q_en: np.ndarray,
        w_vi: np.ndarray,
        w_en: np.ndarray,
    ) -> RefineResult | None:
        gid = int(row["global_frame_id"])
        anchor = self.index.frames[gid]
        video = self.video_catalog.get(str(anchor.video_id))
        if video is None or not Path(video.video_path).exists():
            return None

        fps = max(float(video.fps), 1e-6)
        lo, hi = self._scene_frame_window(
            video,
            anchor_frame=int(anchor.raw_frame_idx),
            anchor_timestamp=float(anchor.timestamp),
            scene_start_time=float(scene_start),
            scene_end_time=float(scene_end),
            radius_s=self.radius_s,
        )

        coarse_ids = list(range(lo, hi + 1, self.coarse_step))
        coarse_ids.extend([int(anchor.raw_frame_idx), hi])
        coarse_ids = sorted(set(x for x in coarse_ids if lo <= x <= hi))

        coarse_decoded = self._decode_selected_local(video.video_path, coarse_ids)
        c_ids, c_emb = self._encode_frames(coarse_decoded)
        if not c_ids:
            return None
        c_scores = self._score_images(c_emb, q_vi, q_en, w_vi, w_en)

        coarse_peak = int(c_ids[int(np.argmax(c_scores))])
        fine_lo = max(lo, coarse_peak - self.fine_radius)
        fine_hi = min(hi, coarse_peak + self.fine_radius)
        fine_ids = list(range(fine_lo, fine_hi + 1))
        if int(anchor.raw_frame_idx) not in fine_ids:
            fine_ids.append(int(anchor.raw_frame_idx))
        fine_ids = sorted(set(fine_ids))

        fine_decoded = self._decode_selected_local(video.video_path, fine_ids)
        f_ids, f_emb = self._encode_frames(fine_decoded)
        if not f_ids:
            return None
        f_scores = self._score_images(f_emb, q_vi, q_en, w_vi, w_en)

        score_by_id = {
            int(fid): float(score)
            for fid, score in zip(f_ids, f_scores)
        }
        chosen, plateau_lo, plateau_hi = plateau_center(
            f_ids,
            f_scores,
            tolerance=self.plateau_tolerance,
        )

        # plateau_center returns a raw frame that is present in this every-frame
        # fine scan, so we already decoded it.
        frame_by_id = {
            int(fid): frame
            for fid, frame in fine_decoded
        }
        chosen_frame = frame_by_id[int(chosen)]
        path = self._persist_frame(
            str(anchor.video_id),
            int(chosen),
            chosen_frame,
        )

        anchor_score = score_by_id.get(int(anchor.raw_frame_idx))
        if anchor_score is None:
            # Anchor could lie outside the fine peak; score it cheaply using its
            # existing canonical image embedding instead of another raw decode.
            canonical_emb = np.asarray(
                self.index.emb[int(gid)],
                dtype=np.float32,
            ).reshape(1, -1)
            anchor_score = float(
                self._score_images(
                    canonical_emb,
                    q_vi,
                    q_en,
                    w_vi,
                    w_en,
                )[0]
            )

        hypotheses = separated_hypotheses(
            f_ids,
            f_scores,
            fps=fps,
            max_hypotheses=self.max_hypotheses,
            min_separation_frames=max(6, self.fine_radius // 2),
        )

        return RefineResult(
            global_frame_id=gid,
            video_id=str(anchor.video_id),
            scene_id=str(anchor.scene_id),
            anchor_frame_idx=int(anchor.raw_frame_idx),
            anchor_timestamp=float(anchor.timestamp),
            refined_frame_idx=int(chosen),
            refined_timestamp=float(chosen) / fps,
            refined_frame_path=str(path),
            local_score=float(score_by_id[int(chosen)]),
            anchor_local_score=float(anchor_score),
            coarse_peak_frame=int(coarse_peak),
            window_start_frame=int(lo),
            window_end_frame=int(hi),
            plateau_start_frame=int(plateau_lo),
            plateau_end_frame=int(plateau_hi),
            hypotheses=hypotheses,
        )

    def refine_rows(
        self,
        spec: QuerySpec,
        rows: Sequence[Mapping[str, Any]],
        *,
        top_n: int = 5,
        scene_lookup=None,
    ) -> Tuple[Dict[int, RefineResult], Dict[str, Any]]:
        """Refine top sparse rows without changing their retrieval order."""
        n = min(max(0, int(top_n)), len(rows))
        if n <= 0:
            return {}, {
                "enabled": True,
                "requested": int(top_n),
                "refined": 0,
                "encoder_mode": self.encoder_mode,
            }

        if self.encoder is None:
            return {}, {
                "enabled": False,
                "requested": int(top_n),
                "refined": 0,
                "failed": 0,
                "encoder_mode": self.encoder_mode,
                "error": self.disabled_reason,
            }

        q_vi, q_en, w_vi, w_en = self._query_bundle(spec)
        results: Dict[int, RefineResult] = {}
        failures: List[Dict[str, Any]] = []

        for rank, row in enumerate(rows[:n], start=1):
            gid = int(row["global_frame_id"])
            anchor = self.index.frames[gid]
            scene_start = float(anchor.timestamp)
            scene_end = float(anchor.timestamp)
            if scene_lookup is not None:
                try:
                    scene_start, scene_end = scene_lookup(
                        str(anchor.video_id),
                        str(anchor.scene_id),
                        float(anchor.timestamp),
                    )
                except Exception:
                    pass

            try:
                refined = self._refine_one(
                    row,
                    scene_start=scene_start,
                    scene_end=scene_end,
                    q_vi=q_vi,
                    q_en=q_en,
                    w_vi=w_vi,
                    w_en=w_en,
                )
                if refined is not None:
                    results[gid] = refined
                else:
                    failures.append({
                        "rank": rank,
                        "gid": gid,
                        "reason": "missing raw video/catalog entry",
                    })
            except Exception as exc:
                logger.exception("KIS raw refine failed for gid=%s", gid)
                failures.append({
                    "rank": rank,
                    "gid": gid,
                    "reason": f"{type(exc).__name__}: {exc}",
                })

        return results, {
            "enabled": True,
            "requested": int(top_n),
            "refined": int(len(results)),
            "failed": int(len(failures)),
            "failures": failures,
            "encoder_mode": self.encoder_mode,
            "radius_s": float(self.radius_s),
            "coarse_step": int(self.coarse_step),
            "fine_radius": int(self.fine_radius),
            "batch_size": int(self.batch_size),
            "plateau_tolerance": float(self.plateau_tolerance),
            "max_hypotheses": int(self.max_hypotheses),
        }
