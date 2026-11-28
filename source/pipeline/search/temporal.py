from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple, TYPE_CHECKING

import numpy as np

from .query import EventSpec, ObjectConstraint, _YOLO_ALIASES, _YOLO_CANONICAL

if TYPE_CHECKING:
    from .index import RetrievalIndex


Candidate = Tuple[int, float, float]  # gid, combined support, cosine


_EVENT_PREFIX = re.compile(
    r"^\s*(?:"
    r"E\s*\d+|Event\s*\d+|Scene\s*\d+|Cảnh\s*\d+|Canh\s*\d+|"
    r"Khoảnh\s*khắc\s*\d+|Khoanh\s*khac\s*\d+|"
    r"\d+\s*[.)]"
    r")\s*[:.\-)–—]?\s*",
    flags=re.IGNORECASE,
)


_BULLET_PREFIX = re.compile(r"^\s*[-*•]\s*")


def _clean_event(line: str) -> str:
    text = _EVENT_PREFIX.sub("", str(line).strip())
    text = _BULLET_PREFIX.sub("", text).strip()
    return text


def _looks_explicit_event(line: str) -> bool:
    raw = str(line).strip()
    return bool(_EVENT_PREFIX.match(raw) or _BULLET_PREFIX.match(raw))


def parse_trake_query(query_text: str) -> Dict[str, Any]:
    """Parse a TRAKE query into video description + ordered events.

    Contract used for AIC 2026:
    - leading unlabelled line(s) before the first explicit E1/Cảnh 1/1. line
      form the video-level description;
    - explicit labelled lines are the alignment events;
    - when labels are absent, the first non-empty line is the video
      description and every following line is an event.

    This deliberately prevents introductory text such as "Đây là chuỗi ..."
    from becoming an extra submitted event whenever explicit event labels are
    present later in the query.
    """
    text = str(query_text or "").strip()
    if not text:
        return {"video_description": "", "events": [], "raw_lines": []}

    raw_lines = [x.strip() for x in text.splitlines() if x.strip()]

    # Compact semicolon input fallback.  The first segment is still the video
    # description because that is the official query structure we target.
    if len(raw_lines) <= 1:
        semis = [x.strip() for x in re.split(r"\s*;\s*", text) if x.strip()]
        if len(semis) >= 2:
            raw_lines = semis

    explicit_positions = [i for i, line in enumerate(raw_lines) if _looks_explicit_event(line)]
    if len(explicit_positions) >= 2:
        first_event = explicit_positions[0]
        description_lines = raw_lines[:first_event]
        event_lines = [raw_lines[i] for i in explicit_positions]
    else:
        description_lines = raw_lines[:1]
        event_lines = raw_lines[1:]

    video_description = " ".join(description_lines).strip()
    events = [_clean_event(x) for x in event_lines]
    events = [x for x in events if x]

    return {
        "video_description": video_description,
        "events": events,
        "raw_lines": raw_lines,
    }


def _rrf_support(rank: int, k: float = 60.0) -> float:
    rank = max(1, int(rank))
    return (float(k) + 1.0) / (float(k) + float(rank))


def _event_candidates_bilingual(
    index: "RetrievalIndex",
    event: EventSpec,
    top_k: int,
    context_weight: float,
    *,
    per_video_cap: int = 12,
    rrf_k: float = 60.0,
) -> tuple[Dict[str, List[Candidate]], Dict[str, Any]]:
    """Retrieve one event with VI/EN rank fusion and keep within-video moments."""
    vi = [str(event.text_vi).strip()] if str(event.text_vi).strip() else []
    en = [str(event.text_en).strip()] if str(event.text_en).strip() else []
    if not vi and not en:
        return {}, {"event": event.to_dict(), "candidate_count": 0}

    candidates, trace = index.bilingual_visual_candidates(
        vi,
        en,
        raw_pool_k=max(200, int(top_k)),
        candidate_k=max(100, int(top_k)),
        context_weight=float(context_weight),
        max_per_scene=1,
        max_per_video=max(1, int(per_video_cap)),
        rrf_k=float(rrf_k),
    )

    candidate_gids = set(int(gid) for gid in candidates)
    ocr_scores: Dict[int, float] = {}
    asr_scores: Dict[int, float] = {}
    object_scores: Dict[int, float] = {}
    if getattr(event, "ocr_terms", None):
        try:
            hits = index._ocr_search_hits(list(event.ocr_terms), per_term_k=80)
            ocr_scores = index._ocr_scores_from_hits(hits, candidate_gids, window_s=5.0)
        except Exception:
            ocr_scores = {}
    if getattr(event, "asr_terms", None):
        try:
            asr_scores = index._asr_scores(list(event.asr_terms), candidate_gids, window_s=14.0)
        except Exception:
            asr_scores = {}
    event_constraints: List[ObjectConstraint] = []
    for raw in getattr(event, "object_terms", []) or []:
        canonical = _YOLO_ALIASES.get(str(raw).casefold(), str(raw).casefold())
        if canonical in _YOLO_CANONICAL:
            event_constraints.append(ObjectConstraint(name=canonical))
    if event_constraints:
        for gid in candidate_gids:
            score, _hard_ok, _detail = index._object_constraint_score(int(gid), event_constraints)
            object_scores[int(gid)] = float(score)

    by_video: Dict[str, List[Candidate]] = defaultdict(list)
    for rank, (gid, cosine) in enumerate(candidates.items(), start=1):
        gid = int(gid)
        f = index.frames[gid]
        visual_support = float(_rrf_support(rank, rrf_k))
        combined = 0.82 * visual_support + 0.08 * float(ocr_scores.get(gid, 0.0)) + 0.06 * float(asr_scores.get(gid, 0.0)) + 0.04 * float(object_scores.get(gid, 0.0))
        by_video[str(f.video_id)].append((gid, float(combined), float(cosine)))
    for vid in by_video:
        by_video[vid].sort(key=lambda x: float(index.frames[x[0]].timestamp))

    return by_video, {
        "event": event.to_dict(),
        "candidate_count": int(len(candidates)),
        "video_count": int(len(by_video)),
        "visual_trace": trace,
        "aux_support": {
            "ocr_nonzero": int(sum(v > 0 for v in ocr_scores.values())),
            "asr_nonzero": int(sum(v > 0 for v in asr_scores.values())),
            "object_nonzero": int(sum(v > 0 for v in object_scores.values())),
        },
    }


def _coverage_shortlist(
    event_maps: Sequence[Dict[str, List[Candidate]]],
    *,
    top_videos: int,
    min_coverage_ratio: float = 0.66,
) -> tuple[List[str], Dict[str, Dict[str, Any]]]:
    n = len(event_maps)
    stats: Dict[str, Dict[str, Any]] = {}
    all_videos = set()
    for m in event_maps:
        all_videos.update(m.keys())

    min_hits = max(1, min(n, int(math.ceil(float(min_coverage_ratio) * n))))
    for vid in all_videos:
        supports: List[float] = []
        hit_events: List[int] = []
        for i, m in enumerate(event_maps):
            rows = m.get(vid) or []
            if not rows:
                continue
            hit_events.append(i)
            supports.append(max(float(x[1]) for x in rows))
        coverage_count = len(hit_events)
        coverage_fraction = coverage_count / max(n, 1)
        mean_support = float(sum(supports) / max(len(supports), 1)) if supports else 0.0
        coverage_score = float(coverage_fraction * mean_support)
        stats[vid] = {
            "coverage_count": int(coverage_count),
            "coverage_fraction": float(coverage_fraction),
            "hit_events": hit_events,
            "coverage_score": coverage_score,
            "mean_event_support": mean_support,
            "eligible": bool(coverage_count >= min_hits),
        }

    ranked = sorted(
        [vid for vid, st in stats.items() if st["eligible"]],
        key=lambda vid: (
            int(stats[vid]["coverage_count"]),
            float(stats[vid]["coverage_score"]),
        ),
        reverse=True,
    )
    return ranked[: max(1, int(top_videos))], stats


def _dp_chain(
    index: "RetrievalIndex",
    per_event: Sequence[List[Candidate]],
    *,
    gap_penalty: float = 0.01,
    penalty_mode: str = "log",
    min_gap_s: float = 0.0,
    max_gap_s: float | None = None,
    banned: Sequence[set[int]] | None = None,
) -> tuple[float, List[int], List[float]] | None:
    """Strict monotone DP using event rank-support, with time-based gap cost."""
    n = len(per_event)
    if n == 0 or any(not rows for rows in per_event):
        return None

    filtered: List[List[Candidate]] = []
    for i, rows in enumerate(per_event):
        deny = banned[i] if banned is not None and i < len(banned) else set()
        clean = [x for x in rows if int(x[0]) not in deny]
        if not clean:
            return None
        filtered.append(clean)

    dp = [np.full(len(rows), -np.inf, dtype=np.float64) for rows in filtered]
    prev = [np.full(len(rows), -1, dtype=np.int32) for rows in filtered]
    for j, (_gid, support, _cos) in enumerate(filtered[0]):
        dp[0][j] = float(support)

    for i in range(1, n):
        for j, (gid, support, _cos) in enumerate(filtered[i]):
            t = float(index.frames[int(gid)].timestamp)
            best = -np.inf
            best_j = -1
            for k, (pgid, _ps, _pc) in enumerate(filtered[i - 1]):
                pt = float(index.frames[int(pgid)].timestamp)
                gap = t - pt
                if gap <= float(min_gap_s):
                    continue
                if max_gap_s is not None and gap > float(max_gap_s):
                    continue
                if penalty_mode == "linear":
                    pen = float(gap_penalty) * float(gap)
                else:
                    pen = float(gap_penalty) * math.log1p(max(0.0, float(gap)))
                val = float(dp[i - 1][k]) - pen
                if val > best:
                    best, best_j = val, k
            if best_j >= 0:
                dp[i][j] = float(support) + best
                prev[i][j] = best_j

    j = int(np.argmax(dp[-1]))
    total = float(dp[-1][j])
    if not np.isfinite(total):
        return None

    chain = [0] * n
    supports = [0.0] * n
    for i in range(n - 1, -1, -1):
        gid, support, _cos = filtered[i][j]
        chain[i] = int(gid)
        supports[i] = float(support)
        j = int(prev[i][j]) if i > 0 else -1
    return total, chain, supports


def align_event_specs(
    index: "RetrievalIndex",
    events: Sequence[EventSpec],
    *,
    event_top_k: int = 5000,
    top_videos: int = 200,
    per_video_cap: int = 12,
    context_weight: float = 0.0,
    gap_penalty: float = 0.01,
    penalty_mode: str = "log",
    min_gap_s: float = 0.0,
    max_gap_s: float | None = None,
    paths_per_video: int = 1,
    ban_window_s: float = 2.0,
    min_coverage_ratio: float = 0.66,
    include_partial: bool = True,
    return_trace: bool = False,
):
    """Coverage-first bilingual temporal retrieval.

    1) retrieve each event independently in VI + EN;
    2) shortlist videos by event coverage, *without strict intersection*;
    3) run strict monotone DP only on videos that cover every event;
    4) optionally retain partial-coverage videos as weak KIS rerank evidence.

    TRAKE should call with ``include_partial=False`` because it must output one
    frame per event. KIS/QA can keep partial evidence as a bounded video prior.
    """
    events = [e for e in events if str(e.text_vi).strip() or str(e.text_en).strip()]
    if len(events) < 2:
        raise ValueError("Temporal alignment needs at least two events")

    event_maps: List[Dict[str, List[Candidate]]] = []
    event_traces: List[Dict[str, Any]] = []
    for event in events:
        m, tr = _event_candidates_bilingual(
            index,
            event,
            event_top_k,
            context_weight,
            per_video_cap=per_video_cap,
        )
        event_maps.append(m)
        event_traces.append(tr)

    shortlisted, coverage_stats = _coverage_shortlist(
        event_maps,
        top_videos=max(1, int(top_videos)),
        min_coverage_ratio=float(min_coverage_ratio),
    )

    results: List[Dict[str, Any]] = []
    for vid in shortlisted:
        stat = coverage_stats[vid]
        complete = int(stat["coverage_count"]) == len(events)
        if not complete:
            if include_partial:
                results.append({
                    "video_id": vid,
                    "score": float(stat["coverage_score"] * 0.55),
                    "temporal_score": float(stat["coverage_score"] * 0.55),
                    "alignment_score": None,
                    "coverage_score": float(stat["coverage_score"]),
                    "event_coverage_count": int(stat["coverage_count"]),
                    "event_coverage_fraction": float(stat["coverage_fraction"]),
                    "complete": False,
                    "path_index": 0,
                    "global_frame_ids": [],
                    "raw_frame_ids": [],
                    "timestamps": [],
                    "frame_paths": [],
                    "event_supports": [],
                    "events": [e.to_dict() for e in events],
                })
            continue

        per_event = [m[vid] for m in event_maps]
        banned = [set() for _ in events]
        path_found = False
        for path_no in range(max(1, int(paths_per_video))):
            solved = _dp_chain(
                index,
                per_event,
                gap_penalty=float(gap_penalty),
                penalty_mode=str(penalty_mode),
                min_gap_s=float(min_gap_s),
                max_gap_s=max_gap_s,
                banned=banned,
            )
            if solved is None:
                break
            total, chain, supports = solved
            path_found = True
            frames = [index.frames[g] for g in chain]
            alignment_score = max(0.0, float(total) / max(len(events), 1))
            coverage_score = float(stat["coverage_score"])
            temporal_score = 0.45 * alignment_score + 0.55 * coverage_score
            results.append({
                "video_id": vid,
                "score": float(temporal_score),
                "temporal_score": float(temporal_score),
                "alignment_score": float(alignment_score),
                "coverage_score": coverage_score,
                "event_coverage_count": len(events),
                "event_coverage_fraction": 1.0,
                "complete": True,
                "path_index": int(path_no),
                "global_frame_ids": [int(x) for x in chain],
                "raw_frame_ids": [int(f.raw_frame_idx) for f in frames],
                "timestamps": [float(f.timestamp) for f in frames],
                "frame_paths": [str(f.image_path) for f in frames],
                "event_supports": [float(x) for x in supports],
                "events": [e.to_dict() for e in events],
            })

            radius = max(0.0, float(ban_window_s))
            if radius > 0:
                for i, f in enumerate(frames):
                    center = float(f.timestamp)
                    for gid, _support, _cos in per_event[i]:
                        if abs(float(index.frames[int(gid)].timestamp) - center) <= radius:
                            banned[i].add(int(gid))

        # KIS/QA are recall-first: if all events are present in the video but a
        # strict monotone path cannot be formed (often because prose order is
        # ambiguous), preserve the video as unordered coverage evidence. TRAKE
        # passes include_partial=False and therefore remains strict.
        if include_partial and not path_found:
            results.append({
                "video_id": vid,
                "score": float(stat["coverage_score"] * 0.60),
                "temporal_score": float(stat["coverage_score"] * 0.60),
                "alignment_score": None,
                "coverage_score": float(stat["coverage_score"]),
                "event_coverage_count": int(stat["coverage_count"]),
                "event_coverage_fraction": float(stat["coverage_fraction"]),
                "complete": False,
                "path_index": 0,
                "global_frame_ids": [],
                "raw_frame_ids": [],
                "timestamps": [],
                "frame_paths": [],
                "event_supports": [],
                "events": [e.to_dict() for e in events],
                "unordered_full_coverage": True,
            })

    results.sort(
        key=lambda r: (
            bool(r.get("complete")),
            int(r.get("event_coverage_count", 0)),
            float(r.get("score", 0.0)),
        ),
        reverse=True,
    )

    trace = {
        "mode": "coverage_first_bilingual_monotone_dp",
        "event_count": len(events),
        "event_top_k": int(event_top_k),
        "top_videos": int(top_videos),
        "per_video_cap": int(per_video_cap),
        "min_coverage_ratio": float(min_coverage_ratio),
        "shortlisted_videos": int(len(shortlisted)),
        "complete_paths": int(sum(bool(x.get("complete")) for x in results)),
        "event_traces": event_traces,
        "coverage_top": [
            {"video_id": vid, **coverage_stats[vid]}
            for vid in shortlisted[:50]
        ],
    }
    limited = results[: max(1, int(top_videos)) * max(1, int(paths_per_video))]
    return (limited, trace) if return_trace else limited


def align_events(
    index: "RetrievalIndex",
    events: Sequence[str],
    *,
    event_top_k: int = 1000,
    top_videos: int = 100,
    per_video_cap: int = 12,
    context_weight: float = 0.0,
    gap_penalty: float = 0.01,
    penalty_mode: str = "log",
    min_gap_frames: int = 0,
    max_gap_frames: int | None = None,
    paths_per_video: int = 1,
    ban_window_frames: int = 0,
) -> List[Dict[str, Any]]:
    """Compatibility wrapper for older callers using monolingual event strings."""
    specs = [EventSpec(text_vi=str(x).strip()) for x in events if str(x).strip()]
    # Old args were raw-frame based; approximate them in seconds only when set.
    min_gap_s = max(0.0, float(min_gap_frames) / 30.0)
    max_gap_s = None if max_gap_frames is None else max(0.0, float(max_gap_frames) / 30.0)
    ban_window_s = max(0.0, float(ban_window_frames) / 30.0)
    return align_event_specs(
        index,
        specs,
        event_top_k=event_top_k,
        top_videos=top_videos,
        per_video_cap=per_video_cap,
        context_weight=context_weight,
        gap_penalty=gap_penalty,
        penalty_mode=penalty_mode,
        min_gap_s=min_gap_s,
        max_gap_s=max_gap_s,
        paths_per_video=paths_per_video,
        ban_window_s=ban_window_s,
        min_coverage_ratio=1.0,
        include_partial=False,
    )
