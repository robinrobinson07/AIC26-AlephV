from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from data_processing.video.frames import (
    decode_selected_frames,
    load_video_catalog,
    write_dense_window_jpegs,
)
from .vlm_backends import create_vlm_backend
from .qa_evidence import make_image_grid


TRAKE_REFINER_VERSION = "trake-raw-boundary-refiner"


@dataclass(frozen=True)
class TrakeRefinedEvent:
    event_index: int
    event_text: str
    boundary_mode: str
    coarse_frame_idx: int
    coarse_timestamp: float
    refined_frame_idx: int
    refined_timestamp: float
    frame_path: str
    confidence: float
    stage: str
    fallback: bool
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _boundary_mode(text: str) -> str:
    """Infer what temporal boundary the wording requests.

    This is intentionally generic.  It does not encode any competition query;
    it only distinguishes first-true, completed-state and representative events.
    """
    q = re.sub(r"\s+", " ", str(text or "").strip()).casefold()
    if re.search(
        r"\b(?:hoàn\s+tất|hoàn\s+thành|kết\s+thúc|xong|"
        r"complet(?:e|ed|es|ion)|finish(?:ed|es)?)\b",
        q,
    ):
        return "completed_state"
    if re.search(
        r"\b(?:bắt\s+đầu|đầu\s+tiên|lần\s+đầu|khoảnh\s+khắc|"
        r"chạm|ngậm|cắn|begin|start|first|touch|bite|grasp)\b",
        q,
    ):
        return "first_true"
    # TRAKE events are temporal moments even when no explicit boundary word is
    # present.  Earliest full satisfaction is safer than a pretty midpoint.
    return "first_true"


def _parse_selection(raw: str, n_cells: int) -> Dict[str, Any]:
    text = str(raw or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    data: Dict[str, Any] = {}
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                data = obj
        except Exception:
            data = {}

    cell = str(data.get("cell", "") or "").strip().upper()
    cm = re.fullmatch(r"F(\d+)", cell)
    idx = int(cm.group(1)) - 1 if cm else -1
    if not (0 <= idx < int(n_cells)):
        # Conservative salvage from free text such as "F7".
        sm = re.search(r"\bF(\d+)\b", text, re.I)
        idx = int(sm.group(1)) - 1 if sm else -1
    if not (0 <= idx < int(n_cells)):
        idx = -1

    try:
        confidence = float(data.get("confidence", 0.0) or 0.0)
    except Exception:
        confidence = 0.0
    return {
        "index": idx,
        "cell": f"F{idx+1}" if idx >= 0 else "",
        "confidence": max(0.0, min(1.0, confidence)),
        "reason": str(data.get("reason", "") or "").strip()[:300],
        "raw": text[:2000],
    }


class TrakeRawFrameRefiner:
    """Two-stage raw-video refiner for TRAKE event boundaries.

    Stage 1: sample a broad raw window around the canonical DP event.
    Stage 2: decode consecutive raw frames around the selected coarse cell and
             ask the VLM for the exact first/completed state.

    The refiner NEVER changes video ranking or event order.  On any failure it
    returns the canonical raw frame for that event.
    """

    def __init__(
        self,
        project_root: Path,
        index,
        *,
        video_catalog_path: Path,
        output_dir: Path,
        model_name: str = "gemini-lite",
        provider: str = "auto",
    ):
        self.root = Path(project_root)
        self.index = index
        self.catalog = (
            load_video_catalog(Path(video_catalog_path))
            if Path(video_catalog_path).exists()
            else {}
        )
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = str(model_name)
        self.provider = str(provider)
        self.vlm = create_vlm_backend(
            self.root,
            self.model_name,
            provider=self.provider,
        )

    @staticmethod
    def _progress(
        callback: Optional[Callable[[str, str, str], None]],
        level: str,
        stage: str,
        message: str,
    ) -> None:
        if callback is None:
            return
        try:
            callback(str(level), str(stage), str(message))
        except Exception:
            pass

    @staticmethod
    def _window_bounds(
        coarse_times: Sequence[float],
        event_index: int,
        radius_s: float,
    ) -> Tuple[float, float]:
        i = int(event_index)
        center = float(coarse_times[i])
        lo = center - float(radius_s)
        hi = center + float(radius_s)
        if i > 0:
            lo = max(
                lo,
                (float(coarse_times[i - 1]) + center) / 2.0,
            )
        if i + 1 < len(coarse_times):
            hi = min(
                hi,
                (center + float(coarse_times[i + 1])) / 2.0,
            )
        if hi <= lo:
            lo = center - min(0.5, float(radius_s))
            hi = center + min(0.5, float(radius_s))
        return max(0.0, lo), max(0.0, hi)

    def _write_exact_frames(
        self,
        video,
        indices: Sequence[int],
        output_dir: Path,
    ) -> List[Tuple[int, float, Path]]:
        import cv2

        output_dir.mkdir(parents=True, exist_ok=True)
        out: List[Tuple[int, float, Path]] = []
        for raw_idx, frame in decode_selected_frames(
            video.video_path,
            list(indices),
        ):
            path = output_dir / f"{video.video_id}_{int(raw_idx):09d}.jpg"
            if not path.exists():
                ok = cv2.imwrite(
                    str(path),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 94],
                )
                if not ok:
                    raise RuntimeError(f"Cannot write TRAKE frame: {path}")
            ts = (
                float(raw_idx) / float(video.fps)
                if float(video.fps) > 1e-9
                else 0.0
            )
            out.append((int(raw_idx), ts, path))
        return out

    @staticmethod
    def _clip_candidates(
        rows: Sequence[Tuple[int, float, Path]],
        lo_s: float,
        hi_s: float,
    ) -> List[Tuple[int, float, Path]]:
        kept = [
            x
            for x in rows
            if float(lo_s) - 1e-6 <= float(x[1]) <= float(hi_s) + 1e-6
        ]
        return kept or list(rows)

    def _grid(
        self,
        video_id: str,
        event_index: int,
        stage: str,
        candidates: Sequence[Tuple[int, float, Path]],
    ) -> Path:
        paths = [Path(x[2]) for x in candidates]
        labels = [
            f"frame={int(raw)} t={float(ts):.3f}s"
            for raw, ts, _path in candidates
        ]
        out = (
            self.output_dir
            / str(video_id)
            / f"E{int(event_index)+1}_{stage}.jpg"
        )
        cols = 4 if stage == "fine" else 3
        cell_size = (384, 270) if stage == "fine" else (448, 315)
        make_image_grid(
            paths,
            out,
            cols=cols,
            cell_size=cell_size,
            labels=labels,
        )
        return out

    def _select(
        self,
        *,
        grid_path: Path,
        candidates: Sequence[Tuple[int, float, Path]],
        event_text: str,
        boundary_mode: str,
        previous_event: str,
        next_event: str,
        stage: str,
    ) -> Tuple[Optional[Tuple[int, float, Path]], Dict[str, Any]]:
        prompt = f"""Select the exact TRAKE event frame from an ORDERED temporal grid.

TARGET EVENT:
<<<{event_text}>>>

PREVIOUS EVENT (context only):
{previous_event or '(none)'}

NEXT EVENT (context only):
{next_event or '(none)'}

BOUNDARY MODE: {boundary_mode}
STAGE: {stage}

Rules:
- F1..Fn are chronological raw-video frames.
- first_true: choose the EARLIEST frame where the target state/action is visibly true.
- completed_state: choose the EARLIEST frame where the described completed state is fully satisfied.
- Do not choose the prettiest or most representative later frame.
- A contact event (touching/biting/grasping/placing) becomes true at the first visible contact.
- Ignore the previous/next event except to avoid selecting the wrong action.
- If no cell supports the target, return cell="" and confidence=0.

Return JSON ONLY:
{{"cell":"F# or empty","confidence":0.0,"reason":"brief visual reason"}}
"""
        raw, metrics = self.vlm.answer(
            Path(grid_path),
            prompt,
            max_new_tokens=96,
        )
        parsed = _parse_selection(raw, len(candidates))
        parsed["metrics"] = metrics
        if parsed["index"] < 0:
            return None, parsed
        return candidates[int(parsed["index"])], parsed

    def refine_path(
        self,
        *,
        video_id: str,
        events: Sequence[str],
        coarse_gids: Sequence[int],
        window_s: float = 4.0,
        progress_callback: Optional[
            Callable[[str, str, str], None]
        ] = None,
    ) -> Tuple[List[TrakeRefinedEvent], Dict[str, Any]]:
        events = [str(x) for x in events]
        coarse_gids = [int(x) for x in coarse_gids]
        if len(events) != len(coarse_gids):
            raise ValueError("events/coarse_gids length mismatch")

        video = self.catalog.get(str(video_id))
        if video is None or not Path(video.video_path).exists() or video.fps <= 0:
            rows = []
            for i, (event, gid) in enumerate(zip(events, coarse_gids), start=1):
                f = self.index.frames[int(gid)]
                rows.append(
                    TrakeRefinedEvent(
                        event_index=i,
                        event_text=event,
                        boundary_mode=_boundary_mode(event),
                        coarse_frame_idx=int(f.raw_frame_idx),
                        coarse_timestamp=float(f.timestamp),
                        refined_frame_idx=int(f.raw_frame_idx),
                        refined_timestamp=float(f.timestamp),
                        frame_path=str(f.image_path),
                        confidence=0.0,
                        stage="canonical-fallback",
                        fallback=True,
                        reason="raw video unavailable",
                    )
                )
            return rows, {
                "version": TRAKE_REFINER_VERSION,
                "video_id": str(video_id),
                "fallback": True,
                "reason": "raw video unavailable",
            }

        coarse_frames = [self.index.frames[g] for g in coarse_gids]
        coarse_times = [float(f.timestamp) for f in coarse_frames]
        refined: List[TrakeRefinedEvent] = []
        event_traces: List[Dict[str, Any]] = []
        previous_raw = -1

        for i, (event_text, coarse_gid) in enumerate(zip(events, coarse_gids)):
            coarse = self.index.frames[int(coarse_gid)]
            mode = _boundary_mode(event_text)
            lo_s, hi_s = self._window_bounds(
                coarse_times,
                i,
                max(0.5, float(window_s)),
            )
            self._progress(
                progress_callback,
                "STEP",
                "REFINE",
                (
                    f"{video_id} E{i+1}: coarse={int(coarse.raw_frame_idx)} "
                    f"t={float(coarse.timestamp):.3f}s mode={mode} "
                    f"window={lo_s:.2f}-{hi_s:.2f}s"
                ),
            )

            broad_dir = self.output_dir / str(video_id) / f"E{i+1}_broad"
            broad = write_dense_window_jpegs(
                video,
                center_frame=int(coarse.raw_frame_idx),
                output_dir=broad_dir,
                radius_s=max(0.5, float(window_s)),
                max_frames=18,
                jpeg_quality=94,
            )
            broad = self._clip_candidates(broad, lo_s, hi_s)
            if previous_raw >= 0:
                broad = [x for x in broad if int(x[0]) > previous_raw] or broad

            broad_grid = self._grid(video_id, i, "coarse", broad)
            broad_pick, broad_trace = self._select(
                grid_path=broad_grid,
                candidates=broad,
                event_text=event_text,
                boundary_mode=mode,
                previous_event=events[i - 1] if i > 0 else "",
                next_event=events[i + 1] if i + 1 < len(events) else "",
                stage="coarse",
            )
            self._progress(
                progress_callback,
                "INFO",
                "REFINE",
                (
                    f"{video_id} E{i+1}: coarse VLM cell={broad_trace.get('cell','')} "
                    f"conf={float(broad_trace.get('confidence',0.0)):.2f}"
                ),
            )

            fallback = broad_pick is None
            picked = broad_pick or min(
                broad,
                key=lambda x: abs(float(x[1]) - float(coarse.timestamp)),
            )
            final_trace = broad_trace
            final_stage = "coarse-grid"

            # Fine stage: consecutive frames around the broad choice.  This is
            # the exact-boundary stage rather than another sparse sample.
            half = 8
            center_raw = int(picked[0])
            fine_indices = list(range(center_raw - half, center_raw + half + 1))
            fine_indices = [
                x
                for x in fine_indices
                if x >= 0
                and (video.frame_count <= 0 or x < int(video.frame_count))
                and (float(x) / float(video.fps)) >= lo_s - 1e-6
                and (float(x) / float(video.fps)) <= hi_s + 1e-6
                and x > previous_raw
            ]
            if fine_indices:
                fine_dir = self.output_dir / str(video_id) / f"E{i+1}_fine"
                fine = self._write_exact_frames(video, fine_indices, fine_dir)
                fine_grid = self._grid(video_id, i, "fine", fine)
                fine_pick, fine_trace = self._select(
                    grid_path=fine_grid,
                    candidates=fine,
                    event_text=event_text,
                    boundary_mode=mode,
                    previous_event=events[i - 1] if i > 0 else "",
                    next_event=events[i + 1] if i + 1 < len(events) else "",
                    stage="fine-consecutive-frames",
                )
                self._progress(
                    progress_callback,
                    "INFO",
                    "REFINE",
                    (
                        f"{video_id} E{i+1}: fine VLM cell={fine_trace.get('cell','')} "
                        f"conf={float(fine_trace.get('confidence',0.0)):.2f}"
                    ),
                )
                if fine_pick is not None:
                    picked = fine_pick
                    final_trace = fine_trace
                    final_stage = "fine-consecutive"
                    fallback = False

            raw_idx, ts, path = picked
            if int(raw_idx) <= previous_raw:
                # Last monotonic safeguard.  Prefer the first available raw frame
                # after the previous event; otherwise retain canonical fallback.
                candidate_pool = [
                    x for x in broad if int(x[0]) > previous_raw
                ]
                if candidate_pool:
                    picked = candidate_pool[0]
                    raw_idx, ts, path = picked
                    final_stage += "+monotonic-clamp"
                else:
                    raw_idx = max(previous_raw + 1, int(coarse.raw_frame_idx))
                    ts = float(raw_idx) / float(video.fps)
                    path = Path(coarse.image_path)
                    fallback = True
                    final_stage = "canonical-monotonic-fallback"

            previous_raw = int(raw_idx)
            confidence = float(final_trace.get("confidence", 0.0) or 0.0)
            reason = str(final_trace.get("reason", "") or "")
            row = TrakeRefinedEvent(
                event_index=i + 1,
                event_text=event_text,
                boundary_mode=mode,
                coarse_frame_idx=int(coarse.raw_frame_idx),
                coarse_timestamp=float(coarse.timestamp),
                refined_frame_idx=int(raw_idx),
                refined_timestamp=float(ts),
                frame_path=str(path),
                confidence=confidence,
                stage=final_stage,
                fallback=bool(fallback),
                reason=reason,
            )
            refined.append(row)
            event_traces.append(
                {
                    "event_index": i + 1,
                    "boundary_mode": mode,
                    "window": [float(lo_s), float(hi_s)],
                    "coarse": broad_trace,
                    "final": final_trace,
                    "result": row.to_dict(),
                }
            )
            self._progress(
                progress_callback,
                "SUCCESS" if not fallback else "WARN",
                "REFINE",
                (
                    f"{video_id} E{i+1}: raw {int(coarse.raw_frame_idx)} "
                    f"-> {int(raw_idx)} ({float(ts):.3f}s) "
                    f"conf={confidence:.2f}"
                ),
            )

        return refined, {
            "version": TRAKE_REFINER_VERSION,
            "video_id": str(video_id),
            "model": self.model_name,
            "provider": self.provider,
            "events": event_traces,
            "fallback_count": int(sum(x.fallback for x in refined)),
        }
