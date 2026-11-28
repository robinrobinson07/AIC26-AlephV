from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

from source.pipeline.schema import read_jsonl


@dataclass(frozen=True)
class CatalogVideo:
    video_id: str
    video_path: str
    fps: float
    frame_count: int
    duration: float = 0.0
    width: int = 0
    height: int = 0


def load_video_catalog(path: Path) -> Dict[str, CatalogVideo]:
    rows: Dict[str, CatalogVideo] = {}
    for raw in read_jsonl(Path(path)):
        row = CatalogVideo(
            video_id=str(raw["video_id"]),
            video_path=str(raw["video_path"]),
            fps=float(raw.get("fps", 0.0) or 0.0),
            frame_count=int(raw.get("frame_count", 0) or 0),
            duration=float(raw.get("duration", 0.0) or 0.0),
            width=int(raw.get("width", 0) or 0),
            height=int(raw.get("height", 0) or 0),
        )
        if row.video_id in rows:
            raise ValueError(f"Duplicate video_id in catalog: {row.video_id}")
        rows[row.video_id] = row
    return rows


def decode_selected_frames(video_path: Path | str, raw_frame_indices: Sequence[int]) -> Iterator[Tuple[int, object]]:
    """Decode selected raw frames in one forward pass.

    Skipped frames use ``grab()`` so large sparse manifests do not materialize
    every intermediate BGR image.  Returned arrays are OpenCV BGR frames.
    """
    import cv2

    wanted = sorted({int(x) for x in raw_frame_indices if int(x) >= 0})
    if not wanted:
        return
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frame_no = 0
    try:
        for target in wanted:
            while frame_no < target:
                if not cap.grab():
                    raise RuntimeError(f"Video ended before raw frame {target}: {video_path}")
                frame_no += 1
            if not cap.grab():
                raise RuntimeError(f"Video ended before raw frame {target}: {video_path}")
            ok, frame = cap.retrieve()
            frame_no += 1
            if not ok or frame is None:
                raise RuntimeError(f"Failed to retrieve raw frame {target}: {video_path}")
            yield target, frame
    finally:
        cap.release()


def dense_window_indices(
    *,
    center_frame: int,
    fps: float,
    frame_count: int,
    radius_s: float = 8.0,
    max_frames: int = 12,
) -> List[int]:
    """Evenly sample a raw-video window while always keeping the anchor frame."""
    import numpy as np

    center = max(0, int(center_frame))
    fps = max(float(fps), 1e-6)
    radius = max(0, int(round(float(radius_s) * fps)))
    lo = max(0, center - radius)
    hi = center + radius
    if frame_count > 0:
        hi = min(hi, int(frame_count) - 1)
    if hi < lo:
        return [center]
    n = max(1, int(max_frames))
    if hi - lo + 1 <= n:
        ids = list(range(lo, hi + 1))
    else:
        ids = np.linspace(lo, hi, num=n, dtype=np.int64).tolist()
    ids.append(center)
    ids = sorted(set(int(x) for x in ids if lo <= int(x) <= hi))
    if len(ids) > n:
        # Keep center and approximately uniform support around it.
        others = [x for x in ids if x != center]
        keep_n = max(0, n - 1)
        if keep_n and len(others) > keep_n:
            pos = np.linspace(0, len(others) - 1, num=keep_n, dtype=np.int64)
            others = [others[int(i)] for i in pos]
        ids = sorted(others + [center])
    return ids


def write_dense_window_jpegs(
    video: CatalogVideo,
    *,
    center_frame: int,
    output_dir: Path,
    radius_s: float = 8.0,
    max_frames: int = 12,
    jpeg_quality: int = 92,
) -> List[Tuple[int, float, Path]]:
    """Decode a dense evidence window from the raw MP4 and persist JPEGs."""
    import cv2

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ids = dense_window_indices(
        center_frame=center_frame,
        fps=video.fps,
        frame_count=video.frame_count,
        radius_s=radius_s,
        max_frames=max_frames,
    )
    out: List[Tuple[int, float, Path]] = []
    for raw_idx, frame in decode_selected_frames(video.video_path, ids):
        path = output_dir / f"{video.video_id}_{raw_idx:09d}.jpg"
        if not path.exists():
            ok = cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            if not ok:
                raise RuntimeError(f"Failed to write QA evidence frame: {path}")
        ts = float(raw_idx) / float(video.fps) if video.fps > 1e-9 else 0.0
        out.append((int(raw_idx), ts, path))
    return out
