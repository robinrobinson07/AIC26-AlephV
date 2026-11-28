from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from source.pipeline.schema import write_jsonl

_VIDEO_RE = re.compile(r"(?P<id>L\d+_V\d+)", re.I)


@dataclass(frozen=True)
class VideoRecord:
    video_id: str
    video_path: str
    fps: float
    frame_count: int
    duration: float
    width: int
    height: int

    def to_dict(self):
        return asdict(self)


def canonical_video_id(path: Path) -> str:
    for token in (path.stem, path.parent.name, str(path)):
        m = _VIDEO_RE.search(token)
        if m:
            return m.group("id").upper()
    return path.stem


def _probe_cv2(path: Path) -> VideoRecord:
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = int(round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)))
    width = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)))
    height = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)))
    cap.release()
    duration = frames / fps if fps > 1e-9 else 0.0
    return VideoRecord(canonical_video_id(path), str(path), fps, frames, duration, width, height)


def discover_videos(video_root: Path, patterns=("*.mp4", "*.mkv", "*.mov", "*.webm")) -> List[VideoRecord]:
    video_root = Path(video_root)
    if not video_root.exists():
        raise FileNotFoundError(f"Video root not found: {video_root}")
    paths: List[Path] = []
    for pattern in patterns:
        paths.extend(video_root.rglob(pattern))
    unique = sorted(set(paths), key=lambda p: (canonical_video_id(p), str(p)))
    rows: List[VideoRecord] = []
    seen = set()
    for path in unique:
        row = _probe_cv2(path)
        if row.video_id in seen:
            raise ValueError(f"Duplicate canonical video_id {row.video_id}: {path}")
        seen.add(row.video_id)
        rows.append(row)
    return rows


def write_catalog(rows: Iterable[VideoRecord], path: Path) -> None:
    write_jsonl(path, (r.to_dict() for r in rows))
