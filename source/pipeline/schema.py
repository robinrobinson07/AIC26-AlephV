"""Records and file helpers for pipeline artifacts."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, Iterable, Iterator, List


@dataclass(frozen=True)
class SceneRecord:
    video_id: str
    scene_id: str
    start_frame: int
    end_frame: int
    fps: float
    start_time: float
    end_time: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KeyframeRecord:
    global_frame_id: int
    keyframe_id: str
    video_id: str
    scene_id: str
    raw_frame_idx: int
    timestamp: float
    image_path: str
    source_width: int = 0
    source_height: int = 0
    sample_reason: str = ""
    local_scene_order: int = 0
    coverage_forced: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ObjectAggregate:
    class_name: str
    count: int
    max_confidence: float
    mean_confidence: float
    total_area: float
    bboxes: List[List[float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_jsonl_atomic(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write_jsonl(temporary, rows)
        for attempt in range(4):
            try:
                temporary.replace(path)
                break
            except PermissionError as exc:
                # Windows can briefly hold a replaced file while another writer commits.
                if getattr(exc, "winerror", None) not in {5, 32} or attempt == 3:
                    raise
                time.sleep(0.025 * 2**attempt)
    finally:
        temporary.unlink(missing_ok=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return iter(())

    def _it() -> Iterator[Dict[str, Any]]:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        yield row
    return _it()
