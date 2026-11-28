from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np

from source.pipeline.schema import SceneRecord, read_jsonl, write_jsonl, write_jsonl_atomic
from data_processing.video.catalog import VideoRecord


def import_scene_manifest(source: Path, destination: Path, videos: Sequence[VideoRecord]) -> list[SceneRecord]:
    """Validate notebook boundaries against the local video catalog before publishing them."""
    if not source.is_file():
        raise FileNotFoundError(source)
    scenes = [SceneRecord(**row) for row in read_jsonl(source)]
    lengths = {video.video_id: video.frame_count for video in videos}
    if not scenes or {scene.video_id for scene in scenes} != set(lengths):
        raise ValueError("The scene manifest must cover exactly the videos in the local catalog.")
    if len({(scene.video_id, scene.scene_id) for scene in scenes}) != len(scenes):
        raise ValueError("The scene manifest contains duplicate scene IDs within a video.")
    for scene in scenes:
        if not 0 <= scene.start_frame <= scene.end_frame < lengths[scene.video_id]:
            raise ValueError(f"Scene outside the video frame range: {scene.video_id}/{scene.scene_id}")

    if source.resolve() != destination.resolve():
        write_jsonl_atomic(destination, (scene.to_dict() for scene in scenes))
    return scenes


def _load_transnet_class(repo: Path):
    repo = Path(repo)
    candidates = [repo / "transnetv2.py", repo / "inference" / "transnetv2.py"]
    module_path = next((p for p in candidates if p.exists()), None)
    if module_path is None:
        raise FileNotFoundError(
            f"Could not find transnetv2.py under {repo}. Clone the official TransNetV2 repo "
            "or pass --transnet-repo to the directory containing transnetv2.py."
        )
    spec = importlib.util.spec_from_file_location("aic_transnetv2", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cls = getattr(module, "TransNetV2", None)
    if cls is None:
        raise ImportError(f"{module_path} has no TransNetV2 class")
    return cls


def _normalize_scenes(raw: np.ndarray, frame_count: int) -> List[tuple[int, int]]:
    arr = np.asarray(raw)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"Unexpected TransNetV2 scene shape: {arr.shape}")
    out: List[tuple[int, int]] = []
    for a, b in arr[:, :2].tolist():
        a = max(0, int(a))
        b = min(max(a, int(b)), max(0, frame_count - 1))
        if b >= a:
            out.append((a, b))
    if not out and frame_count > 0:
        out = [(0, frame_count - 1)]
    # Ensure deterministic, monotone, non-overlapping output.
    out.sort()
    cleaned: List[tuple[int, int]] = []
    for a, b in out:
        if cleaned and a <= cleaned[-1][1]:
            # TransNet normally emits contiguous boundaries. If malformed,
            # preserve the later shot but remove overlap rather than duplicate frames.
            a = cleaned[-1][1] + 1
        if a <= b:
            cleaned.append((a, b))
    return cleaned


def detect_video_scenes(video: VideoRecord, transnet_repo: Path, *, model=None) -> List[SceneRecord]:
    """Run official-style TransNetV2 inference and return shot records.

    The adapter follows the API used by the public TransNetV2 implementation:
    ``predict_video`` -> single-frame predictions -> ``predictions_to_scenes``.
    """
    if model is None:
        model = _load_transnet_class(transnet_repo)()
    prediction = model.predict_video(video.video_path)
    if not isinstance(prediction, (tuple, list)) or len(prediction) < 2:
        raise RuntimeError("Unexpected TransNetV2 predict_video return value")
    single = prediction[1]
    scenes = model.predictions_to_scenes(single)
    ranges = _normalize_scenes(scenes, video.frame_count)
    out: List[SceneRecord] = []
    for i, (a, b) in enumerate(ranges):
        fps = float(video.fps)
        out.append(
            SceneRecord(
                video_id=video.video_id,
                scene_id=f"{video.video_id}:S{i:05d}",
                start_frame=a,
                end_frame=b,
                fps=fps,
                start_time=(a / fps if fps > 1e-9 else 0.0),
                end_time=(b / fps if fps > 1e-9 else 0.0),
            )
        )
    return out


def detect_catalog(
    videos: Sequence[VideoRecord],
    transnet_repo: Path,
    out_dir: Path,
    combined_manifest: Path,
    *,
    resume: bool = True,
) -> List[SceneRecord]:
    """Process a video catalog with per-video resumability.

    Per-video JSONL files are the checkpoints. Existing non-empty files are
    reused, making the long GPU shot-detection job safe to resume on Kaggle.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = None
    all_rows: List[SceneRecord] = []
    for video in videos:
        path = out_dir / f"{video.video_id}.jsonl"
        rows: List[SceneRecord] = []
        if resume and path.exists() and path.stat().st_size > 0:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    rows.append(SceneRecord(**d))
        else:
            if model is None:
                model = _load_transnet_class(transnet_repo)()
            rows = detect_video_scenes(video, transnet_repo, model=model)
            write_jsonl(path, (r.to_dict() for r in rows))
        all_rows.extend(rows)
    all_rows.sort(key=lambda r: (r.video_id, r.start_frame, r.end_frame))
    write_jsonl(combined_manifest, (r.to_dict() for r in all_rows))
    return all_rows
