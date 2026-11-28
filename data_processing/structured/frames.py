from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def _require_column(columns: pd.Index, aliases: tuple[str, ...], label: str) -> str:
    lowered = {str(c).strip().lower(): str(c) for c in columns}
    for alias in aliases:
        if alias in lowered:
            return lowered[alias]
    for col in columns:
        value = str(col).strip().lower()
        if any(alias in value for alias in aliases):
            return str(col)
    raise ValueError(f"Không tìm thấy cột {label}. Columns={list(columns)}")


def _optional_column(columns: pd.Index, aliases: tuple[str, ...]) -> str | None:
    try:
        return _require_column(columns, aliases, aliases[0])
    except ValueError:
        return None


def _natural_key(path: Path):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", path.stem)]


def get_ordered_frame_list(data_dir: Path) -> List[Dict[str, Any]]:
    """Create the canonical frame ordering without silently guessing CSV columns.

    Legacy fields remain unchanged. Extra information (``n``, ``fps``,
    ``keyframe_file_id``) is included in-memory and written to a sidecar manifest,
    while ``frames_info.db`` keeps the old table schema.
    """
    keyframes_dir = data_dir / "keyframes"
    map_csv_dir = data_dir / "map-keyframes"
    metadata_dir = data_dir / "metadata"

    if not keyframes_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy keyframes: {keyframes_dir}")

    ordered_frames: List[Dict[str, Any]] = []
    global_id = 0

    for v_dir in sorted((p for p in keyframes_dir.iterdir() if p.is_dir()), key=lambda p: p.name):
        video_id = v_dir.name
        csv_path = map_csv_dir / f"{video_id}.csv"
        meta_path = metadata_dir / f"{video_id}.json"
        if not csv_path.exists():
            raise FileNotFoundError(f"Thiếu map-keyframes của {video_id}: {csv_path}")

        df = pd.read_csv(csv_path)
        col_frame_idx = _require_column(df.columns, ("frame_idx", "frame_index"), "frame_idx")
        col_pts = _require_column(df.columns, ("pts_time", "timestamp", "time"), "pts_time")
        col_n = _optional_column(df.columns, ("n", "keyframe_id", "keyframe_idx"))
        col_fps = _optional_column(df.columns, ("fps",))

        frame_files = sorted(v_dir.glob("*.jpg"), key=_natural_key)
        if len(frame_files) != len(df):
            raise ValueError(
                f"{video_id}: {len(frame_files)} keyframe images != {len(df)} mapping rows. "
                "Dừng thay vì map lệch im lặng."
            )

        # Official mapping is positional; retain the file token for audit.
        for i, frame_file in enumerate(frame_files):
            row = df.iloc[i]
            frame_idx = int(row[col_frame_idx])
            pts_time = float(row[col_pts])
            n = int(row[col_n]) if col_n and pd.notna(row[col_n]) else i
            fps = float(row[col_fps]) if col_fps and pd.notna(row[col_fps]) else 0.0

            if frame_idx < 0 or pts_time < 0:
                raise ValueError(f"{video_id} row {i}: frame_idx/pts_time âm")

            ordered_frames.append(
                {
                    "global_frame_id": global_id,
                    "video_id": video_id,
                    "frame_path": str(frame_file.relative_to(data_dir.parent)),
                    "pts_time": pts_time,
                    "frame_idx": frame_idx,
                    "metadata_path": str(meta_path.relative_to(data_dir.parent)) if meta_path.exists() else None,
                    "n": n,
                    "fps": fps,
                    "keyframe_file_id": frame_file.stem,
                }
            )
            global_id += 1

    return ordered_frames


def build_frames_db(ordered_frames: List[Dict[str, Any]], output_db_path: Path) -> None:
    """Build legacy-compatible SQLite DB plus an audit manifest sidecar."""
    output_db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(output_db_path)
    cursor = conn.cursor()
    cursor.execute("DROP TABLE IF EXISTS frames")
    cursor.execute(
        """
        CREATE TABLE frames (
            global_frame_id INTEGER PRIMARY KEY,
            video_id TEXT,
            frame_path TEXT,
            pts_time REAL,
            frame_idx INTEGER,
            metadata_path TEXT
        )
        """
    )
    cursor.executemany(
        "INSERT INTO frames VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                f["global_frame_id"],
                f["video_id"],
                f["frame_path"],
                f["pts_time"],
                f["frame_idx"],
                f["metadata_path"],
            )
            for f in ordered_frames
        ],
    )
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_frames_video_pts ON frames(video_id, pts_time)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_frames_video_frame ON frames(video_id, frame_idx)")
    conn.commit()
    conn.close()

    manifest_path = output_db_path.with_name("frames_manifest.jsonl")
    with open(manifest_path, "w", encoding="utf-8") as f:
        for row in ordered_frames:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _robust_change_threshold(changes: np.ndarray, min_change: float, mad_scale: float) -> float:
    if changes.size == 0:
        return min_change
    med = float(np.median(changes))
    mad = float(np.median(np.abs(changes - med)))
    adaptive = med + mad_scale * max(mad, 1e-4)
    q90 = float(np.quantile(changes, 0.90))
    return max(float(min_change), min(adaptive, q90))


def _split_long_ranges(
    frames: List[Dict[str, Any]],
    changes: np.ndarray,
    boundaries: List[int],
    *,
    max_scene_duration: float,
    max_keyframes_per_scene: int,
) -> List[int]:
    """Split overly long retrieval scenes near a local visual-change peak.

    A scene manifest is a retrieval unit, not a cinematographic ground truth.
    Very long units (e.g. 2 minutes) hurt ranking, VLM grids and exact-frame
    localization, so they are capped even when the shot detector sees no hard cut.
    """
    out = [boundaries[0]]
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        start = a
        while start < b:
            duration = float(frames[b - 1]["pts_time"]) - float(frames[start]["pts_time"])
            count = b - start
            if duration <= max_scene_duration and count <= max_keyframes_per_scene:
                break

            start_t = float(frames[start]["pts_time"])
            target_t = start_t + max_scene_duration
            # Candidate split boundaries lie after `start` and before `b`.
            candidates = [
                i for i in range(start + 1, b)
                if target_t - 0.35 * max_scene_duration <= float(frames[i]["pts_time"]) <= target_t + 0.10 * max_scene_duration
            ]
            if count > max_keyframes_per_scene:
                hard_i = min(start + max_keyframes_per_scene, b - 1)
                candidates.extend(range(max(start + 1, hard_i - 2), min(b, hard_i + 3)))
            candidates = sorted(set(i for i in candidates if start < i < b))
            if candidates:
                # changes[k] is transition frame k -> k+1, so boundary i uses changes[i-1].
                split = max(candidates, key=lambda i: float(changes[i - 1]) if 0 <= i - 1 < len(changes) else -1.0)
            else:
                # Time-based fallback.
                split = min(range(start + 1, b), key=lambda i: abs(float(frames[i]["pts_time"]) - target_t))
            if split <= start:
                split = min(start + max(1, max_keyframes_per_scene), b)
            out.append(split)
            start = split
        out.append(b)
    return sorted(set(out))


def build_scene_manifest(
    ordered_frames: List[Dict[str, Any]],
    clip_matrix: np.ndarray,
    output_jsonl: Path,
    frame_to_scene_path: Path,
    *,
    min_visual_change: float = 0.18,
    mad_scale: float = 3.0,
    max_time_gap: float = 12.0,
    max_scene_duration: float = 30.0,
    max_keyframes_per_scene: int = 18,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Create retrieval-oriented temporal scene units from normalized CLIP features.

    Hard boundaries come from adjacent visual changes/time gaps. Long surviving
    ranges are additionally capped (default 30 s) near a local visual-change peak.
    This avoids huge 60-120 s pseudo-scenes without changing the manifest schema.
    """
    if clip_matrix.shape[0] != len(ordered_frames):
        raise ValueError("clip_matrix row count phải khớp ordered_frames")

    by_video: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for frame in ordered_frames:
        by_video[frame["video_id"]].append(frame)

    scenes: List[Dict[str, Any]] = []
    frame_to_scene: Dict[str, str] = {}

    for video_id in sorted(by_video):
        frames = sorted(by_video[video_id], key=lambda f: (float(f["pts_time"]), int(f["frame_idx"])))
        gids = np.asarray([int(f["global_frame_id"]) for f in frames], dtype=np.int64)
        feats = clip_matrix[gids]
        sims = np.sum(feats[1:] * feats[:-1], axis=1) if len(frames) > 1 else np.empty(0, dtype=np.float32)
        changes = 1.0 - sims
        threshold = _robust_change_threshold(changes, min_visual_change, mad_scale)

        boundaries = [0]
        for i in range(1, len(frames)):
            gap = float(frames[i]["pts_time"]) - float(frames[i - 1]["pts_time"])
            change = float(1.0 - np.dot(feats[i], feats[i - 1]))
            if gap > max_time_gap or change >= threshold:
                boundaries.append(i)
        boundaries.append(len(frames))
        boundaries = sorted(set(boundaries))
        boundaries = _split_long_ranges(
            frames, changes, boundaries,
            max_scene_duration=float(max_scene_duration),
            max_keyframes_per_scene=int(max_keyframes_per_scene),
        )

        for local_scene_id, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            if a >= b:
                continue
            chunk = frames[a:b]
            chunk_gids = [int(f["global_frame_id"]) for f in chunk]
            scene_id = f"{video_id}:S{local_scene_id:04d}"

            scene_feat = clip_matrix[np.asarray(chunk_gids)]
            mean = scene_feat.mean(axis=0)
            mean /= max(float(np.linalg.norm(mean)), 1e-12)
            rep_pos = int(np.argmax(scene_feat @ mean))
            representative_gid = chunk_gids[rep_pos]

            scene = {
                "scene_id": scene_id,
                "video_id": video_id,
                "local_scene_id": local_scene_id,
                "start_time": float(chunk[0]["pts_time"]),
                "end_time": float(chunk[-1]["pts_time"]),
                "start_frame_idx": int(chunk[0]["frame_idx"]),
                "end_frame_idx": int(chunk[-1]["frame_idx"]),
                "global_frame_ids": chunk_gids,
                "representative_global_frame_id": representative_gid,
                "keyframe_count": len(chunk),
                "visual_change_threshold": threshold,
            }
            scenes.append(scene)
            for gid in chunk_gids:
                frame_to_scene[str(gid)] = scene_id

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for row in scenes:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(frame_to_scene_path, "w", encoding="utf-8") as f:
        json.dump(frame_to_scene, f, ensure_ascii=False, separators=(",", ":"))
    logging.info("Built %d scene groups (max duration %.1fs)", len(scenes), max_scene_duration)
    return scenes, frame_to_scene


def rebuild_scenes_from_processed(
    processed_dir: Path,
    *,
    max_scene_duration: float = 30.0,
    max_keyframes_per_scene: int = 18,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Fast scene-only rebuild using existing DB + normalized CLIP matrix."""
    processed_dir = Path(processed_dir)
    db = processed_dir / "frames_info.db"
    clip_path = processed_dir / "clip_master.npy"
    if not db.exists() or not clip_path.exists():
        raise FileNotFoundError("Cần frames_info.db và clip_master.npy trước khi rebuild scenes")
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute(
        "SELECT global_frame_id, video_id, frame_path, pts_time, frame_idx, metadata_path FROM frames ORDER BY global_frame_id"
    )]
    conn.close()
    clip = np.load(clip_path, mmap_mode="r")
    return build_scene_manifest(
        rows, clip,
        processed_dir / "scenes.jsonl",
        processed_dir / "frame_to_scene.json",
        max_scene_duration=max_scene_duration,
        max_keyframes_per_scene=max_keyframes_per_scene,
    )
