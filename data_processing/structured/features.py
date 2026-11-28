from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Return a float32 row-wise L2-normalized copy/view-safe array."""
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (matrix / norms).astype(np.float32, copy=False)


def process_clip_features(
    ordered_frames: List[Dict[str, Any]],
    data_dir: Path,
    output_path: Path,
    *,
    feature_dir_name: str = "clip-features",
    write_report: bool = True,
) -> np.ndarray:
    """Merge BTC CLIP features into the legacy ``clip_master.npy`` format.

    Important invariants:
    - row ``global_frame_id`` always corresponds to that frame;
    - output is float32;
    - every row is L2 normalized, so dot product == cosine similarity.

    The output filename/shape stays compatible with the previous pipeline.
    """
    if not ordered_frames:
        raise ValueError("Danh sách frame trống; không thể tạo clip_master.npy")

    clip_dir = data_dir / feature_dir_name
    if not clip_dir.exists():
        # The official material has appeared with both spellings in team code.
        alt = data_dir / "clip_features"
        if alt.exists():
            clip_dir = alt
        else:
            raise FileNotFoundError(f"Không tìm thấy thư mục CLIP feature: {clip_dir}")

    total_frames = len(ordered_frames)
    feature_dim: int | None = None
    master_clip: np.ndarray | None = None

    video_groups: Dict[str, List[int]] = {}
    for frame in ordered_frames:
        video_groups.setdefault(frame["video_id"], []).append(int(frame["global_frame_id"]))

    report = {
        "total_frames": total_frames,
        "videos": 0,
        "feature_dim": None,
        "normalized": True,
        "missing": [],
        "mismatch": [],
    }

    for video_id, global_ids in video_groups.items():
        npy_path = clip_dir / f"{video_id}.npy"
        if not npy_path.exists():
            report["missing"].append(str(npy_path))
            raise FileNotFoundError(f"Thiếu CLIP feature cho {video_id}: {npy_path}")

        video_features = np.load(npy_path)
        if video_features.ndim != 2:
            raise ValueError(f"{npy_path} phải là ma trận 2D, nhận shape={video_features.shape}")
        if video_features.shape[0] != len(global_ids):
            report["mismatch"].append(
                {"video_id": video_id, "vectors": int(video_features.shape[0]), "frames": len(global_ids)}
            )
            raise ValueError(
                f"{video_id}: {video_features.shape[0]} CLIP vectors != {len(global_ids)} keyframes"
            )

        if feature_dim is None:
            feature_dim = int(video_features.shape[1])
            master_clip = np.zeros((total_frames, feature_dim), dtype=np.float32)
        elif int(video_features.shape[1]) != feature_dim:
            raise ValueError(
                f"Feature dimension không đồng nhất: {video_id} có {video_features.shape[1]}, expected {feature_dim}"
            )

        assert master_clip is not None
        video_features = _l2_normalize_rows(video_features)
        master_clip[np.asarray(global_ids, dtype=np.int64)] = video_features
        report["videos"] += 1

    assert master_clip is not None and feature_dim is not None

    # Catch silent zero rows / corrupt mapping before saving.
    norms = np.linalg.norm(master_clip, axis=1)
    bad = np.where(norms < 0.99)[0]
    if bad.size:
        sample = bad[:10].tolist()
        raise ValueError(f"Có {bad.size} CLIP rows không hợp lệ sau merge, ví dụ global_id={sample}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, master_clip)

    report["feature_dim"] = feature_dim
    report["norm_min"] = float(norms.min())
    report["norm_max"] = float(norms.max())
    if write_report:
        with open(output_path.with_suffix(".report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    logging.info(
        "Saved normalized CLIP master: shape=%s, norm=[%.6f, %.6f]",
        master_clip.shape,
        norms.min(),
        norms.max(),
    )
    return master_clip


def process_objects(
    ordered_frames: List[Dict[str, Any]],
    data_dir: Path,
    out_objects: Path,
    out_vocab: Path,
    *,
    score_threshold: float = 0.20,
) -> None:
    """Build legacy ``objects_master.json`` without changing tuple layout.

    Legacy item layout is intentionally preserved as:
    ``[score, entity_name, entity_mid, bbox, class_id]``.
    """
    objects_dir = data_dir / "objects"
    master_dict: Dict[str, list] = {}
    entities_set = set()
    label_map: Dict[str, int] = {}

    for frame in ordered_frames:
        gid = str(frame["global_frame_id"])
        video_id = frame["video_id"]
        frame_filename = Path(frame["frame_path"]).stem
        json_path = objects_dir / video_id / f"{frame_filename}.json"
        filtered_objects = []

        if json_path.exists():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                scores = obj.get("detection_scores", [])
                mids = obj.get("detection_class_names", [])
                names = obj.get("detection_class_entities", [])
                boxes = obj.get("detection_boxes", [])
                labels = obj.get("detection_class_labels", [])
                n = min(len(scores), len(mids), len(names), len(boxes), len(labels))
                if len({len(scores), len(mids), len(names), len(boxes), len(labels)}) != 1:
                    logging.warning("Object arrays length mismatch: %s", json_path)
                for i in range(n):
                    score = float(scores[i])
                    if score < score_threshold:
                        continue
                    name = str(names[i])
                    class_id = int(labels[i])
                    filtered_objects.append([score, name, str(mids[i]), boxes[i], class_id])
                    entities_set.add(name)
                    label_map.setdefault(name, class_id)
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                logging.warning("Object parse error %s: %s", json_path, exc)

        master_dict[gid] = filtered_objects

    out_objects.parent.mkdir(parents=True, exist_ok=True)
    with open(out_objects, "w", encoding="utf-8") as f:
        json.dump(master_dict, f, ensure_ascii=False, separators=(",", ":"))
    with open(out_vocab, "w", encoding="utf-8") as f:
        json.dump({"entities": sorted(entities_set), "label_map": label_map}, f, ensure_ascii=False, indent=2)
