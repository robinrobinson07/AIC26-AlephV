from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

from data_processing.video.frames import decode_selected_frames, load_video_catalog
from data_processing.video.keyframes import load_keyframes
from source.pipeline.schema import ObjectAggregate, file_sha256, write_jsonl_atomic

DEFAULT_YOLO_MODEL = "yolo11x.pt"


def aggregate_yolo_result(result, *, min_conf: float = 0.20) -> Dict[str, ObjectAggregate]:
    names = getattr(result, "names", {}) or {}
    boxes = getattr(result, "boxes", None)
    if boxes is None or getattr(boxes, "xyxy", None) is None:
        return {}
    xyxy = boxes.xyxy.detach().float().cpu().numpy()
    conf = boxes.conf.detach().float().cpu().numpy()
    cls = boxes.cls.detach().float().cpu().numpy().astype(int)
    shape = getattr(result, "orig_shape", None)
    h, w = (float(shape[0]), float(shape[1])) if shape is not None else (1.0, 1.0)
    h, w = max(h, 1.0), max(w, 1.0)

    grouped: Dict[str, List[tuple[float, List[float], float]]] = defaultdict(list)
    for box, score, cid in zip(xyxy, conf, cls):
        score = float(score)
        if score < min_conf:
            continue
        name = str(names.get(int(cid), int(cid)))
        x1, y1, x2, y2 = [float(v) for v in box]
        norm = [
            max(0.0, min(1.0, x1 / w)),
            max(0.0, min(1.0, y1 / h)),
            max(0.0, min(1.0, x2 / w)),
            max(0.0, min(1.0, y2 / h)),
        ]
        area = max(0.0, norm[2] - norm[0]) * max(0.0, norm[3] - norm[1])
        grouped[name].append((score, norm, area))

    return {
        name: ObjectAggregate(
            class_name=name,
            count=len(vals),
            max_confidence=max(v[0] for v in vals),
            mean_confidence=sum(v[0] for v in vals) / len(vals),
            total_area=sum(v[2] for v in vals),
            bboxes=[v[1] for v in vals],
        )
        for name, vals in grouped.items()
    }


def _row(rec, agg: Dict[str, ObjectAggregate]) -> dict:
    return {
        "global_frame_id": int(rec.global_frame_id),
        "keyframe_id": rec.keyframe_id,
        "video_id": rec.video_id,
        "scene_id": rec.scene_id,
        "raw_frame_idx": int(rec.raw_frame_idx),
        "timestamp": float(rec.timestamp),
        "objects": {k: v.to_dict() for k, v in sorted(agg.items())},
    }


def _merge_parts(records, part_root: Path, output_jsonl: Path) -> None:
    expected_gid = 0
    tmp = Path(output_jsonl).with_suffix(Path(output_jsonl).suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        for vid in sorted({r.video_id for r in records}):
            part = part_root / f"{vid}.jsonl"
            if not part.exists():
                raise RuntimeError(f"Missing YOLO checkpoint part: {part}")
            with part.open("r", encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            rows.sort(key=lambda r: int(r["global_frame_id"]))
            for row in rows:
                gid = int(row["global_frame_id"])
                if gid != expected_gid:
                    raise RuntimeError(f"YOLO merge row identity broken: expected gid {expected_gid}, got {gid}")
                out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                expected_gid += 1
    if expected_gid != len(records):
        raise RuntimeError(f"YOLO merge incomplete: {expected_gid}/{len(records)} rows")
    tmp.replace(output_jsonl)


def run_yolo(
    manifest_path: Path,
    output_jsonl: Path,
    vocab_path: Path,
    *,
    model_name: str = DEFAULT_YOLO_MODEL,
    device: str | None = None,
    batch_size: int = 16,
    min_conf: float = 0.20,
    imgsz: int = 1280,
    resume: bool = True,
    video_catalog_path: Path | None = None,
    source_mode: str = "raw",
) -> int:
    """Run YOLO11x with per-video checkpoints.

    ``source_mode='raw'`` decodes the canonical ``raw_frame_idx`` values directly
    from the MP4 catalog and is the production/Kaggle path.  ``'images'`` uses
    local keyframe JPEGs as a convenient fallback.
    """
    from ultralytics import YOLO

    records = load_keyframes(manifest_path)
    if not records:
        raise ValueError("No keyframes in manifest")
    by_video: Dict[str, List[object]] = defaultdict(list)
    for rec in records:
        by_video[str(rec.video_id)].append(rec)
    for rows in by_video.values():
        rows.sort(key=lambda r: int(r.raw_frame_idx))

    output_jsonl = Path(output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    part_root = output_jsonl.with_suffix(".parts")
    part_root.mkdir(parents=True, exist_ok=True)
    meta_path = output_jsonl.with_suffix(".meta.json")
    checkpoint_config_path = part_root / "_config.json"
    source_mode = str(source_mode).lower()
    if source_mode not in {"raw", "images"}:
        raise ValueError("source_mode must be 'raw' or 'images'")

    catalog = {}
    catalog_sha256 = None
    if source_mode == "raw":
        if not video_catalog_path:
            raise ValueError("video_catalog_path is required for source_mode='raw'")
        video_catalog_path = Path(video_catalog_path)
        catalog = load_video_catalog(video_catalog_path)
        missing = sorted(set(by_video) - set(catalog))
        if missing:
            raise ValueError(f"Video catalog missing {len(missing)} IDs, first: {missing[:5]}")
        catalog_sha256 = file_sha256(video_catalog_path)

    checkpoint_config = {
        "schema": "v10-yolo11-canonical-v1",
        "manifest_sha256": file_sha256(Path(manifest_path)),
        "video_catalog_sha256": catalog_sha256,
        "rows": len(records),
        "model_name": str(model_name),
        "min_conf": float(min_conf),
        "imgsz": int(imgsz),
        "source_mode": source_mode,
    }
    existing_parts = list(part_root.glob("*.jsonl"))
    if checkpoint_config_path.exists():
        previous = json.loads(checkpoint_config_path.read_text(encoding="utf-8"))
        if previous != checkpoint_config and resume:
            raise RuntimeError(
                "YOLO checkpoint config/manifest changed; rerun with --no-resume "
                "or remove the objects_yolo11x.parts directory"
            )
    elif existing_parts and resume:
        raise RuntimeError(
            "YOLO checkpoint parts exist without a config fingerprint; "
            "rerun with --no-resume once to rebuild safely"
        )
    checkpoint_config_path.write_text(
        json.dumps(checkpoint_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    model = YOLO(model_name)
    new_count = 0
    bs = max(1, int(batch_size))
    vocab = set()

    for vid in sorted(by_video):
        part_path = part_root / f"{vid}.jsonl"
        if resume and part_path.exists():
            # Trust only complete parts with the expected row count.
            existing = [line for line in part_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(existing) == len(by_video[vid]):
                for line in existing:
                    row = json.loads(line)
                    vocab.update((row.get("objects") or {}).keys())
                continue

        recs = by_video[vid]
        rows_out: List[dict] = []
        if source_mode == "raw":
            frames = []
            rec_batch = []
            rec_by_raw = {int(r.raw_frame_idx): r for r in recs}
            for raw_idx, frame in decode_selected_frames(catalog[vid].video_path, [r.raw_frame_idx for r in recs]):
                frames.append(frame)
                rec_batch.append(rec_by_raw[int(raw_idx)])
                if len(frames) >= bs:
                    results = model.predict(frames, conf=float(min_conf), imgsz=int(imgsz), device=device, verbose=False)
                    for rec, result in zip(rec_batch, results):
                        agg = aggregate_yolo_result(result, min_conf=min_conf)
                        vocab.update(agg.keys())
                        rows_out.append(_row(rec, agg))
                        new_count += 1
                    frames, rec_batch = [], []
            if frames:
                results = model.predict(frames, conf=float(min_conf), imgsz=int(imgsz), device=device, verbose=False)
                for rec, result in zip(rec_batch, results):
                    agg = aggregate_yolo_result(result, min_conf=min_conf)
                    vocab.update(agg.keys())
                    rows_out.append(_row(rec, agg))
                    new_count += 1
        else:
            for a in range(0, len(recs), bs):
                batch = recs[a : a + bs]
                results = model.predict([r.image_path for r in batch], conf=float(min_conf), imgsz=int(imgsz), device=device, verbose=False)
                for rec, result in zip(batch, results):
                    agg = aggregate_yolo_result(result, min_conf=min_conf)
                    vocab.update(agg.keys())
                    rows_out.append(_row(rec, agg))
                    new_count += 1

        rows_out.sort(key=lambda r: int(r["global_frame_id"]))
        if len(rows_out) != len(recs):
            raise RuntimeError(f"YOLO incomplete for {vid}: {len(rows_out)}/{len(recs)}")
        write_jsonl_atomic(part_path, rows_out)

    _merge_parts(records, part_root, output_jsonl)
    vocab_path = Path(vocab_path)
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.write_text(json.dumps({"model": model_name, "classes": sorted(vocab)}, ensure_ascii=False, indent=2), encoding="utf-8")
    meta_path.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "min_conf": float(min_conf),
                "imgsz": int(imgsz),
                "source_mode": source_mode,
                "rows": len(records),
                "row_identity": "global_frame_id",
                "manifest_sha256": checkpoint_config["manifest_sha256"],
                "video_catalog_sha256": checkpoint_config["video_catalog_sha256"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return new_count
