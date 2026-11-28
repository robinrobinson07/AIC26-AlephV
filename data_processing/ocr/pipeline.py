from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from data_processing.text import normalize_text
from data_processing.video.keyframes import load_keyframes
from source.pipeline.schema import write_jsonl


MODEL_TAG = "PP-OCRv5_mobile_det+VietOCR_vgg_seq2seq"
DETECTOR_TAG = "PP-OCRv5_mobile_det"


def _resolve_python(value: str | Path | None, fallback: str) -> str:
    if value is None or str(value).strip() == "":
        return fallback
    return str(value)


def _existing_models(path: Path, key: str) -> set[str]:
    values: set[str] = set()
    if not path.exists():
        return values
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                value = json.loads(line).get(key)
            except Exception:
                continue
            if value:
                values.add(str(value))
            if len(values) > 4:
                break
    return values


def _backup_if_incompatible(path: Path, *, key: str, expected: str) -> Path | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    models = _existing_models(path, key)
    if models == {expected}:
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.stem}.backup_{stamp}{path.suffix}")
    shutil.move(str(path), str(backup))
    logging.warning(
        "Existing %s uses incompatible/unknown %s=%s. Backed up to %s and starting a clean artifact.",
        path,
        key,
        sorted(models) if models else "unknown",
        backup,
    )
    return backup


def _run(cmd: list[str], *, root: Path) -> None:
    logging.info("[VIETOCR HYBRID] exec: %s", subprocess.list2cmdline(cmd))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2]) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(cmd, cwd=str(root), env=env, check=True)


def run_vietocr_hybrid(
    root: Path,
    *,
    output_jsonl: Path,
    detection_jsonl: Path,
    detector_python: str | Path | None = None,
    recognizer_python: str | Path | None = None,
    det_device: str = "gpu",
    rec_device: str = "cuda",
    det_model: str = DETECTOR_TAG,
    det_batch_size: int = 8,
    det_limit_side_len: int = 1600,
    min_det_score: float = 0.35,
    rec_frame_batch: int = 16,
    min_rec_score: float = 0.25,
    start_index: int = 0,
    limit: int = 0,
    manifest_path: Path | None = None,
    resume: bool = True,
) -> None:
    root = root.resolve()
    output_jsonl = output_jsonl.resolve()
    detection_jsonl = detection_jsonl.resolve()
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    detection_jsonl.parent.mkdir(parents=True, exist_ok=True)

    if resume:
        _backup_if_incompatible(output_jsonl, key="ocr_model", expected=MODEL_TAG)
        _backup_if_incompatible(detection_jsonl, key="detector_model", expected=det_model)

    auto_det = root / ".venv-ocr" / "Scripts" / "python.exe"
    det_py = _resolve_python(detector_python, str(auto_det if auto_det.exists() else sys.executable))
    rec_py = _resolve_python(recognizer_python, sys.executable)

    det_cmd = [
        det_py,
        "-m",
        "data_processing.ocr.detector",
        "--root",
        str(root),
        "--output",
        str(detection_jsonl),
        "--model-name",
        det_model,
        "--device",
        det_device,
        "--batch-size",
        str(det_batch_size),
        "--limit-side-len",
        str(det_limit_side_len),
        "--min-det-score",
        str(min_det_score),
        "--start-index",
        str(start_index),
        "--limit",
        str(limit),
        "--skip-jsonl",
        str(output_jsonl),
    ]
    if manifest_path is not None:
        det_cmd.extend(["--manifest", str(Path(manifest_path).resolve())])
    if not resume:
        det_cmd.append("--no-resume")
    _run(det_cmd, root=root)

    rec_cmd = [
        rec_py,
        "-m",
        "data_processing.ocr.recognizer",
        "--root",
        str(root),
        "--detections",
        str(detection_jsonl),
        "--output",
        str(output_jsonl),
        "--device",
        rec_device,
        "--config-name",
        "vgg_seq2seq",
        "--frame-batch",
        str(rec_frame_batch),
        "--min-rec-score",
        str(min_rec_score),
        "--start-index",
        str(start_index),
        "--limit",
        str(limit),
    ]
    if not resume:
        rec_cmd.append("--no-resume")
    _run(rec_cmd, root=root)


def _extract_ocr_payload(row: Dict[str, Any]) -> tuple[str, List[Any], float | None]:
    raw_text = row.get("text", row.get("ocr_text", row.get("combined_text", "")))
    detections = row.get("detections") or row.get("items") or []
    texts = row.get("ocr_texts")
    if not raw_text and isinstance(texts, list):
        raw_text = "\n".join(str(x) for x in texts if str(x).strip())
    if not raw_text and isinstance(detections, list):
        raw_text = "\n".join(
            str(x.get("text", "")).strip()
            for x in detections
            if isinstance(x, dict) and str(x.get("text", "")).strip()
        )
    bboxes = []
    confs = []
    if isinstance(detections, list):
        for det in detections:
            if not isinstance(det, dict):
                continue
            box = det.get("bbox", det.get("box", det.get("points")))
            if box is not None:
                bboxes.append(box)
            for key in ("confidence", "conf", "score"):
                if det.get(key) is not None:
                    try:
                        confs.append(float(det[key]))
                    except Exception:
                        pass
                    break
    conf = row.get("confidence", row.get("conf", row.get("score")))
    try:
        conf = float(conf) if conf is not None else None
    except Exception:
        conf = None
    if conf is None and confs:
        conf = float(sum(confs) / len(confs))
    return str(raw_text or "").strip(), bboxes, conf


def normalize_ocr_rows(input_jsonl: Path, manifest_path: Path, output_path: Path) -> int:
    """Normalize heterogeneous legacy OCR to canonical keyframe identity."""
    frames = load_keyframes(manifest_path)
    by_gid = {r.global_frame_id: r for r in frames}
    by_key = {r.keyframe_id: r for r in frames}
    by_path = {str(Path(r.image_path).resolve()): r for r in frames}
    out = []
    with Path(input_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rec = None
            if row.get("keyframe_id") is not None:
                rec = by_key.get(str(row["keyframe_id"]))
            if rec is None and row.get("global_frame_id") is not None:
                try:
                    rec = by_gid.get(int(row["global_frame_id"]))
                except Exception:
                    pass
            if rec is None and row.get("frame_path"):
                rec = by_path.get(str(Path(row["frame_path"]).resolve()))
            if rec is None:
                continue
            text, bboxes, confidence = _extract_ocr_payload(row)
            out.append({
                "global_frame_id": int(rec.global_frame_id),
                "keyframe_id": rec.keyframe_id,
                "video_id": rec.video_id,
                "scene_id": rec.scene_id,
                "raw_frame_idx": int(rec.raw_frame_idx),
                "timestamp": float(rec.timestamp),
                "text": text,
                "normalized_text": normalize_text(text),
                "confidence": confidence,
                "bboxes": bboxes,
                "source": row.get("source", "ocr"),
            })
    out.sort(key=lambda r: int(r["global_frame_id"]))
    write_jsonl(output_path, out)
    return len(out)


def run_ocr(
    root: Path,
    manifest_path: Path,
    output_path: Path,
    detection_path: Path,
    *,
    det_python: str | Path | None = None,
    rec_python: str | Path | None = None,
    det_device: str = "gpu",
    rec_device: str = "cuda",
    det_batch_size: int = 8,
    rec_frame_batch: int = 16,
    resume: bool = True,
) -> None:
    raw_output = Path(output_path).with_name("ocr_vietocr_raw.jsonl")
    run_vietocr_hybrid(
        Path(root),
        output_jsonl=raw_output,
        detection_jsonl=Path(detection_path),
        detector_python=det_python,
        recognizer_python=rec_python,
        det_device=det_device,
        rec_device=rec_device,
        det_batch_size=det_batch_size,
        rec_frame_batch=rec_frame_batch,
        manifest_path=Path(manifest_path),
        resume=resume,
    )
    normalize_ocr_rows(raw_output, manifest_path, output_path)
