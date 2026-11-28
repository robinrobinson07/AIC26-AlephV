from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

MODEL_TAG = "PP-OCRv5_mobile_det+VietOCR_vgg_seq2seq"


def _load_done(path: Path) -> set[int]:
    done: set[int] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if obj.get("ocr_model") == MODEL_TAG:
                    done.add(int(obj["global_frame_id"]))
            except Exception:
                continue
    return done


def _frame_abs_path(root: Path, frame_path: str) -> Path:
    candidate = Path(frame_path)
    return candidate if candidate.is_absolute() else root / candidate


def _order_quad(poly: Sequence[float]) -> np.ndarray:
    pts = np.asarray(poly, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    rect = np.zeros((4, 2), dtype=np.float32)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right
    rect[1] = pts[np.argmin(d)]  # top-right
    rect[3] = pts[np.argmax(d)]  # bottom-left
    return rect


def _crop_quad(image: Image.Image, poly: Sequence[float], min_height: int = 32) -> Image.Image | None:
    if len(poly) < 8:
        return None
    rect = _order_quad(poly[:8])
    tl, tr, br, bl = rect
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 4 or height < 4:
        return None

    arr = np.asarray(image.convert("RGB"))
    try:
        import cv2

        dst = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(arr, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
        crop = Image.fromarray(warped)
    except Exception:
        x0 = max(0, int(np.floor(rect[:, 0].min())))
        y0 = max(0, int(np.floor(rect[:, 1].min())))
        x1 = min(image.width, int(np.ceil(rect[:, 0].max())))
        y1 = min(image.height, int(np.ceil(rect[:, 1].max())))
        if x1 <= x0 or y1 <= y0:
            return None
        crop = image.crop((x0, y0, x1, y1))

    if crop.height > crop.width * 1.8:
        crop = crop.rotate(90, expand=True)
    if crop.height < min_height:
        scale = min_height / max(crop.height, 1)
        crop = crop.resize((max(8, int(crop.width * scale)), min_height), Image.Resampling.LANCZOS)
    return crop


def _center(poly: Sequence[float]) -> Tuple[float, float]:
    pts = np.asarray(poly[:8], dtype=float).reshape(4, 2)
    return float(pts[:, 0].mean()), float(pts[:, 1].mean())


def _sort_indices(polys: Sequence[Sequence[float]]) -> List[int]:
    if not polys:
        return []
    centers = [_center(p) for p in polys]
    heights = []
    for p in polys:
        pts = np.asarray(p[:8], dtype=float).reshape(4, 2)
        heights.append(max(1.0, float(pts[:, 1].max() - pts[:, 1].min())))
    median_h = float(np.median(heights)) if heights else 32.0
    band = max(12.0, median_h * 0.7)
    return sorted(range(len(polys)), key=lambda i: (round(centers[i][1] / band), centers[i][0]))


def _prob_to_float(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (float, int, np.number)):
        return float(value)
    try:
        arr = np.asarray(value, dtype=float)
        if arr.size:
            return float(np.nanmean(arr))
    except Exception:
        pass
    return 0.0


def _clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text or ""))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _useful_text(text: str, score: float, min_score: float) -> bool:
    if not text or score < min_score:
        return False
    if len(text) == 1 and not text.isdigit():
        return False
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return False
    alnum = sum(c.isalnum() for c in chars)
    if alnum / len(chars) < 0.45:
        return False
    return True


def _build_predictor(device: str, config_name: str = "vgg_seq2seq"):
    try:
        import torch
        from vietocr.tool.config import Cfg
        from vietocr.tool.predictor import Predictor
    except Exception as exc:
        raise RuntimeError(
            "VietOCR dependencies missing. In the recognition Python environment run: "
            "python -m pip install vietocr. PyTorch must also be installed. Original error: " + repr(exc)
        ) from exc

    resolved = device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA requested for VietOCR but torch.cuda.is_available() is False; falling back to CPU")
        resolved = "cpu"

    config = Cfg.load_config_from_name(config_name)
    config["device"] = resolved
    config["predictor"]["beamsearch"] = False
    # Predictor downloads the official pretrained weights automatically from the
    # config URL. Do not initialize ImageNet-pretrained CNN weights separately.
    if "cnn" in config and isinstance(config["cnn"], dict):
        config["cnn"]["pretrained"] = False
    predictor = Predictor(config)
    return predictor, resolved


def _flush_buffer(
    predictor: Any,
    buffer: List[Dict[str, Any]],
    out,
    *,
    min_rec_score: float,
) -> int:
    if not buffer:
        return 0
    crops: List[Image.Image] = []
    owners: List[Tuple[int, int]] = []
    for frame_i, item in enumerate(buffer):
        for crop_i, crop in enumerate(item["crops"]):
            crops.append(crop)
            owners.append((frame_i, crop_i))

    preds: List[str] = []
    probs: List[Any] = []
    if crops:
        preds, probs = predictor.predict_batch(crops, return_prob=True)

    per_frame: List[List[Tuple[str, float, List[float], float]]] = [[] for _ in buffer]
    for pred, prob, (frame_i, crop_i) in zip(preds, probs, owners):
        text = _clean_text(pred)
        score = _prob_to_float(prob)
        det_score = float(buffer[frame_i]["det_scores"][crop_i])
        if not _useful_text(text, score, min_rec_score):
            continue
        per_frame[frame_i].append((text, score, buffer[frame_i]["polys"][crop_i], det_score))

    written = 0
    for frame_i, item in enumerate(buffer):
        entries = per_frame[frame_i]
        # Deduplicate near-identical repeated boxes within a single frame.
        dedup: Dict[str, Tuple[str, float, List[float], float]] = {}
        for text, score, box, det_score in entries:
            key = re.sub(r"[^0-9A-Za-zÀ-ỹ]+", "", text.casefold())
            if not key:
                continue
            prev = dedup.get(key)
            joint = 0.75 * score + 0.25 * det_score
            if prev is None or joint > (0.75 * prev[1] + 0.25 * prev[3]):
                dedup[key] = (text, score, box, det_score)

        ordered = list(dedup.values())
        raw_lines = [f"{t}\trec={s:.4f}\tdet={d:.4f}" for t, s, _b, d in ordered]
        row = {
            "global_frame_id": int(item["global_frame_id"]),
            "video_id": item["video_id"],
            "frame_idx": int(item["frame_idx"]),
            "pts_time": float(item["pts_time"]),
            "frame_path": item["frame_path"],
            "ocr_texts": [x[0] for x in ordered],
            "ocr_scores": [float(x[1]) for x in ordered],
            "ocr_boxes": [x[2] for x in ordered],
            "ocr_det_scores": [float(x[3]) for x in ordered],
            "raw_ocr_text": "\n".join(raw_lines),
            "ocr_model": MODEL_TAG,
            "ocr_lang": "vi",
            "ocr_detector": "PP-OCRv5_mobile_det",
            "ocr_recognizer": "VietOCR_vgg_seq2seq",
        }
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        written += 1
    out.flush()
    return written


def run_recognition(
    root: Path,
    detections: Path,
    output: Path,
    *,
    device: str = "cuda",
    config_name: str = "vgg_seq2seq",
    frame_batch: int = 16,
    min_rec_score: float = 0.25,
    start_index: int = 0,
    limit: int = 0,
    resume: bool = True,
) -> int:
    predictor, resolved_device = _build_predictor(device, config_name=config_name)
    done = _load_done(output) if resume else set()
    output.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    with detections.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            rows.append(row)
    if start_index > 0:
        rows = rows[start_index:]
    if limit and limit > 0:
        rows = rows[:limit]
    pending = [r for r in rows if int(r["global_frame_id"]) not in done]

    logging.info(
        "[VIETOCR REC] model=%s device=%s rows=%d pending=%d frame_batch=%d",
        config_name,
        resolved_device,
        len(rows),
        len(pending),
        frame_batch,
    )
    if not pending:
        return 0

    mode = "a" if resume and output.exists() else "w"
    processed = 0
    t0 = time.perf_counter()
    buffer: List[Dict[str, Any]] = []

    with output.open(mode, encoding="utf-8") as out:
        for row in pending:
            image_path = _frame_abs_path(root, str(row["frame_path"]))
            try:
                image = Image.open(image_path).convert("RGB")
            except Exception as exc:
                logging.warning("[VIETOCR REC] failed to open %s: %s", image_path, exc)
                continue

            polys = row.get("dt_polys") or []
            det_scores = row.get("dt_scores") or []
            order = _sort_indices(polys)
            sorted_polys: List[List[float]] = []
            sorted_scores: List[float] = []
            crops: List[Image.Image] = []
            for idx in order:
                if idx >= len(polys):
                    continue
                crop = _crop_quad(image, polys[idx])
                if crop is None:
                    continue
                sorted_polys.append(polys[idx])
                sorted_scores.append(float(det_scores[idx]) if idx < len(det_scores) else 0.0)
                crops.append(crop)

            buffer.append(
                {
                    "global_frame_id": int(row["global_frame_id"]),
                    "video_id": row["video_id"],
                    "frame_idx": int(row["frame_idx"]),
                    "pts_time": float(row["pts_time"]),
                    "frame_path": row["frame_path"],
                    "polys": sorted_polys,
                    "det_scores": sorted_scores,
                    "crops": crops,
                }
            )
            if len(buffer) >= frame_batch:
                processed += _flush_buffer(predictor, buffer, out, min_rec_score=min_rec_score)
                buffer.clear()
                if processed % 250 < frame_batch:
                    elapsed = max(time.perf_counter() - t0, 1e-9)
                    fps = processed / elapsed
                    remaining = (len(pending) - processed) / max(fps, 1e-9)
                    logging.info(
                        "[VIETOCR REC] %d/%d (%.1f%%) | %.2f frames/s | ETA %.1f min",
                        processed,
                        len(pending),
                        100.0 * processed / len(pending),
                        fps,
                        remaining / 60.0,
                    )

        if buffer:
            processed += _flush_buffer(predictor, buffer, out, min_rec_score=min_rec_score)
            buffer.clear()

    elapsed = max(time.perf_counter() - t0, 1e-9)
    logging.info("[VIETOCR REC] done: %d frames in %.1f min (%.2f frames/s)", processed, elapsed / 60.0, processed / elapsed)
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Vietnamese VietOCR recognition over cached text boxes")
    parser.add_argument("--root", type=Path, default=project_root)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config-name", default="vgg_seq2seq")
    parser.add_argument("--frame-batch", type=int, default=16)
    parser.add_argument("--min-rec-score", type=float, default=0.25)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    run_recognition(
        args.root.resolve(),
        args.detections.resolve(),
        args.output.resolve(),
        device=args.device,
        config_name=args.config_name,
        frame_batch=args.frame_batch,
        min_rec_score=args.min_rec_score,
        start_index=args.start_index,
        limit=args.limit,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
