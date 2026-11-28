from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image


def _flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip()
    if isinstance(value, (list, tuple)):
        return " ".join(filter(None, (_flatten_text(x) for x in value))).strip()
    return str(value).strip()


def _normalize_box(box: Any) -> List[float]:
    if box is None:
        return []
    if isinstance(box, np.ndarray):
        box = box.tolist()
    out: List[float] = []
    if isinstance(box, (list, tuple)):
        for item in box:
            if isinstance(item, (list, tuple, np.ndarray)):
                out.extend(_normalize_box(item))
            else:
                try:
                    out.append(float(item))
                except (TypeError, ValueError):
                    pass
    return out


def _find_recursive(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            found = _find_recursive(v, key)
            if found is not None:
                return found
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            found = _find_recursive(v, key)
            if found is not None:
                return found
    return None


def _as_json_dict(result: Any) -> Dict[str, Any]:
    if isinstance(result, dict):
        return result
    value = getattr(result, "json", None)
    if callable(value):
        value = value()
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            value = None
    if isinstance(value, dict):
        return value
    # PaddleX Result often behaves like Mapping but is not a plain dict.
    try:
        return dict(result)
    except Exception:
        return {}


def _preprocess_variants(image: np.ndarray) -> List[np.ndarray]:
    """Accuracy-first OCR variants; gracefully degrades without OpenCV."""
    variants = [image]
    try:
        import cv2

        h, w = image.shape[:2]
        scale = 2.0 if max(h, w) < 1800 else 1.35
        up = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        variants.append(up)

        gray = cv2.cvtColor(up, cv2.COLOR_RGB2GRAY) if up.ndim == 3 else up
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        variants.append(cv2.cvtColor(clahe, cv2.COLOR_GRAY2RGB))
    except Exception:
        pass
    return variants


@dataclass
class PaddleOCRBackend:
    """Compatibility wrapper for both PaddleOCR 2.x and 3.x local APIs.

    Defaults are accuracy-oriented for Vietnamese news/video frames. The class
    automatically uses the current ``predict`` API when available and falls
    back to the legacy ``ocr`` API.
    """

    lang: str = "vi"
    device: str | None = None
    rec_score_thresh: float = 0.25
    ocr_version: str = "PP-OCRv5"
    robust_passes: bool = True

    def __post_init__(self) -> None:
        self._ocr = None
        self._api_generation = None

    def _lazy_load(self):
        if self._ocr is not None:
            return
        try:
            from paddleocr import PaddleOCR
        except Exception as exc:
            raise RuntimeError(
                "Thiếu OCR dependencies. Cài paddleocr và một Paddle inference engine tương thích."
            ) from exc

        # PaddleOCR 3.x
        try:
            kwargs = {
                "lang": self.lang,
                "ocr_version": self.ocr_version,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": True,
                "text_rec_score_thresh": self.rec_score_thresh,
            }
            if self.device:
                kwargs["device"] = self.device
            self._ocr = PaddleOCR(**kwargs)
            if hasattr(self._ocr, "predict"):
                self._api_generation = 3
                return
        except TypeError:
            self._ocr = None

        # PaddleOCR 2.x compatibility
        legacy_kwargs = {
            "lang": self.lang,
            "use_angle_cls": True,
            "det_db_box_thresh": 0.4,
            "det_db_thresh": 0.25,
            "show_log": False,
        }
        self._ocr = PaddleOCR(**legacy_kwargs)
        self._api_generation = 2

    def _recognize_v3(self, image_array: np.ndarray) -> Tuple[List[str], List[float], List[List[float]], str]:
        results = self._ocr.predict(image_array)
        texts: List[str] = []
        scores: List[float] = []
        boxes: List[List[float]] = []
        raw_lines: List[str] = []
        for res in results or []:
            payload = _as_json_dict(res)
            rec_texts = _find_recursive(payload, "rec_texts") or []
            rec_scores = _find_recursive(payload, "rec_scores") or []
            rec_polys = _find_recursive(payload, "rec_polys")
            rec_boxes = _find_recursive(payload, "rec_boxes")
            box_source = rec_polys if rec_polys is not None else (rec_boxes if rec_boxes is not None else [])
            for i, text in enumerate(rec_texts):
                text = _flatten_text(text)
                if not text:
                    continue
                try:
                    score = float(rec_scores[i])
                except Exception:
                    score = 0.0
                if score < self.rec_score_thresh:
                    continue
                box = box_source[i] if i < len(box_source) else []
                texts.append(text)
                scores.append(score)
                boxes.append(_normalize_box(box))
                raw_lines.append(f"{text}\t{score:.4f}")
        return texts, scores, boxes, "\n".join(raw_lines)

    def _recognize_v2(self, image_array: np.ndarray) -> Tuple[List[str], List[float], List[List[float]], str]:
        result = self._ocr.ocr(image_array, cls=True)
        texts: List[str] = []
        scores: List[float] = []
        boxes: List[List[float]] = []
        raw_lines: List[str] = []
        for page in result or []:
            if not page:
                continue
            for line in page:
                if not line or len(line) < 2:
                    continue
                info = line[1]
                text = _flatten_text(info[0] if isinstance(info, (list, tuple)) and info else info)
                try:
                    score = float(info[1]) if isinstance(info, (list, tuple)) and len(info) > 1 else 0.0
                except Exception:
                    score = 0.0
                if not text or score < self.rec_score_thresh:
                    continue
                texts.append(text)
                scores.append(score)
                boxes.append(_normalize_box(line[0]))
                raw_lines.append(f"{text}\t{score:.4f}")
        return texts, scores, boxes, "\n".join(raw_lines)

    def _recognize_once(self, image_array: np.ndarray):
        self._lazy_load()
        if self._api_generation == 3:
            return self._recognize_v3(image_array)
        return self._recognize_v2(image_array)

    def recognize(self, image_array) -> Tuple[List[str], List[float], List[List[float]], str]:
        image_array = np.asarray(image_array)
        if not self.robust_passes:
            return self._recognize_once(image_array)

        merged: Dict[str, Tuple[str, float, List[float]]] = {}
        raw_all: List[str] = []
        for variant in _preprocess_variants(image_array):
            try:
                texts, scores, boxes, raw = self._recognize_once(variant)
            except Exception as exc:
                logging.warning("OCR pass failed: %s", exc)
                continue
            if raw:
                raw_all.append(raw)
            for text, score, box in zip(texts, scores, boxes):
                key = re.sub(r"[^\wÀ-ỹ]+", "", text.lower())
                if not key:
                    continue
                prev = merged.get(key)
                if prev is None or score > prev[1]:
                    merged[key] = (text, score, box)

        ordered = sorted(merged.values(), key=lambda x: x[1], reverse=True)
        return (
            [x[0] for x in ordered],
            [float(x[1]) for x in ordered],
            [x[2] for x in ordered],
            "\n--- pass ---\n".join(raw_all),
        )


def generate_ocr_all_frames(
    ordered_frames: List[Dict[str, Any]],
    output_jsonl: Path,
    *,
    collection_root: Path | None = None,
    lang: str = "vi",
    ocr_version: str = "PP-OCRv5",
    device: str | None = None,
    resume: bool = True,
) -> int:
    """Accuracy-first OCR over every keyframe, stored in a new sidecar artifact.

    Existing dataset and legacy combined caption/OCR format are untouched.
    """
    root = Path(collection_root) if collection_root is not None else Path(__file__).resolve().parents[2]
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if resume and output_jsonl.exists():
        for line in output_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(int(json.loads(line)["global_frame_id"]))
                except Exception:
                    pass
    backend = PaddleOCRBackend(lang=lang, ocr_version=ocr_version, device=device, robust_passes=True)
    count = 0
    with open(output_jsonl, "a" if resume else "w", encoding="utf-8") as out:
        for frame in ordered_frames:
            gid = int(frame["global_frame_id"])
            if gid in done:
                continue
            image_path = root / frame["frame_path"]
            image = Image.open(image_path).convert("RGB")
            texts, scores, boxes, raw = backend.recognize(np.asarray(image))
            row = {
                "global_frame_id": gid,
                "video_id": frame["video_id"],
                "frame_idx": int(frame["frame_idx"]),
                "pts_time": float(frame["pts_time"]),
                "frame_path": frame["frame_path"],
                "ocr_texts": texts,
                "ocr_scores": scores,
                "ocr_boxes": boxes,
                "raw_ocr_text": raw,
                "ocr_model": ocr_version,
                "ocr_lang": lang,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            count += 1
            if count % 500 == 0:
                logging.info(
                    "[OCR Pipeline] Progress: %d frames processed in current run (Total done: %d / %d - %.1f%%)",
                    count,
                    len(done) + count,
                    len(ordered_frames),
                    (len(done) + count) / len(ordered_frames) * 100.0,
                )
    return count
