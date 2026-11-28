from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple


@dataclass
class YOLOEResult:
    score: float
    detail: Dict[str, Any]


class YOLOECandidateVerifier:
    """Lazy text-prompt YOLOE verifier over a tiny final candidate set."""

    def __init__(self, *, model_name: str | None = None, device: str | None = None,
                 imgsz: int | None = None, conf: float | None = None):
        self.model_name = str(model_name or os.environ.get("AIC_YOLOE_MODEL", "yoloe-11s-seg.pt")).strip()
        self.device = str(device or os.environ.get("AIC_YOLOE_DEVICE", "auto")).strip()
        self.imgsz = int(imgsz or os.environ.get("AIC_YOLOE_IMGSZ", "512"))
        self.conf = float(conf or os.environ.get("AIC_YOLOE_CONF", "0.15"))
        self._model = None
        self._classes: Tuple[str, ...] = ()
        self._lock = threading.Lock()
        self.last_error = ""

    @staticmethod
    def enabled() -> bool:
        raw = str(os.environ.get("AIC_YOLOE_ENABLED", "1")).strip().lower()
        return raw not in {"0", "false", "no", "off", "disabled"}

    def _resolve_device(self):
        if self.device != "auto":
            return self.device
        try:
            import torch
            return 0 if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _ensure(self, classes: Sequence[str]):
        classes = tuple(str(x).strip() for x in classes if str(x).strip())
        if not classes:
            raise ValueError("YOLOE needs at least one class")
        with self._lock:
            if self._model is None:
                from ultralytics import YOLOE
                self._model = YOLOE(self.model_name)
            if classes != self._classes:
                self._model.set_classes(list(classes))
                self._classes = classes
        return self._model, classes

    def score_paths(self, frame_paths: Sequence[str], classes: Sequence[str]) -> List[YOLOEResult]:
        if not frame_paths:
            return []
        model, classes = self._ensure(classes)
        device = self._resolve_device()
        try:
            results = model.predict(
                list(frame_paths), conf=float(self.conf), imgsz=int(self.imgsz),
                device=device, max_det=80, verbose=False,
            )
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            raise
        out: List[YOLOEResult] = []
        for result in results:
            best = {name: 0.0 for name in classes}
            counts = {name: 0 for name in classes}
            boxes = getattr(result, "boxes", None)
            names = getattr(result, "names", {}) or {}
            detections = []
            if boxes is not None and getattr(boxes, "cls", None) is not None:
                cls_values = boxes.cls.detach().cpu().tolist()
                conf_values = boxes.conf.detach().cpu().tolist()
                xyxy_values = (
                    boxes.xyxy.detach().cpu().tolist()
                    if getattr(boxes, "xyxy", None) is not None
                    else [[0, 0, 0, 0] for _ in cls_values]
                )
                for cls_id, conf, xyxy in zip(
                    cls_values,
                    conf_values,
                    xyxy_values,
                ):
                    name = str(
                        names.get(
                            int(cls_id),
                            int(cls_id),
                        )
                    )
                    if name not in best:
                        continue
                    score = float(conf)
                    best[name] = max(
                        best[name],
                        score,
                    )
                    counts[name] += 1
                    detections.append({
                        "class_name": name,
                        "confidence": score,
                        "xyxy": [
                            float(v)
                            for v in xyxy
                        ],
                    })
            present = [v for v in best.values() if v >= self.conf]
            coverage = len(present) / max(len(classes), 1)
            mean_conf = sum(present) / len(present) if present else 0.0
            score = 0.72 * coverage + 0.28 * mean_conf
            out.append(YOLOEResult(
                score=float(max(0.0, min(1.0, score))),
                detail={
                    "classes": list(classes), "best_confidence": best, "counts": counts,
                    "coverage": float(coverage), "mean_present_confidence": float(mean_conf),
                    "model": self.model_name, "device": str(device),
                    "detections": detections,
                },
            ))
        return out
