from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Optional

from data_processing.video.keyframes import load_keyframes
from source.pipeline.schema import write_jsonl


def normalize_caption(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


class Florence2LocalBackend:
    """Correct Florence-2 caption wrapper using model post-processing."""

    def __init__(
        self,
        model_name: str = "microsoft/Florence-2-base-ft",
        device: Optional[str] = None,
        max_new_tokens: int = 128,
        num_beams: int = 3,
    ):
        self.model_name = model_name
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams
        self._processor = None
        self._model = None

    def _lazy_load(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor
        except Exception as exc:
            raise RuntimeError("Caption cần torch + transformers.") from exc

        self._torch = torch
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Accept "gpu" as a convenience alias, matching the OCR CLI vocabulary.
        if self.device == "gpu":
            self.device = "cuda"
        self._dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
        self._processor = AutoProcessor.from_pretrained(self.model_name, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            torch_dtype=self._dtype,
        ).to(self.device)
        self._model.eval()

    def generate(self, image, task: str) -> str:
        self._lazy_load()
        inputs = self._processor(text=task, images=image, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.device)
        pixel_values = inputs["pixel_values"].to(self.device, dtype=self._dtype)
        with self._torch.inference_mode():
            ids = self._model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                max_new_tokens=self.max_new_tokens,
                num_beams=self.num_beams,
                do_sample=False,
            )
        decoded = self._processor.batch_decode(ids, skip_special_tokens=False)[0]
        parsed = self._processor.post_process_generation(
            decoded,
            task=task,
            image_size=(image.width, image.height),
        )
        if isinstance(parsed, dict):
            value = parsed.get(task, parsed)
            if isinstance(value, str):
                return normalize_caption(value)
            return normalize_caption(json.dumps(value, ensure_ascii=False))
        return normalize_caption(str(parsed))

    def caption_short(self, image) -> str:
        return self.generate(image, "<CAPTION>")

    def caption_long(self, image) -> str:
        return self.generate(image, "<DETAILED_CAPTION>")


def run_captions(
    manifest_path: Path,
    output_path: Path,
    *,
    model_name: str = "microsoft/Florence-2-base-ft",
    device: str | None = None,
    detailed: bool = True,
    resume: bool = True,
) -> int:
    """Generate one compact + optional detailed caption per keyframe."""
    from PIL import Image


    records = load_keyframes(manifest_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, dict] = {}
    if resume and output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing[str(row.get("keyframe_id", ""))] = row
    backend = Florence2LocalBackend(model_name=model_name, device=device)
    rows = dict(existing)
    new = 0
    for rec in records:
        if rec.keyframe_id in rows:
            continue
        with Image.open(rec.image_path) as im:
            image = im.convert("RGB")
            short = backend.caption_short(image)
            long = backend.caption_long(image) if detailed else ""
        rows[rec.keyframe_id] = {
            "global_frame_id": rec.global_frame_id,
            "keyframe_id": rec.keyframe_id,
            "video_id": rec.video_id,
            "scene_id": rec.scene_id,
            "raw_frame_idx": rec.raw_frame_idx,
            "timestamp": rec.timestamp,
            "caption_short": short,
            "caption_long": long,
            "text": " ".join(x for x in (short, long) if x).strip(),
            "caption_model": model_name,
        }
        new += 1
        if new % 25 == 0:
            write_jsonl(output_path, (rows[r.keyframe_id] for r in records if r.keyframe_id in rows))
    write_jsonl(output_path, (rows[r.keyframe_id] for r in records if r.keyframe_id in rows))
    return new
