from __future__ import annotations

import json
from pathlib import Path
from typing import List

from data_processing.text import normalize_text
from data_processing.video.frames import load_video_catalog
from source.pipeline.schema import write_jsonl, write_jsonl_atomic


def run_asr(
    video_catalog_path: Path,
    output_path: Path,
    *,
    model_name: str = "large-v3",
    device: str = "cuda",
    compute_type: str = "float16",
    language: str | None = "vi",
    beam_size: int = 5,
    vad_filter: bool = True,
    resume: bool = True,
) -> int:
    """Transcribe raw videos into timestamped ASR segments.

    Uses faster-whisper lazily so the rest of the pipeline does not depend on CTranslate2.
    Checkpoints are per-video JSONL files and are merged only after every video
    has a committed part.
    """
    from faster_whisper import WhisperModel

    catalog = load_video_catalog(video_catalog_path)
    if not catalog:
        raise ValueError("Empty video catalog")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    part_root = output_path.with_suffix(".parts")
    part_root.mkdir(parents=True, exist_ok=True)
    config_path = part_root / "_config.json"
    config = {
        "model_name": str(model_name),
        "device": str(device),
        "compute_type": str(compute_type),
        "language": language,
        "beam_size": int(beam_size),
        "vad_filter": bool(vad_filter),
        "videos": len(catalog),
    }
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old != config and resume:
            raise RuntimeError("ASR checkpoint config changed; rerun with --no-resume or remove the .parts directory")
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    new_segments = 0
    for vid in sorted(catalog):
        part = part_root / f"{vid}.jsonl"
        if resume and part.exists():
            continue
        video = catalog[vid]
        segments, info = model.transcribe(
            video.video_path,
            language=language,
            beam_size=max(1, int(beam_size)),
            vad_filter=bool(vad_filter),
        )
        rows = []
        for segment_id, seg in enumerate(segments):
            text = str(seg.text or "").strip()
            if not text:
                continue
            start, end = float(seg.start), float(seg.end)
            rows.append({
                "video_id": vid,
                "segment_id": int(segment_id),
                "start_time": start,
                "end_time": end,
                "mid_time": (start + end) / 2.0,
                "text": text,
                "normalized_text": normalize_text(text),
                "language": str(getattr(info, "language", language or "") or ""),
                "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
                "source": "faster-whisper",
                "model": model_name,
            })
        write_jsonl_atomic(part, rows)
        new_segments += len(rows)

    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as out:
        for vid in sorted(catalog):
            part = part_root / f"{vid}.jsonl"
            if not part.exists():
                raise RuntimeError(f"Missing ASR checkpoint part: {part}")
            for line in part.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out.write(line + "\n")
    tmp.replace(output_path)
    return new_segments


def import_timestamped_transcripts(input_path: Path, output_path: Path) -> int:
    """Reuse ASR because transcript timestamps are tied to raw-video time."""
    rows = []
    with Path(input_path).open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            text = str(row.get("text", "")).strip()
            if not row.get("video_id") or not text:
                continue
            start = float(row.get("start_time", 0.0) or 0.0)
            end = float(row.get("end_time", start) or start)
            rows.append({
                **row,
                "video_id": str(row["video_id"]),
                "start_time": start,
                "end_time": end,
                "mid_time": float(row.get("mid_time", (start + end) / 2.0)),
                "text": text,
                "normalized_text": normalize_text(row.get("normalized_text", text)),
            })
    rows.sort(key=lambda r: (str(r["video_id"]), float(r["start_time"]), int(r.get("segment_id", 0) or 0)))
    write_jsonl(output_path, rows)
    return len(rows)
