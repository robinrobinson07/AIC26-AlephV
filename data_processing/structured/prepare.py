from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from data_processing.ocr.paddle import generate_ocr_all_frames
from data_processing.ocr.pipeline import run_vietocr_hybrid
from data_processing.structured.captions import build_caption_ocr_worklist, generate_caption_ocr_artifacts
from data_processing.structured.features import process_clip_features, process_objects
from data_processing.structured.frames import build_frames_db, build_scene_manifest, get_ordered_frame_list
from data_processing.structured.transcripts import ingest_transcripts, write_transcripts_sqlite

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def _require_file(path: Path, purpose: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {purpose}: {path}\n"
            "Run the core preprocess once before using enrichment-only mode."
        )


def run_ocr_only(
    root: Path,
    *,
    ocr_device: str | None = None,
    ocr_backend: str = "vietocr",
    det_python: str | Path | None = None,
    rec_python: str | Path | None = None,
    rec_device: str | None = None,
    det_batch_size: int = 8,
    det_limit_side_len: int = 1600,
    rec_frame_batch: int = 16,
    min_det_score: float = 0.35,
    min_rec_score: float = 0.25,
    start_index: int = 0,
    limit: int = 0,
    benchmark: int = 0,
) -> None:
    """Run OCR only without rebuilding CLIP/objects/scenes/ASR.

    Default backend is the fast Vietnamese hybrid:
    PP-OCRv5_mobile_det (Paddle subprocess) -> VietOCR vgg_seq2seq
    (PyTorch subprocess). The two runtimes are intentionally isolated.
    """
    data_dir = root / "data"
    processed = data_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    backend = (ocr_backend or "vietocr").strip().lower()
    if benchmark and benchmark > 0:
        limit = int(benchmark)
        output_path = processed / f"ocr_benchmark_vietocr_{limit}.jsonl"
        detection_path = processed / f"ocr_detections_mobile_benchmark_{limit}.jsonl"
        # Benchmarks should be reproducible and must not touch the production OCR artifact.
        for path in (output_path, detection_path):
            if path.exists():
                path.unlink()
        resume = False
        logging.info("[OCR BENCHMARK] %d frames -> %s", limit, output_path)
    else:
        output_path = processed / "ocr_generated.jsonl"
        detection_path = processed / "ocr_detections_mobile.jsonl"
        resume = True

    if backend in {"vietocr", "hybrid", "vietocr-fast"}:
        det_device = ocr_device or "gpu"
        if rec_device is None:
            rec_device = "cuda" if str(det_device).lower().startswith(("gpu", "cuda")) else "cpu"
        logging.info(
            "[OCR ONLY] Vietnamese hybrid: PP-OCRv5_mobile_det -> VietOCR vgg_seq2seq; "
            "core preprocessing is NOT rebuilt"
        )
        run_vietocr_hybrid(
            root,
            output_jsonl=output_path,
            detection_jsonl=detection_path,
            detector_python=det_python,
            recognizer_python=rec_python,
            det_device=det_device,
            rec_device=rec_device,
            det_batch_size=det_batch_size,
            det_limit_side_len=det_limit_side_len,
            min_det_score=min_det_score,
            rec_frame_batch=rec_frame_batch,
            min_rec_score=min_rec_score,
            start_index=start_index,
            limit=limit,
            resume=resume,
        )
        logging.info("[OCR ONLY] Complete -> %s", output_path)
        return

    if backend != "paddle":
        raise ValueError(f"Unknown OCR backend: {ocr_backend!r}; choose vietocr or paddle")

    logging.info("[OCR ONLY] Legacy PaddleOCR backend; core preprocessing is NOT rebuilt")
    frames = get_ordered_frame_list(data_dir)
    if start_index > 0:
        frames = frames[start_index:]
    if limit and limit > 0:
        frames = frames[:limit]
    logging.info("[OCR ONLY] %d keyframes selected", len(frames))
    created = generate_ocr_all_frames(
        frames,
        output_path,
        collection_root=root,
        lang="vi",
        device=ocr_device,
        resume=resume,
    )
    logging.info("[OCR ONLY] Complete: %d new rows -> %s", created, output_path)


def run_caption_only(
    root: Path,
    *,
    caption_device: str | None = None,
    caption_model: str = "microsoft/Florence-2-base-ft",
    generate_long: bool = True,
    reuse_ocr: bool = True,
) -> None:
    """Caption scene representatives only; never rebuild CLIP/scenes/ASR.

    When ``reuse_ocr`` is enabled, OCR for each representative is joined from
    ``ocr_generated.jsonl`` by ``global_frame_id``. Missing OCR stays empty;
    PaddleOCR is not run from this mode.
    """
    processed = root / "data" / "processed"
    worklist = processed / "caption_ocr_worklist.jsonl"
    _require_file(worklist, "caption worklist")

    ocr_sidecar = processed / "ocr_generated.jsonl"
    if reuse_ocr and not ocr_sidecar.exists():
        logging.warning(
            "[CAPTION ONLY] OCR sidecar not found: %s. Captions will still run, "
            "but OCR fields will be empty. Run --only-ocr first for complete combined artifacts.",
            ocr_sidecar,
        )

    logging.info("[CAPTION ONLY] Core preprocessing is NOT rebuilt")
    logging.info(
        "[CAPTION ONLY] OCR reuse: %s",
        str(ocr_sidecar) if reuse_ocr and ocr_sidecar.exists() else "disabled/unavailable",
    )
    generate_caption_ocr_artifacts(
        worklist,
        processed / "caption_ocr_generated.jsonl",
        collection_root=root,
        model_name=caption_model,
        ocr_priority_only=False,
        ocr_lang="vi",
        resume=True,
        generate_long=generate_long,
        ocr_lookup_path=ocr_sidecar if reuse_ocr else None,
        run_ocr_if_missing=False,
        caption_device=caption_device,
    )
    logging.info(
        "[CAPTION ONLY] Complete -> %s",
        processed / "caption_ocr_generated.jsonl",
    )


def run_enrichment_only(
    root: Path,
    *,
    ocr_device: str | None = None,
    ocr_backend: str = "vietocr",
    det_python: str | Path | None = None,
    rec_python: str | Path | None = None,
    rec_device: str | None = None,
    det_batch_size: int = 8,
    det_limit_side_len: int = 1600,
    rec_frame_batch: int = 16,
    min_det_score: float = 0.35,
    min_rec_score: float = 0.25,
    caption_device: str | None = None,
    caption_model: str = "microsoft/Florence-2-base-ft",
    generate_long: bool = True,
) -> None:
    """Run OCR then captions only, reusing OCR for caption representatives."""
    logging.info("[ENRICHMENT ONLY] OCR -> caption. No CLIP/object/scene/ASR rebuild.")
    run_ocr_only(
        root,
        ocr_device=ocr_device,
        ocr_backend=ocr_backend,
        det_python=det_python,
        rec_python=rec_python,
        rec_device=rec_device,
        det_batch_size=det_batch_size,
        det_limit_side_len=det_limit_side_len,
        rec_frame_batch=rec_frame_batch,
        min_det_score=min_det_score,
        min_rec_score=min_rec_score,
    )
    run_caption_only(
        root,
        caption_device=caption_device,
        caption_model=caption_model,
        generate_long=generate_long,
        reuse_ocr=True,
    )
    logging.info("[ENRICHMENT ONLY] Complete")


def run_preprocess(
    root: Path,
    *,
    with_ocr: bool = False,
    with_caption: bool = False,
    transcript_roots: list[Path] | None = None,
    ocr_device: str | None = None,
    caption_device: str | None = None,
    caption_model: str = "microsoft/Florence-2-base-ft",
    generate_long: bool = True,
) -> None:
    data_dir = root / "data"
    processed = data_dir / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    logging.info("[1/6] Frame indexing + strict mapping validation")
    frames = get_ordered_frame_list(data_dir)
    build_frames_db(frames, processed / "frames_info.db")

    logging.info("[2/6] CLIP merge + float32 + L2 normalization")
    matrix = process_clip_features(frames, data_dir, processed / "clip_master.npy")

    logging.info("[3/6] Object processing (legacy output preserved)")
    process_objects(frames, data_dir, processed / "objects_master.json", processed / "openimages_v4_vocab.json")

    logging.info("[4/6] CLIP-based scene grouping")
    build_scene_manifest(
        frames,
        matrix,
        processed / "scenes.jsonl",
        processed / "frame_to_scene.json",
    )

    logging.info("[5/6] Transcript ingestion")
    transcripts = ingest_transcripts(data_dir, processed / "transcript_segments.jsonl", extra_roots=transcript_roots)
    write_transcripts_sqlite(transcripts, processed / "transcripts.db")

    logging.info("[6/6] Caption worklist built from CLIP scenes")
    build_caption_ocr_worklist(
        frames,
        processed / "objects_master.json",
        processed / "caption_ocr_worklist.jsonl",
        scene_manifest_path=processed / "scenes.jsonl",
        clip_matrix_path=processed / "clip_master.npy",
    )

    if with_ocr:
        logging.info("[OCR] Accuracy-first OCR on ALL keyframes; resume enabled")
        generate_ocr_all_frames(
            frames,
            processed / "ocr_generated.jsonl",
            collection_root=root,
            lang="vi",
            device=ocr_device,
            resume=True,
        )

    if with_caption:
        logging.info("[CAPTION] Florence-2 captions on scene representatives; resume enabled")
        # Reuse the standalone OCR sidecar whenever available. If --with-ocr is
        # also enabled, this avoids OCRing the scene representatives twice.
        ocr_sidecar = processed / "ocr_generated.jsonl"
        generate_caption_ocr_artifacts(
            processed / "caption_ocr_worklist.jsonl",
            processed / "caption_ocr_generated.jsonl",
            collection_root=root,
            model_name=caption_model,
            ocr_priority_only=False,
            ocr_lang="vi",
            resume=True,
            generate_long=generate_long,
            ocr_lookup_path=ocr_sidecar if ocr_sidecar.exists() else None,
            # Preserve legacy behavior for --with-caption alone: if no sidecar
            # OCR exists, OCR the representative frame as part of the combined pass.
            run_ocr_if_missing=True,
            caption_device=caption_device,
        )

    logging.info("Preprocess complete: %d frames, %d transcript segments", len(frames), len(transcripts))


def main():
    parser = argparse.ArgumentParser(description="AIC 2026 preprocessing/enrichment pipeline")
    parser.add_argument("--root", type=Path, default=project_root)

    parser.add_argument("--with-ocr", action="store_true", help="Full preprocess, then OCR all keyframes")
    parser.add_argument("--with-caption", action="store_true", help="Full preprocess, then caption scene representatives")

    enrichment = parser.add_mutually_exclusive_group()
    enrichment.add_argument(
        "--only-ocr",
        action="store_true",
        help="OCR only; do not rebuild CLIP/objects/scenes/ASR/worklist",
    )
    enrichment.add_argument(
        "--only-caption",
        action="store_true",
        help="Caption only; reuse ocr_generated.jsonl when present; never run OCR",
    )
    enrichment.add_argument(
        "--only-enrichment",
        action="store_true",
        help="OCR all keyframes, then caption representatives reusing OCR; no core rebuild",
    )

    parser.add_argument("--transcript-root", action="append", type=Path, default=[])
    parser.add_argument("--ocr-device", default=None, help="Detector device, usually gpu or cpu")
    parser.add_argument(
        "--ocr-backend", choices=["vietocr", "paddle"], default="vietocr",
        help="vietocr = fast Vietnamese hybrid (default); paddle = legacy full PaddleOCR",
    )
    parser.add_argument(
        "--ocr-det-python", default=None,
        help="Python executable for Paddle text detector. Auto-uses .venv-ocr\\Scripts\\python.exe when present.",
    )
    parser.add_argument(
        "--ocr-rec-python", default=None,
        help="Python executable for VietOCR recognizer; default is the current Python.",
    )
    parser.add_argument("--ocr-rec-device", default=None, help="VietOCR device: cuda or cpu; auto from --ocr-device")
    parser.add_argument("--ocr-det-batch-size", type=int, default=8)
    parser.add_argument("--ocr-det-limit-side-len", type=int, default=1600)
    parser.add_argument("--ocr-rec-frame-batch", type=int, default=16)
    parser.add_argument("--ocr-min-det-score", type=float, default=0.35)
    parser.add_argument("--ocr-min-rec-score", type=float, default=0.25)
    parser.add_argument("--ocr-start-index", type=int, default=0, help="Start at ordered keyframe index N")
    parser.add_argument("--ocr-limit", type=int, default=0, help="Process at most N frames; 0 = all")
    parser.add_argument(
        "--ocr-benchmark", type=int, default=0, metavar="N",
        help="Run OCR on N frames into separate benchmark artifacts; does not touch ocr_generated.jsonl",
    )
    parser.add_argument("--caption-device", default=None, help="e.g. cuda or cpu; default auto-detect")
    parser.add_argument("--caption-model", default="microsoft/Florence-2-base-ft")
    parser.add_argument(
        "--no-long-caption",
        action="store_true",
        help="Generate only <CAPTION>, skipping <DETAILED_CAPTION> for speed",
    )
    args = parser.parse_args()

    if args.only_ocr or args.only_caption or args.only_enrichment:
        if args.with_ocr or args.with_caption:
            parser.error("Do not combine --only-* modes with --with-ocr/--with-caption")

    generate_long = not args.no_long_caption

    if args.only_ocr:
        run_ocr_only(
            args.root,
            ocr_device=args.ocr_device,
            ocr_backend=args.ocr_backend,
            det_python=args.ocr_det_python,
            rec_python=args.ocr_rec_python,
            rec_device=args.ocr_rec_device,
            det_batch_size=args.ocr_det_batch_size,
            det_limit_side_len=args.ocr_det_limit_side_len,
            rec_frame_batch=args.ocr_rec_frame_batch,
            min_det_score=args.ocr_min_det_score,
            min_rec_score=args.ocr_min_rec_score,
            start_index=args.ocr_start_index,
            limit=args.ocr_limit,
            benchmark=args.ocr_benchmark,
        )
        return
    if args.only_caption:
        run_caption_only(
            args.root,
            caption_device=args.caption_device,
            caption_model=args.caption_model,
            generate_long=generate_long,
            reuse_ocr=True,
        )
        return
    if args.only_enrichment:
        if args.ocr_benchmark:
            parser.error("--ocr-benchmark cannot be combined with --only-enrichment")
        run_enrichment_only(
            args.root,
            ocr_device=args.ocr_device,
            ocr_backend=args.ocr_backend,
            det_python=args.ocr_det_python,
            rec_python=args.ocr_rec_python,
            rec_device=args.ocr_rec_device,
            det_batch_size=args.ocr_det_batch_size,
            det_limit_side_len=args.ocr_det_limit_side_len,
            rec_frame_batch=args.ocr_rec_frame_batch,
            min_det_score=args.ocr_min_det_score,
            min_rec_score=args.ocr_min_rec_score,
            caption_device=args.caption_device,
            caption_model=args.caption_model,
            generate_long=generate_long,
        )
        return

    run_preprocess(
        args.root,
        with_ocr=args.with_ocr,
        with_caption=args.with_caption,
        transcript_roots=args.transcript_root,
        ocr_device=args.ocr_device,
        caption_device=args.caption_device,
        caption_model=args.caption_model,
        generate_long=generate_long,
    )


if __name__ == "__main__":
    main()
