from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .paths import PipelinePaths
from .schema import read_jsonl
from data_processing.video.catalog import VideoRecord, discover_videos, write_catalog


def _root(args) -> Path:
    return Path(args.root).resolve()


def _load_catalog(path: Path):
    return [VideoRecord(**r) for r in read_jsonl(path)]


def _add_shot_inputs(parser):
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--transnet-repo", type=Path, help="local TransNetV2 inference checkout")
    inputs.add_argument("--scenes", type=Path, help="complete scenes.jsonl from the shot detection notebook")


def _add_index_args(p):
    p.add_argument("--model", default="google/siglip2-so400m-patch14-384")
    p.add_argument("--encoder-device", default="cpu", help="device for 4.5GB text model; CPU is safe on small GPUs")
    p.add_argument("--search-device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--chunk-size", type=int, default=32768)


def _build_index(paths: PipelinePaths, args):
    from source.pipeline.search.index import RetrievalIndex
    return RetrievalIndex(
        paths.keyframe_manifest,
        paths.siglip_embeddings,
        context_embeddings_path=paths.siglip_context_embeddings if paths.siglip_context_embeddings.exists() else None,
        objects_path=paths.objects if paths.objects.exists() else None,
        ocr_search_path=paths.ocr_search if paths.ocr_search.exists() else None,
        ocr_path=paths.ocr if paths.ocr.exists() else None,
        transcripts_path=paths.transcripts if paths.transcripts.exists() else None,
        model_name=args.model,
        encoder_device=args.encoder_device,
        search_device=args.search_device,
        chunk_size=args.chunk_size,
    )


def _run_build(args: argparse.Namespace) -> None:
    root = _root(args)
    videos = (args.video_root or PipelinePaths(root).raw_videos).resolve()
    shots = (["--scenes", str(args.scenes.resolve())] if args.scenes
             else ["--transnet-repo", str(args.transnet_repo.resolve())])
    stages = [
        ["catalog", "--video-root", str(videos)],
        ["shots", *shots],
        ["keyframes", "--workers", str(args.workers)],
        ["siglip2", "--model", args.model],
    ]
    if args.with_objects:
        stages.append(["objects"])
    if args.with_ocr:
        stages.append(["ocr"])
    if args.with_asr:
        stages.append(["asr"])

    # Each stage releases its model and GPU memory before the next one starts.
    entry = Path(__file__).resolve().parents[2] / "run_pipeline.py"
    for stage in stages:
        print(f"Running {stage[0]}...", flush=True)
        result = subprocess.run([sys.executable, str(entry), "--root", str(root), *stage])
        if result.returncode:
            print(f"Pipeline stopped at {stage[0]} (exit {result.returncode}).", file=sys.stderr)
            raise SystemExit(result.returncode)


def main() -> None:
    p = argparse.ArgumentParser(description="AIC 2026 raw-video-first pipeline")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    sub = p.add_subparsers(dest="cmd", required=True)

    x = sub.add_parser("build", help="build the searchable collection from raw videos")
    x.add_argument("--video-root", type=Path, help="input videos (default: data/videos under --root)")
    _add_shot_inputs(x)
    x.add_argument("--workers", type=int, default=1, help="keyframe extraction workers")
    x.add_argument("--model", default="google/siglip2-so400m-patch14-384", help="SigLIP checkpoint or local path")
    x.add_argument("--with-objects", action="store_true", help="include YOLO detections")
    x.add_argument("--with-ocr", action="store_true", help="include local OCR")
    x.add_argument("--with-asr", action="store_true", help="include speech transcripts")

    x = sub.add_parser("batch", help="run the competition KIS, QA and TRAKE workflows on a query directory")
    x.add_argument("queries", help="folder of query .txt files")
    x.add_argument("--output-dir", default="outputs", help="destination for CSV files and the submission ZIP")
    x.add_argument(
        "--no-trake-localize", dest="trake_localize", action="store_false",
        help="submit aligned TRAKE keyframes without the optional VLM refinement",
    )

    x = sub.add_parser("catalog", help="discover/probe raw videos")
    x.add_argument("--video-root", type=Path, default=None)

    x = sub.add_parser("shots", help="TransNetV2 shot detection")
    _add_shot_inputs(x)
    x.add_argument("--no-resume", action="store_true")

    x = sub.add_parser("keyframes", help="coverage-safe keyframe extraction")
    x.add_argument("--anchors", type=int, default=4)
    x.add_argument("--max-gap-frames", type=int, default=50)
    x.add_argument("--dedupe-hamming", type=int, default=3)
    x.add_argument("--workers", type=int, default=1)
    x.add_argument("--jpeg-quality", type=int, default=95)
    x.add_argument("--thumbnails", action="store_true")
    x.add_argument("--no-resume", action="store_true")

    x = sub.add_parser("siglip2", help="local SigLIP2 extraction; production embeddings may be copied from Kaggle")
    x.add_argument("--model", default="google/siglip2-so400m-patch14-384")
    x.add_argument("--device", default=None)
    x.add_argument("--dtype", default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    x.add_argument("--batch-size", type=int, default=16)
    x.add_argument("--output-dtype", default="float16", choices=["float16", "float32"])
    x.add_argument("--no-resume", action="store_true")

    x = sub.add_parser("context", help="optional local context embeddings")
    x.add_argument("--alpha", type=float, default=0.4)
    x.add_argument("--window", type=int, default=2)

    x = sub.add_parser("objects", help="YOLO11x metadata on canonical keyframes")
    x.add_argument("--model", default="yolo11x.pt")
    x.add_argument("--device", default=None)
    x.add_argument("--batch-size", type=int, default=16)
    x.add_argument("--imgsz", type=int, default=1280)
    x.add_argument("--conf", type=float, default=0.20)
    x.add_argument("--source", choices=["raw", "images"], default="raw")
    x.add_argument("--video-catalog", type=Path, default=None)
    x.add_argument("--no-resume", action="store_true")

    x = sub.add_parser("ocr", help="reuse legacy VietOCR pipeline on canonical keyframes")
    x.add_argument("--det-python", default=None)
    x.add_argument("--rec-python", default=None)
    x.add_argument("--det-device", default="gpu")
    x.add_argument("--rec-device", default="cuda")
    x.add_argument("--no-resume", action="store_true")

    x = sub.add_parser("captions", help="optional Florence captions")
    x.add_argument("--model", default="microsoft/Florence-2-base-ft")
    x.add_argument("--device", default=None)
    x.add_argument("--short-only", action="store_true")
    x.add_argument("--no-resume", action="store_true")

    x = sub.add_parser("asr", help="native ASR from raw videos with faster-whisper")
    x.add_argument("--model", default="large-v3")
    x.add_argument("--device", default="cuda")
    x.add_argument("--compute-type", default="float16")
    x.add_argument("--language", default="vi", help="language code; use 'auto' for detection")
    x.add_argument("--beam-size", type=int, default=5)
    x.add_argument("--no-vad", action="store_true")
    x.add_argument("--no-resume", action="store_true")

    x = sub.add_parser("import-transcripts", help="reuse timestamped ASR from legacy pipeline")
    x.add_argument("--input", type=Path, required=True)

    sub.add_parser("ocr-index", help="build the SQLite index from the full competition OCR notebook output")
    x = sub.add_parser("transcript-index", help="build the standalone timestamped transcript search index")
    x.add_argument("--embed", action="store_true", help="also generate multilingual E5 vectors")

    x = sub.add_parser("faiss", help="optional FAISS index")
    x.add_argument("--mode", default="sq8", choices=["flat", "sq8", "ivf_sq8"])
    x.add_argument("--nlist", type=int, default=4096)

    x = sub.add_parser("search", help="KIS search")
    x.add_argument("query")
    x.add_argument("--llm-plan", action="store_true")
    x.add_argument("--raw-pool-k", type=int, default=500)
    x.add_argument("--candidate-k", type=int, default=200)
    x.add_argument("--top-k", type=int, default=100)
    x.add_argument("--max-per-scene", type=int, default=1)
    x.add_argument("--max-per-video", type=int, default=4)
    x.add_argument("--context-weight", type=float, default=0.0)
    x.add_argument("--output", type=Path, default=None)
    _add_index_args(x)

    x = sub.add_parser("temporal", help="TRAKE monotone temporal DP; separate events with ||")
    x.add_argument("events")
    x.add_argument("--event-top-k", type=int, default=1000)
    x.add_argument("--per-video-cap", type=int, default=12)
    x.add_argument("--top-k", type=int, default=100)
    x.add_argument("--gap-penalty", type=float, default=0.01)
    x.add_argument("--penalty-mode", choices=["log", "linear"], default="log")
    x.add_argument("--min-gap-frames", type=int, default=0)
    x.add_argument("--max-gap-frames", type=int, default=None)
    x.add_argument("--context-weight", type=float, default=0.0)
    x.add_argument("--paths-per-video", type=int, default=1)
    x.add_argument("--ban-window-frames", type=int, default=0)
    x.add_argument("--output", type=Path, default=None)
    _add_index_args(x)

    x = sub.add_parser("qa", help="QA: coarse locate then dense raw-MP4 rescan + VLM")
    x.add_argument("question")
    x.add_argument("--llm-plan", action="store_true")
    x.add_argument("--raw-pool-k", type=int, default=500)
    x.add_argument("--candidate-k", type=int, default=80)
    x.add_argument("--candidate-tries", type=int, default=3)
    x.add_argument("--vlm-model", default="gemini-lite")
    x.add_argument("--provider", default="gemini")
    x.add_argument("--no-dense-rescan", action="store_true")
    x.add_argument("--output", type=Path, default=None)
    _add_index_args(x)

    args = p.parse_args()
    if args.cmd == "build":
        _run_build(args)
        return
    root = _root(args)
    paths = PipelinePaths(root)
    paths.ensure()

    if args.cmd == "ocr-index":
        from data_processing.ocr.index import main as build_ocr_index
        raise SystemExit(build_ocr_index(["--ocr", str(paths.ocr_full), "--output", str(paths.ocr_search)]))

    if args.cmd == "transcript-index":
        from data_processing.speech.index import main as build_transcript_index
        options = ["--root", str(root)]
        if args.embed:
            options.append("--embed")
        build_transcript_index(options)
        return

    if args.cmd == "batch":
        from .batch import BackendManager
        result = BackendManager(root).run_submission(
            args.queries, output_dir=args.output_dir, trake_localize=args.trake_localize,
        )
        summary = {key: result[key] for key in ("query_count", "valid", "zip_path", "validation_errors")}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if not result["valid"]:
            raise SystemExit(2)
        return

    if args.cmd == "catalog":
        video_root = (args.video_root or paths.raw_videos).resolve()
        rows = discover_videos(video_root)
        if not rows:
            p.error(f"no supported videos found under {video_root}")
        write_catalog(rows, paths.videos_catalog)
        print(json.dumps({"videos": len(rows), "catalog": str(paths.videos_catalog)}, indent=2))
        return

    needs_catalog = args.cmd in {"shots", "keyframes", "asr"}
    if args.cmd == "objects" and getattr(args, "source", None) == "raw" and getattr(args, "video_catalog", None) is None:
        needs_catalog = True
    if needs_catalog and not paths.videos_catalog.exists():
        raise FileNotFoundError(f"Run `catalog` first: {paths.videos_catalog}")
    videos = _load_catalog(paths.videos_catalog) if paths.videos_catalog.exists() else []

    if args.cmd == "shots":
        from data_processing.video.shots import detect_catalog, import_scene_manifest
        if args.scenes:
            rows = import_scene_manifest(args.scenes, paths.scene_manifest, videos)
        else:
            rows = detect_catalog(videos, args.transnet_repo, paths.shots, paths.scene_manifest, resume=not args.no_resume)
        print(json.dumps({"scenes": len(rows), "manifest": str(paths.scene_manifest)}, indent=2)); return

    if args.cmd == "keyframes":
        from data_processing.video.keyframes import build_keyframes, load_scenes
        rows = build_keyframes(
            videos, load_scenes(paths.scene_manifest), paths.keyframes, paths.thumbnails, paths.keyframe_manifest,
            anchor_count=args.anchors, max_gap_frames=args.max_gap_frames, dedupe_hamming=args.dedupe_hamming,
            jpeg_quality=args.jpeg_quality, write_thumbnails=args.thumbnails, workers=args.workers,
            resume=not args.no_resume,
        )
        print(json.dumps({"keyframes": len(rows), "manifest": str(paths.keyframe_manifest)}, indent=2)); return

    if args.cmd == "siglip2":
        from data_processing.visual.embeddings import extract_siglip2
        arr = extract_siglip2(
            paths.keyframe_manifest, paths.siglip_embeddings, paths.siglip_meta,
            model_name=args.model, device=args.device, dtype=args.dtype, batch_size=args.batch_size,
            output_dtype=args.output_dtype, resume=not args.no_resume,
        )
        print(json.dumps({"shape": list(arr.shape), "dtype": str(arr.dtype), "path": str(paths.siglip_embeddings)}, indent=2)); return

    if args.cmd == "context":
        from data_processing.visual.embeddings import build_context_embeddings
        arr = build_context_embeddings(paths.keyframe_manifest, paths.siglip_embeddings, paths.siglip_context_embeddings, alpha=args.alpha, window=args.window)
        print(json.dumps({"shape": list(arr.shape), "path": str(paths.siglip_context_embeddings)}, indent=2)); return

    if args.cmd == "objects":
        from data_processing.visual.objects import run_yolo
        n = run_yolo(
            paths.keyframe_manifest, paths.objects, paths.object_vocab,
            model_name=args.model, device=args.device, batch_size=args.batch_size,
            min_conf=args.conf, imgsz=args.imgsz, resume=not args.no_resume,
            video_catalog_path=args.video_catalog or paths.videos_catalog,
            source_mode=args.source,
        )
        print(json.dumps({"new_rows": n, "path": str(paths.objects)}, indent=2)); return

    if args.cmd == "ocr":
        from data_processing.ocr.pipeline import run_ocr
        run_ocr(
            root, paths.keyframe_manifest, paths.ocr, paths.processed / "ocr_detections_mobile.jsonl",
            det_python=args.det_python, rec_python=args.rec_python, det_device=args.det_device,
            rec_device=args.rec_device, resume=not args.no_resume,
        )
        print(json.dumps({"path": str(paths.ocr)}, indent=2)); return

    if args.cmd == "captions":
        from data_processing.visual.captions import run_captions
        n = run_captions(paths.keyframe_manifest, paths.captions, model_name=args.model, device=args.device, detailed=not args.short_only, resume=not args.no_resume)
        print(json.dumps({"new_rows": n, "path": str(paths.captions)}, indent=2)); return

    if args.cmd == "asr":
        from data_processing.speech.asr import run_asr
        language = None if str(args.language).lower() in {"auto", "none", ""} else args.language
        n = run_asr(
            paths.videos_catalog,
            paths.transcripts,
            model_name=args.model,
            device=args.device,
            compute_type=args.compute_type,
            language=language,
            beam_size=args.beam_size,
            vad_filter=not args.no_vad,
            resume=not args.no_resume,
        )
        print(json.dumps({"new_segments": n, "path": str(paths.transcripts)}, indent=2)); return

    if args.cmd == "import-transcripts":
        from data_processing.speech.asr import import_timestamped_transcripts
        n = import_timestamped_transcripts(args.input, paths.transcripts)
        print(json.dumps({"segments": n, "path": str(paths.transcripts)}, indent=2)); return

    if args.cmd == "faiss":
        from data_processing.visual.embeddings import build_faiss
        meta = build_faiss(paths.siglip_embeddings, paths.processed / f"siglip2.{args.mode}.faiss", mode=args.mode, nlist=args.nlist)
        print(json.dumps(meta, indent=2)); return

    if args.cmd == "search":
        from source.pipeline.search.query import build_query_spec
        from .submission import write_raw_kis_csv
        idx = _build_index(paths, args)
        spec = build_query_spec(root, args.query, use_llm=args.llm_plan)
        rows = idx.search(
            spec, raw_pool_k=args.raw_pool_k, candidate_k=args.candidate_k, output_k=args.top_k,
            context_weight=args.context_weight, max_per_scene=args.max_per_scene, max_per_video=args.max_per_video,
        )
        if args.output: write_raw_kis_csv(args.output, rows)
        print(json.dumps({"query_spec": spec.to_dict(), "results": rows[:20]}, ensure_ascii=False, indent=2)); return

    if args.cmd == "temporal":
        from .submission import write_raw_trake_csv
        from source.pipeline.search.temporal import align_events
        idx = _build_index(paths, args)
        events = [q.strip() for q in args.events.split("||") if q.strip()]
        rows = align_events(
            idx, events, event_top_k=args.event_top_k, top_videos=args.top_k,
            per_video_cap=args.per_video_cap, context_weight=args.context_weight,
            gap_penalty=args.gap_penalty, penalty_mode=args.penalty_mode,
            min_gap_frames=args.min_gap_frames, max_gap_frames=args.max_gap_frames,
            paths_per_video=args.paths_per_video, ban_window_frames=args.ban_window_frames,
        )
        if args.output: write_raw_trake_csv(args.output, rows, len(events))
        print(json.dumps({"events": events, "results": rows[:20]}, ensure_ascii=False, indent=2)); return

    if args.cmd == "qa":
        from source.pipeline.search.qa import QAEngine
        from .submission import write_raw_qa_csv
        idx = _build_index(paths, args)
        engine = QAEngine(root, idx, video_catalog_path=paths.videos_catalog, vlm_model=args.vlm_model, provider=args.provider)
        rows = engine.answer(
            args.question, use_llm_plan=args.llm_plan, raw_pool_k=args.raw_pool_k,
            candidate_k=args.candidate_k, candidate_tries=args.candidate_tries,
            dense_rescan=not args.no_dense_rescan,
        )
        if args.output: write_raw_qa_csv(args.output, rows)
        print(json.dumps({"question": args.question, "results": rows[:10]}, ensure_ascii=False, indent=2)); return


if __name__ == "__main__":
    main()
