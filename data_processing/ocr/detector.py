from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from data_processing.structured.frames import get_ordered_frame_list

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def _as_dict(result: Any) -> Dict[str, Any]:
    if isinstance(result, dict):
        return result
    value = getattr(result, "json", None)
    if callable(value):
        value = value()
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except Exception:
            value = None
    if isinstance(value, dict):
        return value
    try:
        return dict(result)
    except Exception:
        return {}


def _find_recursive(obj: Any, key: str) -> Any:
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = _find_recursive(value, key)
            if found is not None:
                return found
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            found = _find_recursive(value, key)
            if found is not None:
                return found
    return None


def _flatten_poly(poly: Any) -> List[float]:
    if hasattr(poly, "tolist"):
        poly = poly.tolist()
    out: List[float] = []
    if isinstance(poly, (list, tuple)):
        for x in poly:
            if isinstance(x, (list, tuple)) or hasattr(x, "tolist"):
                out.extend(_flatten_poly(x))
            else:
                try:
                    out.append(float(x))
                except Exception:
                    pass
    return out


def _load_done(path: Path) -> set[int]:
    done: set[int] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                done.add(int(json.loads(line)["global_frame_id"]))
            except Exception:
                continue
    return done


def _frame_abs_path(root: Path, frame_path: str) -> Path:
    candidate = Path(frame_path)
    return candidate if candidate.is_absolute() else root / candidate


def _iter_video_homogeneous_batches(items: List[Dict[str, Any]], batch_size: int):
    """Yield batches that never cross a video boundary.

    PaddleX TextDetection stacks preprocessed images with ``np.stack``. Frames from
    different videos may have different aspect ratios/resolutions, so a batch that
    crosses a video boundary can produce different tensor shapes and crash. AIC
    keyframes within one video are normally homogeneous, so keeping batches inside
    a video preserves batching speed while avoiding almost all shape mismatches.
    """
    batch_size = max(1, int(batch_size))
    batch: List[Dict[str, Any]] = []
    video_id = None
    for item in items:
        item_video = item.get("video_id")
        if batch and (item_video != video_id or len(batch) >= batch_size):
            yield batch
            batch = []
            video_id = None
        if not batch:
            video_id = item_video
        batch.append(item)
    if batch:
        yield batch


def _predict_detection_batch(
    model: Any,
    paths: List[str],
    *,
    batch_size: int,
    limit_side_len: int,
):
    """Run a detector batch, falling back to single-image inference on shape mismatch.

    This fallback is deliberately narrow: only the known PaddleX ``np.stack`` shape
    error is retried. Other exceptions still abort so real inference failures are not
    silently hidden.
    """
    try:
        return list(
            model.predict(
                paths,
                batch_size=max(1, min(batch_size, len(paths))),
                limit_side_len=limit_side_len,
                limit_type="max",
            )
        )
    except ValueError as exc:
        msg = str(exc)
        if "same shape" not in msg and "input arrays" not in msg:
            raise
        logging.warning(
            "[VIETOCR DET] heterogeneous image shapes in a batch of %d; "
            "falling back to batch_size=1 for this batch only",
            len(paths),
        )
        results = []
        for path in paths:
            one = list(
                model.predict(
                    [path],
                    batch_size=1,
                    limit_side_len=limit_side_len,
                    limit_type="max",
                )
            )
            if len(one) != 1:
                raise RuntimeError(
                    f"TextDetection single-image fallback returned {len(one)} results for 1 input: {path}"
                )
            results.extend(one)
        return results


def run_detection(
    root: Path,
    output: Path,
    *,
    model_name: str = "PP-OCRv5_mobile_det",
    device: str = "gpu",
    batch_size: int = 8,
    limit_side_len: int = 1600,
    min_det_score: float = 0.35,
    start_index: int = 0,
    limit: int = 0,
    skip_jsonl: Path | None = None,
    manifest_path: Path | None = None,
    resume: bool = True,
) -> int:
    try:
        from paddleocr import TextDetection
    except Exception as exc:
        raise RuntimeError(
            "TextDetection import failed. Run this stage with the Paddle OCR environment "
            "(for example .venv-ocr). Original error: " + repr(exc)
        ) from exc

    if manifest_path is not None:
        from data_processing.video.keyframes import load_keyframes
        frames = [
            {
                "global_frame_id": r.global_frame_id,
                "video_id": r.video_id,
                "frame_idx": r.raw_frame_idx,
                "pts_time": r.timestamp,
                "frame_path": r.image_path,
            }
            for r in load_keyframes(Path(manifest_path))
        ]
    else:
        frames = get_ordered_frame_list(root / "data")
    frames = frames[max(0, int(start_index)) :]
    if limit and limit > 0:
        frames = frames[: int(limit)]

    output.parent.mkdir(parents=True, exist_ok=True)
    done = _load_done(output) if resume else set()
    if skip_jsonl is not None:
        done.update(_load_done(skip_jsonl))
    pending = [f for f in frames if int(f["global_frame_id"]) not in done]

    logging.info(
        "[VIETOCR DET] model=%s device=%s frames=%d pending=%d batch=%d limit_side=%d",
        model_name,
        device,
        len(frames),
        len(pending),
        batch_size,
        limit_side_len,
    )
    if not pending:
        return 0

    model = TextDetection(model_name=model_name, device=device)
    mode = "a" if resume and output.exists() else "w"
    processed = 0
    t0 = time.perf_counter()

    with output.open(mode, encoding="utf-8") as out:
        for batch in _iter_video_homogeneous_batches(pending, batch_size):
            paths = [str(_frame_abs_path(root, str(f["frame_path"])).resolve()) for f in batch]
            results = _predict_detection_batch(
                model,
                paths,
                batch_size=batch_size,
                limit_side_len=limit_side_len,
            )
            if len(results) != len(batch):
                raise RuntimeError(
                    f"TextDetection returned {len(results)} results for {len(batch)} inputs. "
                    "Abort to avoid corrupt global_frame_id mapping."
                )

            for frame, result in zip(batch, results):
                payload = _as_dict(result)
                # PaddleX returns NumPy arrays for dt_polys/dt_scores.
                # Never use ``value or []`` here: ndarray truth evaluation is ambiguous.
                polys = _find_recursive(payload, "dt_polys")
                scores = _find_recursive(payload, "dt_scores")
                if polys is None:
                    polys = []
                elif hasattr(polys, "tolist"):
                    polys = polys.tolist()
                if scores is None:
                    scores = []
                elif hasattr(scores, "tolist"):
                    scores = scores.tolist()
                kept_polys: List[List[float]] = []
                kept_scores: List[float] = []
                for i, poly in enumerate(polys):
                    try:
                        score = float(scores[i]) if i < len(scores) else 0.0
                    except Exception:
                        score = 0.0
                    if score < min_det_score:
                        continue
                    flat = _flatten_poly(poly)
                    if len(flat) < 8:
                        continue
                    kept_polys.append(flat[:8])
                    kept_scores.append(score)

                row = {
                    "global_frame_id": int(frame["global_frame_id"]),
                    "video_id": frame["video_id"],
                    "frame_idx": int(frame["frame_idx"]),
                    "pts_time": float(frame["pts_time"]),
                    "frame_path": frame["frame_path"],
                    "dt_polys": kept_polys,
                    "dt_scores": kept_scores,
                    "detector_model": model_name,
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                processed += 1

            out.flush()
            if processed % 500 < len(batch):
                elapsed = max(time.perf_counter() - t0, 1e-9)
                fps = processed / elapsed
                remaining = (len(pending) - processed) / max(fps, 1e-9)
                logging.info(
                    "[VIETOCR DET] %d/%d (%.1f%%) | %.2f frames/s | ETA %.1f min",
                    processed,
                    len(pending),
                    100.0 * processed / len(pending),
                    fps,
                    remaining / 60.0,
                )

    elapsed = max(time.perf_counter() - t0, 1e-9)
    logging.info("[VIETOCR DET] done: %d frames in %.1f min (%.2f frames/s)", processed, elapsed / 60.0, processed / elapsed)
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast text detection for VietOCR hybrid pipeline")
    parser.add_argument("--root", type=Path, default=project_root)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", default="PP-OCRv5_mobile_det")
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit-side-len", type=int, default=1600)
    parser.add_argument("--min-det-score", type=float, default=0.35)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-jsonl", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None, help="Optional keyframes.jsonl; bypass organizer keyframes")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    run_detection(
        args.root.resolve(),
        args.output.resolve(),
        model_name=args.model_name,
        device=args.device,
        batch_size=args.batch_size,
        limit_side_len=args.limit_side_len,
        min_det_score=args.min_det_score,
        start_index=args.start_index,
        limit=args.limit,
        skip_jsonl=args.skip_jsonl.resolve() if args.skip_jsonl else None,
        manifest_path=args.manifest.resolve() if args.manifest else None,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
