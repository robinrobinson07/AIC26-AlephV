from __future__ import annotations

import json
import math
import hashlib
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from source.pipeline.schema import KeyframeRecord, SceneRecord, read_jsonl, write_jsonl
from data_processing.video.catalog import VideoRecord


@dataclass(frozen=True)
class SamplePoint:
    raw_frame_idx: int
    reason: str


def sample_scene_frames(
    start: int,
    end: int,
    *,
    anchor_count: int = 4,
    max_gap_frames: int = 50,
) -> List[SamplePoint]:
    """Hybrid keyframe sampling derived from the reviewed AIC systems.

    - AIO_Owlgorithms samples 4 positions per TransNetV2 scene.
    - PerceptionBrowser caps the gap between keyframes at 50 raw frames.

    The sampler combines both: preserve evenly distributed shot anchors, then densify
    long shots until no selected-frame gap exceeds ``max_gap_frames``.
    """
    start, end = int(start), int(end)
    if end < start:
        start, end = end, start
    if anchor_count < 2:
        anchor_count = 2
    if start == end:
        return [SamplePoint(start, "single")]

    span = end - start
    anchors = {
        int(round(start + i * span / float(anchor_count - 1))): f"anchor_{i}"
        for i in range(anchor_count)
    }
    anchors[start] = "start"
    anchors[end] = "end"

    points = sorted(anchors)
    if max_gap_frames and max_gap_frames > 0:
        dense: Dict[int, str] = dict(anchors)
        for a, b in zip(points[:-1], points[1:]):
            gap = b - a
            if gap <= max_gap_frames:
                continue
            n_segments = int(math.ceil(gap / float(max_gap_frames)))
            for j in range(1, n_segments):
                p = int(round(a + j * gap / float(n_segments)))
                if a < p < b:
                    dense.setdefault(p, "gap_fill")
        anchors = dense

    return [SamplePoint(p, anchors[p]) for p in sorted(anchors)]


def plan_keyframes(
    scenes: Sequence[SceneRecord],
    *,
    anchor_count: int = 4,
    max_gap_frames: int = 50,
) -> Dict[str, List[Tuple[SceneRecord, SamplePoint]]]:
    by_video: Dict[str, List[Tuple[SceneRecord, SamplePoint]]] = defaultdict(list)
    for scene in scenes:
        for point in sample_scene_frames(
            scene.start_frame,
            scene.end_frame,
            anchor_count=anchor_count,
            max_gap_frames=max_gap_frames,
        ):
            by_video[scene.video_id].append((scene, point))

    # If scene boundaries touch, the same raw frame may be planned twice. Keep
    # the first scene assignment so every saved image has one canonical key.
    for vid, rows in list(by_video.items()):
        seen = set()
        clean = []
        for scene, point in sorted(rows, key=lambda x: (x[1].raw_frame_idx, x[0].start_frame)):
            if point.raw_frame_idx in seen:
                continue
            seen.add(point.raw_frame_idx)
            clean.append((scene, point))
        by_video[vid] = clean
    return by_video


def _dh64(image) -> int:
    """Small dependency-free perceptual hash (dHash, 64 bit)."""
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    value = 0
    for bit in diff.reshape(-1):
        value = (value << 1) | int(bool(bit))
    return value


def _hamming64(a: int, b: int) -> int:
    return int((int(a) ^ int(b)).bit_count())


def extract_keyframes_for_video(
    video: VideoRecord,
    planned: Sequence[Tuple[SceneRecord, SamplePoint]],
    out_root: Path,
    thumb_root: Path,
    *,
    jpeg_quality: int = 95,
    thumb_size: Tuple[int, int] = (320, 180),
    thumb_quality: int = 85,
    write_thumbnails: bool = False,
    dedupe_hamming: int = 3,
    max_gap_frames: int = 50,
    resume: bool = True,
    force_keep_all: bool = False,
    force_coverage: bool = False,
) -> List[dict]:
    """Extract planned frames with a low-overhead sequential decoder.

    Decoding strategy:
    - skipped frames use ``VideoCapture.grab()`` instead of ``read()``;
      BGR retrieval/conversion only happens for planned frames;
    - thumbnails are optional and OFF by default (they are not used by
      SigLIP2/YOLO/OCR and can be generated later for the UI);
    - native-resolution keyframes are still preserved for downstream models.

    The raw video still has to be decoded sequentially, so this preserves exact
    ``raw_frame_idx`` semantics and avoids the inaccuracy/cost of random seeks.
    """
    import cv2

    # Multiple video workers are used at the process level. Prevent OpenCV from
    # spawning another CPU thread pool in every process.
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass

    out_dir = Path(out_root) / video.video_id
    thumb_dir = Path(thumb_root) / video.video_id
    out_dir.mkdir(parents=True, exist_ok=True)
    if write_thumbnails:
        thumb_dir.mkdir(parents=True, exist_ok=True)

    plan = {int(p.raw_frame_idx): (scene, p) for scene, p in planned}
    wanted = sorted(plan)
    if not wanted:
        return []

    # Coverage-safe dedupe needs to know the next planned frame in the same
    # scene. A visually duplicate candidate may be dropped only when doing so
    # cannot create a retained-frame gap larger than max_gap_frames.
    scene_targets: Dict[str, List[int]] = defaultdict(list)
    for raw_idx, (scene, _point) in plan.items():
        scene_targets[scene.scene_id].append(int(raw_idx))
    next_target: Dict[Tuple[str, int], int | None] = {}
    for sid, vals in scene_targets.items():
        vals = sorted(vals)
        for i, raw_idx in enumerate(vals):
            next_target[(sid, raw_idx)] = vals[i + 1] if i + 1 < len(vals) else None

    cap = cv2.VideoCapture(video.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video.video_path}")

    saved: List[dict] = []
    frame_no = 0  # index of the next frame that cap.grab() will advance to
    scene_last_hash: Dict[str, int] = {}
    scene_last_saved_idx: Dict[str, int] = {}

    try:
        for target in wanted:
            target = int(target)

            # Advance over non-target frames without materialising BGR arrays.
            while frame_no < target:
                if not cap.grab():
                    raise RuntimeError(
                        f"Video ended before planned frame {target} in {video.video_id}"
                    )
                frame_no += 1

            # Grab + retrieve exactly the requested raw frame.
            if not cap.grab():
                raise RuntimeError(
                    f"Video ended before planned frame {target} in {video.video_id}"
                )
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                raise RuntimeError(
                    f"Failed to retrieve planned frame {target} in {video.video_id}"
                )
            frame_no += 1

            scene, point = plan[target]
            img_name = f"{target:09d}.jpg"
            img_path = out_dir / img_name
            thumb_path = thumb_dir / img_name

            h = _dh64(frame)
            sid = scene.scene_id
            prev = scene_last_hash.get(sid)
            last_saved_idx = scene_last_saved_idx.get(sid)
            nxt = next_target.get((sid, target))

            # Keep temporal scene endpoints even when visually near-identical.
            endpoint_protected = point.reason in {"start", "end"}

            duplicate_candidate = (
                prev is not None
                and int(dedupe_hamming) >= 0
                and _hamming64(prev, h) <= int(dedupe_hamming)
                and not endpoint_protected
            )

            # If skipping this duplicate would make the distance from the last
            # retained frame to the next planned frame exceed the hard coverage
            # cap, this frame becomes coverage-forced and must be retained.
            coverage_required = False
            if (
                duplicate_candidate
                and not force_keep_all
                and max_gap_frames
                and int(max_gap_frames) > 0
                and last_saved_idx is not None
            ):
                if nxt is None:
                    coverage_required = (target - last_saved_idx) > int(max_gap_frames)
                else:
                    coverage_required = (int(nxt) - int(last_saved_idx)) > int(max_gap_frames)

            duplicate = (
                duplicate_candidate
                and not coverage_required
                and not force_keep_all
            )
            if duplicate:
                continue

            coverage_forced = bool(force_coverage or coverage_required)

            if not (resume and img_path.exists()):
                ok_write = cv2.imwrite(
                    str(img_path),
                    frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
                )
                if not ok_write:
                    raise RuntimeError(f"Failed to write keyframe: {img_path}")

            if write_thumbnails and not (resume and thumb_path.exists()):
                thumb = cv2.resize(frame, thumb_size, interpolation=cv2.INTER_AREA)
                ok_thumb = cv2.imwrite(
                    str(thumb_path),
                    thumb,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(thumb_quality)],
                )
                if not ok_thumb:
                    raise RuntimeError(f"Failed to write thumbnail: {thumb_path}")

            height, width = frame.shape[:2]
            saved.append(
                {
                    "video_id": video.video_id,
                    "scene_id": scene.scene_id,
                    "raw_frame_idx": int(target),
                    "timestamp": (
                        float(target) / float(video.fps)
                        if video.fps > 1e-9
                        else 0.0
                    ),
                    "image_path": str(img_path),
                    "thumbnail_path": str(thumb_path) if write_thumbnails else "",
                    "source_width": int(width),
                    "source_height": int(height),
                    "sample_reason": (
                        "coverage_repair"
                        if coverage_forced and force_coverage
                        else point.reason
                    ),
                    "coverage_forced": bool(coverage_forced),
                    "perceptual_hash": f"{h:016x}",
                }
            )
            scene_last_hash[sid] = h
            scene_last_saved_idx[sid] = int(target)
    finally:
        cap.release()

    return saved


def _video_plan_fingerprint(
    video: VideoRecord,
    rows: Sequence[Tuple[SceneRecord, SamplePoint]],
    *,
    anchor_count: int,
    max_gap_frames: int,
    dedupe_hamming: int,
) -> dict:
    """Fingerprint only settings that change *which* keyframes are selected.

    JPEG quality / thumbnail generation deliberately do not invalidate an
    already-correct sidecar, so existing checkpoints remain resumable.
    """
    path = Path(video.video_path)
    stat = path.stat() if path.exists() else None
    payload = [
        (s.scene_id, s.start_frame, s.end_frame, p.raw_frame_idx, p.reason)
        for s, p in rows
    ]
    plan_hash = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "video_id": video.video_id,
        "video_path": str(path.resolve()),
        "video_size": int(stat.st_size) if stat else None,
        "video_mtime_ns": int(stat.st_mtime_ns) if stat else None,
        "anchor_count": int(anchor_count),
        "max_gap_frames": int(max_gap_frames),
        "dedupe_hamming": int(dedupe_hamming),
        "selection_algorithm": "coverage_safe_dedupe_v1",
        "coverage_repair_version": 1,
        "plan_sha256": plan_hash,
    }


def _extract_job(args):
    (
        video,
        planned,
        out_root,
        thumb_root,
        jpeg_quality,
        write_thumbnails,
        dedupe_hamming,
        max_gap_frames,
    ) = args
    rows = extract_keyframes_for_video(
        video,
        planned,
        Path(out_root),
        Path(thumb_root),
        jpeg_quality=jpeg_quality,
        write_thumbnails=write_thumbnails,
        dedupe_hamming=dedupe_hamming,
        max_gap_frames=max_gap_frames,
        resume=False,
    )
    return video.video_id, rows


def _load_valid_sidecar(sidecar: Path, meta_path: Path, expected_meta: dict) -> bool:
    if not sidecar.exists() or sidecar.stat().st_size <= 0 or not meta_path.exists():
        return False
    try:
        return json.loads(meta_path.read_text(encoding="utf-8")) == expected_meta
    except Exception:
        return False


def _format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    if seconds < 60.0:
        return f"{seconds:.0f}s"
    minutes = seconds / 60.0
    if minutes < 60.0:
        return f"{minutes:.1f}m"
    hours = minutes / 60.0
    if hours < 24.0:
        return f"{hours:.2f}h"
    return f"{hours / 24.0:.2f}d"


def _progress_suffix(run_completed: int, run_total: int, started_at: float) -> str:
    """Aggregate wall-clock throughput + ETA for this invocation.

    With multiprocessing, ETA is based on completed videos per wall-clock hour,
    which is the useful throughput for the whole batch.
    """
    elapsed = max(1e-9, time.perf_counter() - started_at)
    run_completed = max(0, int(run_completed))
    run_total = max(0, int(run_total))
    remaining = max(0, run_total - run_completed)

    if run_completed <= 0:
        return (
            f"run=0/{run_total} | elapsed={_format_duration(elapsed)} | "
            "rate=n/a | ETA=n/a"
        )

    rate_per_sec = run_completed / elapsed
    rate_per_hour = rate_per_sec * 3600.0
    eta_seconds = remaining / rate_per_sec if rate_per_sec > 0 else float("inf")

    return (
        f"run={run_completed}/{run_total} | "
        f"elapsed={_format_duration(elapsed)} | "
        f"rate={rate_per_hour:.1f} vid/h | "
        f"ETA={_format_duration(eta_seconds)}"
    )


def _read_sidecar_rows(path: Path) -> List[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def _build_canonical_manifest_from_sidecars(
    sidecar_by_vid: Dict[str, Path],
    video_ids: Sequence[str],
    manifest_path: Path,
) -> List[KeyframeRecord]:
    """Rebuild the single canonical manifest from committed per-video sidecars."""
    temp_rows: List[dict] = []
    for vid in sorted(video_ids):
        sidecar = Path(sidecar_by_vid[vid])
        if not sidecar.exists():
            raise RuntimeError(f"Missing keyframe sidecar: {sidecar}")
        temp_rows.extend(_read_sidecar_rows(sidecar))

    # Hard uniqueness invariant before assigning global row ids.
    seen_raw = set()
    for row in temp_rows:
        key = (str(row["video_id"]), int(row["raw_frame_idx"]))
        if key in seen_raw:
            raise RuntimeError(f"Duplicate video/raw frame in sidecars: {key}")
        seen_raw.add(key)

    temp_rows.sort(key=lambda r: (str(r["video_id"]), int(r["raw_frame_idx"])))
    scene_counts: Dict[str, int] = defaultdict(int)
    records: List[KeyframeRecord] = []

    for gid, row in enumerate(temp_rows):
        sid = str(row["scene_id"])
        local_order = scene_counts[sid]
        scene_counts[sid] += 1
        vid = str(row["video_id"])
        raw = int(row["raw_frame_idx"])

        records.append(
            KeyframeRecord(
                global_frame_id=gid,
                keyframe_id=f"{vid}:F{raw:09d}",
                video_id=vid,
                scene_id=sid,
                raw_frame_idx=raw,
                timestamp=float(row["timestamp"]),
                image_path=str(row["image_path"]),
                source_width=int(row.get("source_width", 0)),
                source_height=int(row.get("source_height", 0)),
                sample_reason=str(row.get("sample_reason", "")),
                local_scene_order=local_order,
                coverage_forced=bool(row.get("coverage_forced", False)),
            )
        )

    write_jsonl(manifest_path, (r.to_dict() for r in records))
    return records


def build_keyframes(
    videos: Sequence[VideoRecord],
    scenes: Sequence[SceneRecord],
    out_root: Path,
    thumb_root: Path,
    manifest_path: Path,
    *,
    anchor_count: int = 4,
    max_gap_frames: int = 50,
    dedupe_hamming: int = 3,
    jpeg_quality: int = 95,
    write_thumbnails: bool = False,
    workers: int = 1,
    resume: bool = True,
) -> List[KeyframeRecord]:
    by_video = plan_keyframes(
        scenes,
        anchor_count=anchor_count,
        max_gap_frames=max_gap_frames,
    )
    video_map = {v.video_id: v for v in videos}
    sidecar_root = Path(manifest_path).parent / "keyframes_by_video"
    sidecar_root.mkdir(parents=True, exist_ok=True)

    jobs = []
    meta_by_vid: Dict[str, dict] = {}
    sidecar_by_vid: Dict[str, Path] = {}

    for vid in sorted(by_video):
        if vid not in video_map:
            raise KeyError(f"Scene manifest references unknown video: {vid}")

        sidecar = sidecar_root / f"{vid}.jsonl"
        meta_path = sidecar.with_suffix(".meta.json")
        expected_meta = _video_plan_fingerprint(
            video_map[vid],
            by_video[vid],
            anchor_count=anchor_count,
            max_gap_frames=max_gap_frames,
            dedupe_hamming=dedupe_hamming,
        )
        meta_by_vid[vid] = expected_meta
        sidecar_by_vid[vid] = sidecar

        if resume and _load_valid_sidecar(sidecar, meta_path, expected_meta):
            continue

        jobs.append(
            (
                video_map[vid],
                by_video[vid],
                str(out_root),
                str(thumb_root),
                int(jpeg_quality),
                bool(write_thumbnails),
                int(dedupe_hamming),
                int(max_gap_frames),
            )
        )

    total_videos = len(by_video)
    resumed = total_videos - len(jobs)
    workers = max(1, int(workers or 1))

    print(
        f"Keyframes: videos={total_videos}, resumed={resumed}, "
        f"pending={len(jobs)}, workers={workers}, "
        f"jpeg_quality={jpeg_quality}, thumbnails={write_thumbnails}",
        flush=True,
    )

    completed = resumed
    run_total = len(jobs)
    run_completed = 0
    run_started_at = time.perf_counter()

    if jobs and workers == 1:
        for job in jobs:
            vid, rows = _extract_job(job)
            sidecar = sidecar_by_vid[vid]
            write_jsonl(sidecar, rows)
            sidecar.with_suffix(".meta.json").write_text(
                json.dumps(meta_by_vid[vid], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            completed += 1
            run_completed += 1
            print(
                f"[{completed}/{total_videos}] {vid}: saved={len(rows)} | "
                f"{_progress_suffix(run_completed, run_total, run_started_at)}",
                flush=True,
            )
    elif jobs:
        # Parallelise by video. Each process writes a different video directory;
        # the parent process alone commits sidecars, so resume state stays atomic.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            future_map = {pool.submit(_extract_job, job): job[0].video_id for job in jobs}
            for future in as_completed(future_map):
                vid = future_map[future]
                try:
                    result_vid, rows = future.result()
                    if result_vid != vid:
                        raise RuntimeError(f"Worker video mismatch: {result_vid} != {vid}")
                except Exception as exc:
                    # Cancel queued work and surface the first hard failure.
                    for other in future_map:
                        other.cancel()
                    raise RuntimeError(f"Keyframe extraction failed for {vid}: {exc}") from exc

                sidecar = sidecar_by_vid[vid]
                write_jsonl(sidecar, rows)
                sidecar.with_suffix(".meta.json").write_text(
                    json.dumps(meta_by_vid[vid], ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                completed += 1
                run_completed += 1
                print(
                    f"[{completed}/{total_videos}] {vid}: saved={len(rows)} | "
                    f"{_progress_suffix(run_completed, run_total, run_started_at)}",
                    flush=True,
                )

    if run_total:
        print(
            "Extraction complete | "
            f"{_progress_suffix(run_completed, run_total, run_started_at)}",
            flush=True,
        )
    else:
        print(
            f"Extraction complete | all {total_videos} videos resumed; no work pending.",
            flush=True,
        )

    records = _build_canonical_manifest_from_sidecars(
        sidecar_by_vid,
        sorted(by_video),
        manifest_path,
    )
    return records


def load_scenes(path: Path) -> List[SceneRecord]:
    return [SceneRecord(**row) for row in read_jsonl(path)]


def load_keyframes(path: Path) -> List[KeyframeRecord]:
    return [KeyframeRecord(**row) for row in read_jsonl(path)]
