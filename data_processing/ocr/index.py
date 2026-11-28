#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from source.pipeline.paths import PipelinePaths
from data_processing.ocr.search import normalize_ascii_text, normalize_ocr_text  # noqa: E402


EXPECTED_ROWS = 440_206
EXPECTED_VIDEOS = 774
SCHEMA_VERSION = "v10_ocr_search_2"


@dataclass
class Span:
    video_id: str
    scene_id_start: str
    scene_id_end: str
    scene_order_start: int
    scene_order_end: int
    start_gid: int
    end_gid: int
    best_gid: int
    start_time: float
    end_time: float
    last_time: float
    text: str
    normalized_text: str
    ascii_text: str
    best_rec_score: float
    best_det_score: float
    best_joint_score: float
    occurrences: int


def _require_keys(row: dict[str, Any], keys: tuple[str, ...], line_no: int) -> None:
    missing = [k for k in keys if k not in row]
    if missing:
        raise RuntimeError(f"OCR row {line_no}: missing keys {missing}")


def _score_float(x: Any, *, name: str, line_no: int) -> float:
    try:
        v = float(x)
    except Exception as exc:
        raise RuntimeError(f"OCR row {line_no}: invalid {name}: {x!r}") from exc
    if not (0.0 <= v <= 1.0):
        raise RuntimeError(f"OCR row {line_no}: {name} outside [0,1]: {v}")
    return v


def _new_span(
    *,
    video_id: str,
    scene_id: str,
    scene_order: int,
    gid: int,
    timestamp: float,
    text: str,
    norm: str,
    ascii_text: str,
    rec_score: float,
    det_score: float,
) -> Span:
    return Span(
        video_id=video_id,
        scene_id_start=scene_id,
        scene_id_end=scene_id,
        scene_order_start=scene_order,
        scene_order_end=scene_order,
        start_gid=gid,
        end_gid=gid,
        best_gid=gid,
        start_time=timestamp,
        end_time=timestamp,
        last_time=timestamp,
        text=text,
        normalized_text=norm,
        ascii_text=ascii_text,
        best_rec_score=rec_score,
        best_det_score=det_score,
        best_joint_score=rec_score * det_score,
        occurrences=1,
    )


def _extend_span(
    span: Span,
    *,
    scene_id: str,
    scene_order: int,
    gid: int,
    timestamp: float,
    text: str,
    rec_score: float,
    det_score: float,
) -> None:
    # Canonical scene IDs are strings (e.g. L21_V001:S00000).
    # Keep them verbatim; use scene_order for temporal adjacency.
    span.scene_id_end = scene_id
    span.scene_order_end = scene_order
    span.end_gid = max(span.end_gid, gid)
    span.end_time = max(span.end_time, timestamp)
    span.last_time = timestamp
    span.occurrences += 1
    joint = rec_score * det_score
    if joint > span.best_joint_score:
        span.best_joint_score = joint
        span.best_rec_score = rec_score
        span.best_det_score = det_score
        span.best_gid = gid
        span.text = text


def _insert_spans(conn: sqlite3.Connection, spans: list[Span]) -> int:
    if not spans:
        return 0
    conn.executemany(
        """
        INSERT INTO ocr_spans(
            video_id, scene_id_start, scene_id_end,
            scene_order_start, scene_order_end,
            start_gid, end_gid, best_gid,
            start_time, end_time,
            text, normalized_text, ascii_text,
            best_rec_score, best_det_score, occurrences
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                s.video_id,
                s.scene_id_start,
                s.scene_id_end,
                s.scene_order_start,
                s.scene_order_end,
                s.start_gid,
                s.end_gid,
                s.best_gid,
                s.start_time,
                s.end_time,
                s.text,
                s.normalized_text,
                s.ascii_text,
                s.best_rec_score,
                s.best_det_score,
                s.occurrences,
            )
            for s in spans
        ],
    )
    return len(spans)


def _supports_trigram(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute(
            "CREATE VIRTUAL TABLE temp.__trigram_test USING fts5(x, tokenize='trigram')"
        )
        conn.execute("DROP TABLE temp.__trigram_test")
        return True
    except sqlite3.OperationalError:
        return False


def create_schema(conn: sqlite3.Connection, *, enable_trigram: bool) -> None:
    conn.executescript(
        """
        CREATE TABLE metadata(
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE ocr_spans(
            id INTEGER PRIMARY KEY,
            video_id TEXT NOT NULL,
            scene_id_start TEXT NOT NULL,
            scene_id_end TEXT NOT NULL,
            scene_order_start INTEGER NOT NULL,
            scene_order_end INTEGER NOT NULL,
            start_gid INTEGER NOT NULL,
            end_gid INTEGER NOT NULL,
            best_gid INTEGER NOT NULL,
            start_time REAL NOT NULL,
            end_time REAL NOT NULL,
            text TEXT NOT NULL,
            normalized_text TEXT NOT NULL,
            ascii_text TEXT NOT NULL,
            best_rec_score REAL NOT NULL,
            best_det_score REAL NOT NULL,
            occurrences INTEGER NOT NULL
        );

        CREATE INDEX idx_ocr_spans_video_time
            ON ocr_spans(video_id, start_time, end_time);
        CREATE INDEX idx_ocr_spans_best_gid
            ON ocr_spans(best_gid);
        CREATE INDEX idx_ocr_spans_scene
            ON ocr_spans(video_id, scene_order_start, scene_order_end);
        CREATE INDEX idx_ocr_spans_scene_id
            ON ocr_spans(video_id, scene_id_start, scene_id_end);
        """
    )

    # External-content FTS avoids duplicating identity/metadata columns.
    conn.execute(
        """
        CREATE VIRTUAL TABLE ocr_fts USING fts5(
            normalized_text,
            ascii_text,
            content='ocr_spans',
            content_rowid='id',
            tokenize='unicode61 remove_diacritics 0'
        )
        """
    )
    if enable_trigram:
        conn.execute(
            """
            CREATE VIRTUAL TABLE ocr_trigram USING fts5(
                normalized_text,
                ascii_text,
                content='ocr_spans',
                content_rowid='id',
                tokenize='trigram'
            )
            """
        )


def write_metadata(conn: sqlite3.Connection, values: dict[str, Any]) -> None:
    conn.executemany(
        "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
        [(str(k), str(v)) for k, v in values.items()],
    )


def build(
    *,
    ocr_path: Path,
    output_path: Path,
    merge_gap_sec: float,
    batch_spans: int,
    allow_no_trigram: bool,
) -> dict[str, Any]:
    if not ocr_path.exists():
        raise FileNotFoundError(ocr_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    tmp_path.unlink(missing_ok=True)

    conn = sqlite3.connect(str(tmp_path))
    source_sha = hashlib.sha256()

    try:
        # Build into a disposable temporary DB; atomic promote happens only after
        # all invariants and FTS checks pass.
        conn.execute("PRAGMA journal_mode=OFF")
        conn.execute("PRAGMA synchronous=OFF")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA cache_size=-262144")  # approx 256 MiB

        trigram_supported = _supports_trigram(conn)
        if not trigram_supported and not allow_no_trigram:
            raise RuntimeError(
                "This Python/SQLite build does not expose the FTS5 trigram tokenizer. "
                "Use a newer SQLite/Python build; --allow-no-trigram is available only "
                "for diagnostics and is not the intended production index."
            )

        create_schema(conn, enable_trigram=trigram_supported)

        row_count = 0
        video_ids: set[str] = set()
        text_instances = 0
        kept_instances = 0
        exact_empty = 0

        # Active exact-text spans for ONE current video. Old spans are flushed
        # once they are no longer in the same/adjacent scene neighborhood.
        active: dict[str, Span] = {}
        current_video: str | None = None
        current_scene_id: str | None = None
        current_scene_order = -1
        closed_videos: set[str] = set()
        seen_scenes_in_video: set[str] = set()
        pending_insert: list[Span] = []
        inserted_spans = 0

        def flush_keys(keys: list[str]) -> None:
            nonlocal inserted_spans
            for k in keys:
                pending_insert.append(active.pop(k))
            if len(pending_insert) >= batch_spans:
                inserted_spans += _insert_spans(conn, pending_insert)
                pending_insert.clear()

        with ocr_path.open("rb") as fb:
            for line_no, raw_line in enumerate(fb, 1):
                source_sha.update(raw_line)
                if not raw_line.strip():
                    continue
                try:
                    row = json.loads(raw_line)
                except Exception as exc:
                    raise RuntimeError(f"{ocr_path}:{line_no}: invalid JSON") from exc

                _require_keys(
                    row,
                    (
                        "global_frame_id", "video_id", "scene_id", "timestamp",
                        "ocr_texts", "ocr_scores", "ocr_det_scores",
                    ),
                    line_no,
                )

                gid = int(row["global_frame_id"])
                expected_gid = row_count
                if gid != expected_gid:
                    raise RuntimeError(
                        f"row identity broken at line {line_no}: "
                        f"global_frame_id={gid}, expected={expected_gid}"
                    )

                video_id = str(row["video_id"])
                scene_id = str(row["scene_id"])
                if not scene_id:
                    raise RuntimeError(f"OCR row {line_no}: empty scene_id")
                timestamp = float(row["timestamp"])
                texts = row["ocr_texts"]
                rec_scores = row["ocr_scores"]
                det_scores = row["ocr_det_scores"]

                if not (
                    isinstance(texts, list)
                    and isinstance(rec_scores, list)
                    and isinstance(det_scores, list)
                ):
                    raise RuntimeError(f"OCR row {line_no}: OCR fields must be lists")
                if not (len(texts) == len(rec_scores) == len(det_scores)):
                    raise RuntimeError(f"OCR row {line_no}: OCR list length mismatch")

                row_count += 1
                video_ids.add(video_id)
                text_instances += len(texts)

                if current_video != video_id:
                    if current_video is not None:
                        flush_keys(list(active.keys()))
                        closed_videos.add(current_video)
                    if video_id in closed_videos:
                        raise RuntimeError(
                            f"OCR row {line_no}: video {video_id} reappeared after its "
                            "canonical GID block had ended"
                        )
                    current_video = video_id
                    current_scene_id = None
                    current_scene_order = -1
                    seen_scenes_in_video.clear()

                # Canonical scene_id is a string such as L21_V001:S00000.
                # Adjacency comes from deterministic scene transitions in canonical
                # GID order; it never depends on parsing the scene ID itself.
                if current_scene_id is None or scene_id != current_scene_id:
                    if scene_id in seen_scenes_in_video:
                        raise RuntimeError(
                            f"OCR row {line_no}: scene {scene_id} reappeared non-contiguously "
                            f"inside video {video_id}"
                        )
                    seen_scenes_in_video.add(scene_id)
                    current_scene_id = scene_id
                    current_scene_order += 1
                    stale = [
                        k
                        for k, s in active.items()
                        if s.scene_order_end < current_scene_order - 1
                    ]
                    flush_keys(stale)

                for idx, raw_text in enumerate(texts):
                    text = str(raw_text).strip()
                    if not text:
                        exact_empty += 1
                        continue
                    norm = normalize_ocr_text(text)
                    if not norm:
                        exact_empty += 1
                        continue
                    ascii_text = normalize_ascii_text(text)
                    rec = _score_float(rec_scores[idx], name="ocr_score", line_no=line_no)
                    det = _score_float(det_scores[idx], name="ocr_det_score", line_no=line_no)
                    kept_instances += 1

                    prev = active.get(norm)
                    can_merge = False
                    if prev is not None:
                        if prev.scene_order_end == current_scene_order:
                            # Within a scene, exact repeated OCR is one logical span
                            # even when the scene itself is long.
                            can_merge = True
                        elif (
                            current_scene_order == prev.scene_order_end + 1
                            and timestamp - prev.last_time <= merge_gap_sec
                        ):
                            # Exact overlay text continuing across one adjacent cut.
                            can_merge = True

                    if can_merge and prev is not None:
                        _extend_span(
                            prev,
                            scene_id=scene_id,
                            scene_order=current_scene_order,
                            gid=gid,
                            timestamp=timestamp,
                            text=text,
                            rec_score=rec,
                            det_score=det,
                        )
                    else:
                        if prev is not None:
                            flush_keys([norm])
                        active[norm] = _new_span(
                            video_id=video_id,
                            scene_id=scene_id,
                            scene_order=current_scene_order,
                            gid=gid,
                            timestamp=timestamp,
                            text=text,
                            norm=norm,
                            ascii_text=ascii_text,
                            rec_score=rec,
                            det_score=det,
                        )

                if row_count % 50_000 == 0:
                    print(
                        f"[BUILD] rows={row_count}/{EXPECTED_ROWS} "
                        f"videos={len(video_ids)} spans~={inserted_spans + len(active) + len(pending_insert)}",
                        flush=True,
                    )

        flush_keys(list(active.keys()))
        if pending_insert:
            inserted_spans += _insert_spans(conn, pending_insert)
            pending_insert.clear()

        if row_count != EXPECTED_ROWS:
            raise RuntimeError(f"OCR rows={row_count}, expected={EXPECTED_ROWS}")
        if len(video_ids) != EXPECTED_VIDEOS:
            raise RuntimeError(f"OCR videos={len(video_ids)}, expected={EXPECTED_VIDEOS}")

        # External-content FTS rebuild is deterministic from ocr_spans.
        print("[FTS] rebuilding unicode lexical index...", flush=True)
        conn.execute("INSERT INTO ocr_fts(ocr_fts) VALUES('rebuild')")
        if trigram_supported:
            print("[FTS] rebuilding character trigram index...", flush=True)
            conn.execute("INSERT INTO ocr_trigram(ocr_trigram) VALUES('rebuild')")

        span_count = int(conn.execute("SELECT count(*) FROM ocr_spans").fetchone()[0])
        fts_count = int(conn.execute("SELECT count(*) FROM ocr_fts").fetchone()[0])
        if span_count != inserted_spans or fts_count != span_count:
            raise RuntimeError(
                f"index count mismatch: spans={span_count}, inserted={inserted_spans}, "
                f"fts={fts_count}"
            )
        if trigram_supported:
            tri_count = int(conn.execute("SELECT count(*) FROM ocr_trigram").fetchone()[0])
            if tri_count != span_count:
                raise RuntimeError(
                    f"trigram count mismatch: trigram={tri_count}, spans={span_count}"
                )

        meta = {
            "schema_version": SCHEMA_VERSION,
            "source_ocr_path": str(ocr_path.resolve()),
            "source_ocr_sha256": source_sha.hexdigest(),
            "source_rows": row_count,
            "source_videos": len(video_ids),
            "source_text_instances": text_instances,
            "kept_text_instances": kept_instances,
            "empty_text_instances_skipped": exact_empty,
            "span_count": span_count,
            "merge_gap_sec": merge_gap_sec,
            "trigram_enabled": 1 if trigram_supported else 0,
            "sqlite_version": sqlite3.sqlite_version,
            "built_unix": time.time(),
        }
        write_metadata(conn, meta)

        # Integrity checks before atomic promotion.
        result = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if str(result).lower() != "ok":
            raise RuntimeError(f"SQLite integrity_check failed: {result}")

        conn.execute("ANALYZE")
        conn.execute("PRAGMA optimize")
        conn.commit()
        conn.close()

        os.replace(tmp_path, output_path)
        return meta

    except BaseException:
        try:
            conn.close()
        finally:
            tmp_path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ocr",
        type=Path,
        default=PipelinePaths(PROJECT_ROOT).ocr_full,
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=PipelinePaths(PROJECT_ROOT).ocr_search,
    )
    ap.add_argument(
        "--merge-gap-sec",
        type=float,
        default=3.0,
        help="Maximum exact-text gap when merging across immediately adjacent scenes.",
    )
    ap.add_argument("--batch-spans", type=int, default=25_000)
    ap.add_argument(
        "--allow-no-trigram",
        action="store_true",
        help="Diagnostics only. Production should keep trigram enabled.",
    )
    args = ap.parse_args(argv)

    if args.merge_gap_sec < 0:
        raise RuntimeError("--merge-gap-sec must be >= 0")
    if args.batch_spans < 1:
        raise RuntimeError("--batch-spans must be >= 1")

    print("=== BUILD OCR SEARCH INDEX ===")
    print(f"input  : {args.ocr}")
    print(f"output : {args.output}")
    print(f"merge gap across adjacent scenes: {args.merge_gap_sec:.2f}s")

    started = time.perf_counter()
    meta = build(
        ocr_path=args.ocr,
        output_path=args.output,
        merge_gap_sec=args.merge_gap_sec,
        batch_spans=args.batch_spans,
        allow_no_trigram=args.allow_no_trigram,
    )
    elapsed = time.perf_counter() - started

    print(f"elapsed           : {elapsed / 60:.2f} min")
    print(f"source instances  : {meta['source_text_instances']}")
    print(f"collapsed spans   : {meta['span_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
