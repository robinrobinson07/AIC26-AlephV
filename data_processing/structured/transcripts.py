from __future__ import annotations

import json
import logging
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


_TRANSCRIPT_DIR_CANDIDATES = ("transcribe", "transcripts", "transcript", "asr")


def _known_video_ids(data_dir: Path) -> set[str]:
    ids = set()
    kf = data_dir / "keyframes"
    if kf.exists():
        ids.update(p.name for p in kf.iterdir() if p.is_dir())
    return ids


def _canonical_video_id(json_path: Path, known_ids: set[str]) -> str:
    """Resolve paths like ``L21_a/V001.json`` to ``L21_V001`` safely."""
    stem = json_path.stem
    parent = json_path.parent.name

    candidates: List[str] = []
    if re.fullmatch(r"L\d+_V\d+", stem, flags=re.I):
        candidates.append(stem.upper())
    if re.fullmatch(r"L\d+_V\d+", parent, flags=re.I):
        candidates.append(parent.upper())

    m_parent = re.match(r"^(L\d+)(?:_[A-Za-z0-9]+)?$", parent, flags=re.I)
    m_video = re.match(r"^V(\d+)$", stem, flags=re.I)
    if m_parent and m_video:
        candidates.append(f"{m_parent.group(1).upper()}_V{int(m_video.group(1)):03d}")

    # Also support nested roots where the actual Lxx_a is one level above.
    grand = json_path.parent.parent.name
    m_grand = re.match(r"^(L\d+)(?:_[A-Za-z0-9]+)?$", grand, flags=re.I)
    if m_grand and m_video:
        candidates.append(f"{m_grand.group(1).upper()}_V{int(m_video.group(1)):03d}")

    for c in candidates:
        if c in known_ids:
            return c
    if candidates:
        return candidates[0]
    raise ValueError(f"Không suy ra được video_id từ transcript path: {json_path}")


def discover_transcript_roots(data_dir: Path, extra_roots: Sequence[Path] | None = None) -> List[Path]:
    roots: List[Path] = []
    for name in _TRANSCRIPT_DIR_CANDIDATES:
        p = data_dir / name
        if p.exists():
            roots.append(p)
    if extra_roots:
        roots.extend(Path(p) for p in extra_roots if Path(p).exists())
    # stable unique
    seen = set()
    out = []
    for p in roots:
        rp = p.resolve()
        if rp not in seen:
            out.append(p)
            seen.add(rp)
    return out


def ingest_transcripts(
    data_dir: Path,
    output_jsonl: Path,
    *,
    extra_roots: Sequence[Path] | None = None,
    strict: bool = False,
) -> List[Dict[str, Any]]:
    """Normalize teammate transcript JSON files while preserving their source files.

    Accepted source item format is exactly the team's current format:
    ``id, text, start_time, end_time``. The source JSON files are never modified.
    """
    known_ids = _known_video_ids(data_dir)
    roots = discover_transcript_roots(data_dir, extra_roots)
    if not roots:
        logging.warning("Không tìm thấy transcript root dưới %s", data_dir)
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        output_jsonl.write_text("", encoding="utf-8")
        return []

    rows: List[Dict[str, Any]] = []
    seen = set()
    for root in roots:
        for path in sorted(root.rglob("*.json")):
            try:
                video_id = _canonical_video_id(path, known_ids)
                payload = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(payload, list):
                    raise ValueError("root JSON phải là list")
                for idx, item in enumerate(payload):
                    if not isinstance(item, dict):
                        continue
                    text = str(item.get("text", "")).strip()
                    if not text:
                        continue
                    start = float(item.get("start_time", item.get("start", 0.0)))
                    end = float(item.get("end_time", item.get("end", start)))
                    if end < start:
                        start, end = end, start
                    source_id = item.get("id", idx + 1)
                    key = (video_id, round(start, 3), round(end, 3), text)
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append(
                        {
                            "video_id": video_id,
                            "segment_id": int(source_id) if str(source_id).isdigit() else idx + 1,
                            "text": text,
                            "start_time": start,
                            "end_time": end,
                            "mid_time": (start + end) / 2.0,
                            "source_path": str(path),
                        }
                    )
            except Exception as exc:
                if strict:
                    raise
                logging.warning("Bỏ qua transcript %s: %s", path, exc)

    rows.sort(key=lambda x: (x["video_id"], x["start_time"], x["segment_id"]))
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(output_jsonl, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    logging.info("Transcript normalized: %d segments", len(rows))
    return rows


def write_transcripts_sqlite(rows: Iterable[Dict[str, Any]], db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS transcripts")
    cur.execute(
        """CREATE TABLE transcripts(
            transcript_id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id TEXT NOT NULL,
            segment_id INTEGER,
            text TEXT NOT NULL,
            start_time REAL NOT NULL,
            end_time REAL NOT NULL,
            mid_time REAL NOT NULL,
            source_path TEXT
        )"""
    )
    cur.executemany(
        "INSERT INTO transcripts(video_id, segment_id, text, start_time, end_time, mid_time, source_path) VALUES(?,?,?,?,?,?,?)",
        [
            (
                r["video_id"], r["segment_id"], r["text"], r["start_time"], r["end_time"], r["mid_time"], r.get("source_path")
            )
            for r in rows
        ],
    )
    cur.execute("CREATE INDEX idx_transcripts_video_time ON transcripts(video_id, mid_time)")
    conn.commit()
    conn.close()
