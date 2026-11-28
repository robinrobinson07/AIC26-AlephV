from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


def query_text_sha256(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def _normalize_video_id(value: Any) -> str:
    video_id = str(value or "").strip()
    if video_id.lower().endswith(".mp4"):
        video_id = video_id[:-4]
    return video_id


def _canonical_int(value: Any) -> int:
    # int() rejects embedded spaces like "25 300" and normalizes surrounding whitespace.
    return int(str(value).strip())


def _normalize_answer(value: Any) -> str:
    # Generated VLM answers should be semantic content, not formatting whitespace.
    # Keep internal punctuation/text exactly, but remove accidental leading/trailing whitespace.
    answer = str(value if value is not None else "").strip()
    if len(answer) > 100:
        answer = answer[:100]
    return answer


def _answer_field(answer: str) -> str:
    # BTC explicitly allows quoting every Q&A answer; doing so is the safest canonical form.
    return '"' + answer.replace('"', '""') + '"'


def _write_lines(path: Path, lines: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # LF is explicitly accepted by BTC. Match the human-facing BTC examples: comma + one space.
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8", newline="")


def infer_query_type(path: Path) -> str:
    name = path.stem.lower()
    for kind in ("trake", "qa", "kis"):
        if name.endswith("-" + kind) or name.endswith("_" + kind) or kind in name.split("-"):
            return kind
    raise ValueError(f"Không suy ra query type từ filename: {path.name}")


def write_kis_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    """Write BTC-example-style KIS CSV: ``video_id, frame_id``."""
    lines: List[str] = []
    for row in rows[:100]:
        video_id = _normalize_video_id(row.get("video_id"))
        if not video_id:
            continue
        frame_idx = _canonical_int(row.get("refined_frame_idx", row["frame_idx"]))
        lines.append(f"{video_id}, {frame_idx}")
    if not lines:
        raise ValueError(f"KIS submission has no valid rows: {Path(path).name}")
    _write_lines(Path(path), lines)


def write_qa_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    """Write BTC-canonical QA CSV.

    Empty answers are never emitted. BTC compares the answer as an exact string, so an
    empty third field is not a valid prediction. If every candidate is empty, fail fast
    instead of packaging a submission file that is guaranteed to be wrong/malformed.
    """
    lines: List[str] = []
    for row in rows[:100]:
        video_id = _normalize_video_id(row.get("video_id"))
        if not video_id:
            continue
        answer = _normalize_answer(row.get("answer", ""))
        if not answer:
            continue
        frame_idx = _canonical_int(row.get("refined_frame_idx", row["frame_idx"]))
        lines.append(f"{video_id}, {frame_idx}, {_answer_field(answer)}")
    if not lines:
        raise ValueError(
            f"QA submission has no non-empty answer rows: {Path(path).name}. "
            "Do not submit an empty answer; rerun/fix VQA for this query."
        )
    _write_lines(Path(path), lines)


def write_trake_csv(path: Path, rows: Sequence[Dict[str, Any]], expected_events: int) -> None:
    lines: List[str] = []
    for row in rows[:100]:
        video_id = _normalize_video_id(row.get("video_id"))
        if not video_id:
            continue
        frames = [_canonical_int(x) for x in row["frame_idxs"]]
        if len(frames) != expected_events:
            raise ValueError(f"TRAKE row có {len(frames)} frames nhưng query có {expected_events} events")
        lines.append(", ".join([video_id, *[str(x) for x in frames]]))
    if not lines:
        raise ValueError(f"TRAKE submission has no valid rows: {Path(path).name}")
    _write_lines(Path(path), lines)


def _parse_nonempty_csv_rows(path: Path) -> Tuple[List[List[str]], List[str]]:
    text = Path(path).read_text(encoding="utf-8")
    raw_lines = [line for line in text.splitlines() if line.strip()]
    rows = [row for row in csv.reader(io.StringIO("\n".join(raw_lines)), skipinitialspace=True) if any(str(x).strip() for x in row)]
    return rows, raw_lines


def cached_csv_is_valid(path: Path, kind: str, expected_events: Optional[int] = None) -> bool:
    """Strict BTC-format check for resumable per-query CSVs.

    This intentionally rejects old QA cache files with empty answers. Canonical output
    follows the BTC examples using one space after each delimiter (``video, frame``).
    """
    path = Path(path)
    if not path.exists() or not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        rows, raw_lines = _parse_nonempty_csv_rows(path)
    except Exception:
        return False
    if not rows or len(rows) > 100:
        return False
    kind = str(kind).lower().strip()
    if kind == "kis":
        expected_cols = 2
    elif kind == "qa":
        expected_cols = 3
    elif kind == "trake":
        if expected_events is None or int(expected_events) < 1:
            return False
        expected_cols = 1 + int(expected_events)
    else:
        return False

    for row in rows:
        if len(row) != expected_cols:
            return False
        video_id = str(row[0])
        if not video_id or video_id != video_id.strip() or video_id.lower().endswith(".mp4"):
            return False
        try:
            if kind == "trake":
                for value in row[1:]:
                    if str(value) != str(value).strip():
                        return False
                    _canonical_int(value)
            else:
                if str(row[1]) != str(row[1]).strip():
                    return False
                _canonical_int(row[1])
        except Exception:
            return False
        if kind == "qa":
            answer = str(row[2])
            if not answer.strip() or len(answer) > 100:
                return False

    # Enforce the exact canonical delimiter formatting for numeric-only KIS/TRAKE.
    # QA may legally contain comma+space *inside a quoted answer*, so validate it via
    # canonical re-serialization instead of a blind substring check.
    try:
        if kind == "kis":
            expected_lines = [f"{_normalize_video_id(r[0])}, {_canonical_int(r[1])}" for r in rows]
        elif kind == "trake":
            expected_lines = [", ".join([_normalize_video_id(r[0]), *[str(_canonical_int(x)) for x in r[1:]]]) for r in rows]
        else:
            expected_lines = [
                f"{_normalize_video_id(r[0])}, {_canonical_int(r[1])}, {_answer_field(_normalize_answer(r[2]))}"
                for r in rows
            ]
        if raw_lines != expected_lines:
            return False
    except Exception:
        return False
    return True


def repair_cached_csv_format(path: Path, kind: str, expected_events: Optional[int] = None) -> bool:
    """Repair formatting-only stale caches without rerunning retrieval/Gemini.

    Returns True iff the file can be losslessly converted to current BTC-canonical form.
    QA rows with an empty answer are *not* repairable and return False.
    """
    path = Path(path)
    if not path.exists() or not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        rows, _ = _parse_nonempty_csv_rows(path)
        if not rows or len(rows) > 100:
            return False
        kind = str(kind).lower().strip()
        normalized: List[Dict[str, Any]] = []
        if kind == "kis":
            for r in rows:
                if len(r) != 2:
                    return False
                normalized.append({"video_id": _normalize_video_id(r[0]), "frame_idx": _canonical_int(r[1])})
            write_kis_csv(path, normalized)
        elif kind == "qa":
            for r in rows:
                if len(r) != 3 or not _normalize_answer(r[2]):
                    return False
                normalized.append({
                    "video_id": _normalize_video_id(r[0]),
                    "frame_idx": _canonical_int(r[1]),
                    "answer": _normalize_answer(r[2]),
                })
            write_qa_csv(path, normalized)
        elif kind == "trake":
            if expected_events is None or int(expected_events) < 1:
                return False
            for r in rows:
                if len(r) != 1 + int(expected_events):
                    return False
                normalized.append({
                    "video_id": _normalize_video_id(r[0]),
                    "frame_idxs": [_canonical_int(x) for x in r[1:]],
                })
            write_trake_csv(path, normalized, expected_events=int(expected_events))
        else:
            return False
        return cached_csv_is_valid(path, kind, expected_events)
    except Exception:
        return False


def load_submission_cache_manifest(path: Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"version": 1, "queries": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("manifest is not an object")
        if not isinstance(data.get("queries"), dict):
            data["queries"] = {}
        data.setdefault("version", 1)
        return data
    except Exception:
        return {"version": 1, "queries": {}}


def save_submission_cache_manifest(path: Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def package_submission(submission_dir: Path, zip_path: Path, include_names: Optional[Sequence[str]] = None) -> Path:
    """Create a ZIP whose top-level entry is exactly ``submission/``.

    ``include_names`` lets resumable submission runs keep older cached CSVs on
    disk while packaging only the queries selected for the current run.
    """
    if submission_dir.name != "submission":
        raise ValueError("Thư mục đầu vào phải có tên submission")
    include: Optional[Set[str]] = None
    if include_names is not None:
        include = {Path(str(x)).name for x in include_names}
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(submission_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(submission_dir)
            if include is not None and rel.parts and rel.parts[0] not in include:
                continue
            zf.write(p, Path("submission") / rel)
    return zip_path


def validate_submission_zip(zip_path: Path) -> List[str]:
    """Strict final guard against spending one of BTC's limited submission attempts."""
    errors: List[str] = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        files = [n for n in names if not n.endswith("/")]
        if not files or any(not n.startswith("submission/") for n in files):
            errors.append("ZIP phải có thư mục top-level submission/ và mọi file phải nằm bên trong đó")
        if any(not n.startswith("submission/") for n in files):
            errors.append("Mọi file phải nằm bên trong submission/")
        for n in files:
            if n.endswith(".xlsx") or n.endswith(".xls"):
                errors.append(f"Không được có Excel file: {n}")
                continue
            if not n.endswith(".csv"):
                errors.append(f"Chỉ được đóng gói file .csv trong submission/: {n}")
                continue
            data = zf.read(n)
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                errors.append(f"CSV không phải UTF-8: {n}")
                continue
            raw_lines = [x for x in text.splitlines() if x.strip()]
            if not raw_lines:
                errors.append(f"{n} rỗng")
                continue
            if len(raw_lines) > 100:
                errors.append(f"{n} có {len(raw_lines)} dòng > 100")
                continue
            try:
                rows = list(csv.reader(io.StringIO("\n".join(raw_lines)), skipinitialspace=True))
            except Exception as exc:
                errors.append(f"CSV parse lỗi {n}: {exc}")
                continue
            kind = infer_query_type(Path(n))
            for i, row in enumerate(rows, start=1):
                if kind == "kis":
                    if len(row) != 2:
                        errors.append(f"{n} dòng {i}: KIS phải có đúng 2 cột")
                        continue
                    if raw_lines[i - 1] != f"{_normalize_video_id(row[0])}, {_canonical_int(row[1])}":
                        errors.append(f"{n} dòng {i}: KIS phải khớp format BTC video_id, frame_id")
                elif kind == "qa":
                    if len(row) != 3:
                        errors.append(f"{n} dòng {i}: QA phải có đúng 3 cột")
                        continue
                    answer = _normalize_answer(row[2])
                    if not answer:
                        errors.append(f"{n} dòng {i}: QA answer không được rỗng")
                        continue
                    if len(answer) > 100:
                        errors.append(f"{n} dòng {i}: QA answer dài hơn 100 ký tự")
                    expected = f"{_normalize_video_id(row[0])}, {_canonical_int(row[1])}, {_answer_field(answer)}"
                    if raw_lines[i - 1] != expected:
                        errors.append(f"{n} dòng {i}: QA chưa khớp format BTC video_id, frame_id, \"answer\"")
                elif kind == "trake":
                    if len(row) < 3:
                        errors.append(f"{n} dòng {i}: TRAKE phải có video_id và ít nhất 2 frame IDs")
                        continue
                    expected = ", ".join([_normalize_video_id(row[0]), *[str(_canonical_int(x)) for x in row[1:]]])
                    if raw_lines[i - 1] != expected:
                        errors.append(f"{n} dòng {i}: TRAKE phải khớp format BTC với một khoảng trắng sau mỗi dấu phẩy")
                video_id = _normalize_video_id(row[0]) if row else ""
                if not video_id:
                    errors.append(f"{n} dòng {i}: thiếu video_id")
                elif video_id.lower().endswith(".mp4"):
                    errors.append(f"{n} dòng {i}: video_id không được có .mp4")
                try:
                    if kind == "trake":
                        for x in row[1:]:
                            _canonical_int(x)
                    elif len(row) >= 2:
                        _canonical_int(row[1])
                except Exception:
                    errors.append(f"{n} dòng {i}: Frame ID phải là số nguyên")
    return errors


def write_raw_kis_csv(path: Path, rows: Sequence[dict], max_rows: int = 100) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        for row in rows[:max_rows]:
            f.write(f"{_normalize_video_id(row['video_id'])}, {int(row['raw_frame_idx'])}\n")


def _quote_answer(answer: str) -> str:
    answer = str(answer or "").replace("\r", " ").replace("\n", " ").strip()
    if not answer:
        raise ValueError("QA answer must not be empty")
    answer = answer[:100]
    return _answer_field(answer)


def write_raw_qa_csv(path: Path, rows: Sequence[dict], max_rows: int = 100) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        for row in rows[:max_rows]:
            f.write(f"{_normalize_video_id(row['video_id'])}, {int(row['raw_frame_idx'])}, {_quote_answer(row['answer'])}\n")


def write_raw_trake_csv(path: Path, rows: Sequence[dict], event_count: int, max_rows: int = 100) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        for row in rows[:max_rows]:
            frames = list(row.get("raw_frame_ids") or [])
            if len(frames) != int(event_count):
                raise ValueError(f"TRAKE expected {event_count} frames, got {len(frames)}")
            f.write(_normalize_video_id(row["video_id"]) + ", " + ", ".join(str(int(x)) for x in frames) + "\n")
