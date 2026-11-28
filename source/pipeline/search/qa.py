from __future__ import annotations

import bisect
import json
import math
import re
from pathlib import Path
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from data_processing.video.frames import load_video_catalog, write_dense_window_jpegs
from .vlm_backends import create_vlm_backend
from .qa_evidence import make_image_grid, QAQueryAnalyzer
from .query import build_query_spec
from .index import RetrievalIndex

from source.pipeline.paths import PipelinePaths


QA_ENGINE_VERSION = "submission-scout-timeout"


def _json_answer(raw: str) -> Dict[str, Any]:
    """Parse QA controller output, including truncated local-model JSON.

    Critical rule:
      structured-looking malformed output must NEVER fall through to the
      free-text-answer path.  A fragment such as
      `{"status":"irrelevant",`
      is controller metadata, not an answer.
    """
    text = str(raw or "").strip()
    if not text:
        return {
            "answer": "",
            "confidence": 0.0,
            "relevant": False,
            "source": "none",
            "evidence_cell": "",
            "reason": "empty VLM response",
            "status": "need_more_evidence",
            "request": "expand_temporal",
        }

    # Strip common markdown fences without changing the payload itself.
    fenced = re.sub(
        r"^\s*```(?:json)?\s*|\s*```\s*$",
        "",
        text,
        flags=re.I | re.S,
    ).strip()

    def normalize(data: Dict[str, Any]) -> Dict[str, Any]:
        source = str(data.get("source", "") or "").strip().lower()
        if source not in {"visual", "ocr", "asr", "mixed", "none"}:
            source = "mixed" if data.get("relevant", True) else "none"

        answer = str(data.get("answer", "") or "").strip()[:600]

        status = str(data.get("status", "") or "").strip().lower()
        if status not in {"answer", "need_more_evidence", "irrelevant"}:
            if answer:
                status = "answer"
            elif bool(data.get("relevant", True)):
                status = "need_more_evidence"
            else:
                status = "irrelevant"

        request = str(data.get("request", "") or "").strip().lower()
        if request not in {
            "none",
            "expand_temporal",
            "event_dense",
            "scope_scan",
            "whole_video_sparse",
            "lexical_scan",
        }:
            request = (
                "expand_temporal"
                if status == "need_more_evidence"
                else "none"
            )

        relevant = bool(data.get("relevant", status != "irrelevant"))
        if status == "irrelevant":
            relevant = False

        return {
            "answer": answer,
            "confidence": float(data.get("confidence", 0.0) or 0.0),
            "relevant": relevant,
            "source": source,
            "evidence_cell": str(
                data.get("evidence_cell", "") or ""
            ).strip()[:32],
            "reason": str(data.get("reason", "") or "").strip()[:300],
            "status": status,
            "request": request,
        }

    # Complete JSON.
    try:
        direct = json.loads(fenced)
        if isinstance(direct, dict):
            return normalize(direct)
    except Exception:
        pass

    m = re.search(r"\{.*\}", fenced, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict):
                return normalize(data)
        except Exception:
            pass

    # Salvage useful fields from truncated JSON.
    structured_looking = bool(
        fenced.startswith("{")
        or re.search(
            r'["\'](?:status|request|answer|confidence|relevant|source)["\']\s*:',
            fenced,
            re.I,
        )
    )

    if structured_looking:
        def grab_string(name: str) -> str:
            mm = re.search(
                rf'["\']{re.escape(name)}["\']\s*:\s*["\']([^"\']*)',
                fenced,
                re.I,
            )
            return mm.group(1).strip() if mm else ""

        def grab_number(name: str) -> float:
            mm = re.search(
                rf'["\']{re.escape(name)}["\']\s*:\s*(-?\d+(?:\.\d+)?)',
                fenced,
                re.I,
            )
            return float(mm.group(1)) if mm else 0.0

        def grab_bool(name: str):
            mm = re.search(
                rf'["\']{re.escape(name)}["\']\s*:\s*(true|false)',
                fenced,
                re.I,
            )
            return (
                mm.group(1).lower() == "true"
                if mm
                else None
            )

        partial: Dict[str, Any] = {
            "status": grab_string("status"),
            "request": grab_string("request"),
            "answer": grab_string("answer"),
            "confidence": grab_number("confidence"),
            "source": grab_string("source"),
            "evidence_cell": grab_string("evidence_cell"),
            "reason": "truncated/malformed JSON salvaged",
        }
        rel = grab_bool("relevant")
        if rel is not None:
            partial["relevant"] = rel

        out = normalize(partial)
        # If there is no actual answer, do not let malformed JSON masquerade as
        # a free-text answer.
        if not out["answer"] and out["status"] == "answer":
            out["status"] = "need_more_evidence"
            out["request"] = "expand_temporal"
            out["relevant"] = True
        return out

    # True free-text output is accepted only when it does NOT resemble JSON.
    first = fenced.splitlines()[0].strip().strip('"')[:600]
    return {
        "answer": first,
        "confidence": 0.0,
        "relevant": bool(first),
        "source": "mixed" if first else "none",
        "evidence_cell": "",
        "reason": "non-JSON free-text VLM response",
        "status": "answer" if first else "need_more_evidence",
        "request": "none" if first else "expand_temporal",
    }


@dataclass(frozen=True)
class EvidencePlan:
    """General QA plan expressed as reusable evidence operations.

    It does not select a hard-coded QA strategy.  Every question runs through
    the same bounded primitives: LOCATE -> OBSERVE -> READ -> AGGREGATE -> VERIFY.
    """

    answer_type: str
    answer_format: str
    target: str
    operations: List[str]
    evidence_priority: List[str]
    aggregation: str
    temporal_scope: Dict[str, Any]
    max_rounds: int = 3
    verify_threshold: float = 0.62

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_FIRST_SECONDS_RE = re.compile(
    r"\b(?:trong\s+)?(?:các\s+)?(?P<n>\d+(?:[.,]\d+)?)\s*giây\s+đầu(?:\s+tiên)?\b",
    re.I,
)
_RANGE_VALUES_RE = re.compile(
    r"\b(?:các\s+)?số\s+từ\s+(?P<a>\d+)\s*(?:-|–|đến|tới)\s*(?P<b>\d+)\b",
    re.I,
)


def _answer_target(question: str) -> str:
    raw = " ".join(str(question or "").split())
    if not raw:
        return ""
    # Last interrogative sentence is usually the requested answer target.
    parts = [x.strip() for x in re.split(r"(?<=[?.!])\s+", raw) if x.strip()]
    tail = parts[-1] if parts else raw
    if len(tail) > 220:
        tail = tail[-220:]
    return tail



def _answer_format(question: str, answer_type: str, aggregation: str) -> str:
    q = re.sub(r"\s+", " ", str(question or "").strip()).casefold()
    if re.search(r"\b(?:chỉ\s+ghi|đáp\s+án\s+chỉ\s+ghi)\s+1\s+chữ\s+số\b", q):
        return "single_digit"
    if aggregation == "exact_text":
        return "exact_text"
    if re.search(r"\b(?:số\s+và\s+đơn\s+vị|trọng\s+lượng|bao\s+nhiêu\s*(?:g|kg|ml|l|muỗng|thìa))\b", q):
        return "quantity_with_unit"
    if answer_type in {"read_number", "count"}:
        return "number"
    return "short_text"


def _normalize_answer_format(answer: str, answer_format: str) -> str:
    text = str(answer or "").strip()
    if not text:
        return text
    if answer_format == "single_digit":
        digits = re.findall(r"(?<!\d)(\d)(?!\d)", text)
        if len(digits) == 1:
            return digits[0]
    return text


def _build_evidence_plan(
    question: str,
    qa_plan,
    spec,
    anchors: Sequence[str],
) -> EvidencePlan:
    q = " ".join(str(question or "").strip().split())
    ql = q.casefold()

    # Evidence priority is a preference only.  All three channels remain
    # available to the same general controller.
    if qa_plan.answer_type in {"read_number", "read_text"}:
        priority = ["ocr", "visual", "asr"]
    elif qa_plan.answer_type in {"identify", "free_short"}:
        priority = ["asr", "ocr", "visual"]
    elif qa_plan.answer_type == "count":
        textual_count = bool(
            re.search(
                r"(?:"
                r"theo\s+nội\s+dung|"
                r"bài\s+giảng|"
                r"phỏng\s+vấn|"
                r"được\s+nhắc\s+đến|"
                r"gồm\s+bao\s+nhiêu\s+(?:tỉnh|thành)|"
                r"bao\s+nhiêu\s+(?:tỉnh|thành)"
                r")",
                ql,
            )
        )
        priority = (
            ["asr", "ocr", "visual"]
            if textual_count
            else ["visual", "ocr", "asr"]
        )
    elif qa_plan.answer_type == "attribute":
        priority = ["visual", "ocr", "asr"]
    else:
        priority = ["visual", "asr", "ocr"]

    aggregation = "single_best"
    if re.search(r"\bkhông\s+(?:được\s+)?(?:nhìn|thấy|xuất\s+hiện)\b", ql) and _RANGE_VALUES_RE.search(ql):
        aggregation = "set_difference"
    elif re.search(r"\b(?:cuối\s+cùng|giá\s+trị\s+cuối|final\s+(?:value|reading))\b", ql):
        aggregation = "last_stable"
    elif qa_plan.answer_type == "count":
        aggregation = "count"
    elif re.search(r"\b(?:hai\s+câu\s+thơ|nguyên\s+văn|chính\s+xác|exact\s+text)\b", ql):
        aggregation = "exact_text"
    elif re.search(r"\b(?:biểu\s+đồ|đồ\s+thị|chart|graph)\b", ql):
        aggregation = "structured_reasoning"
    elif (
        re.search(r"\b(?:trắc\s+nghiệm|multiple\s+choice|đáp\s+án)\b", ql)
        and re.search(r"\b(?:không\s+trùng|đều\s+chứa|thỏa\s+mãn|satisf)\b", ql)
    ):
        aggregation = "constraint_reasoning"

    temporal_scope: Dict[str, Any] = {"type": "local"}
    m = _FIRST_SECONDS_RE.search(ql)
    if m:
        temporal_scope = {
            "type": "first_seconds",
            "seconds": float(m.group("n").replace(",", ".")),
        }
    elif len(anchors) >= 2:
        temporal_scope = {
            "type": "event_sequence",
            "events": len(anchors),
        }

    operations = ["LOCATE", "OBSERVE", "READ"]
    if aggregation != "single_best":
        operations.append("AGGREGATE")
    operations.append("VERIFY")

    answer_format = _answer_format(
        question,
        str(qa_plan.answer_type),
        aggregation,
    )

    return EvidencePlan(
        answer_type=str(qa_plan.answer_type),
        answer_format=answer_format,
        target=_answer_target(question),
        operations=operations,
        evidence_priority=priority,
        aggregation=aggregation,
        temporal_scope=temporal_scope,
        max_rounds=3,
        verify_threshold=0.62,
    )


_UNKNOWN_ANSWER_RE = re.compile(
    r"^\s*(?:"
    r"không\s+xác\s+định|"
    r"không\s+biết|"
    r"không\s+rõ|"
    r"unknown|"
    r"cannot\s+determine|"
    r"not\s+determined|"
    r"n/?a"
    r")\s*[.!]?\s*$",
    re.I,
)


def _meaningful_answer(value: Any) -> bool:
    text = str(value or "").strip()
    return bool(text) and not bool(_UNKNOWN_ANSWER_RE.match(text))


def _qa_fallback_score(row: Dict[str, Any]) -> Tuple[float, ...]:
    answer = str(row.get("answer", "") or "")
    pre_answer = str(row.get("qa_preverify_answer", "") or "")
    return (
        1.0 if _meaningful_answer(answer) else 0.0,
        1.0 if _meaningful_answer(pre_answer) else 0.0,
        1.0 if bool(row.get("qa_verify_supported", False)) else 0.0,
        1.0 if str(row.get("qa_controller_status", "")).lower() == "answer" else 0.0,
        1.0 if str(row.get("qa_answer_source", "")).lower() not in {"", "none"} else 0.0,
        float(row.get("qa_preverify_confidence", 0.0) or 0.0),
        float(row.get("qa_confidence", 0.0) or 0.0),
        float(row.get("qa_verify_confidence", 0.0) or 0.0),
        float(row.get("event_fusion_support", 0.0) or 0.0),
        float(row.get("score", 0.0) or 0.0),
    )


_VI_NUMBERS = {
    "không": 0,
    "một": 1,
    "mốt": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4,
    "tư": 4,
    "năm": 5,
    "lăm": 5,
    "sáu": 6,
    "bảy": 7,
    "tám": 8,
    "chín": 9,
    "mười": 10,
    "mười một": 11,
    "mười hai": 12,
    "mười ba": 13,
    "mười bốn": 14,
    "mười lăm": 15,
    "mười sáu": 16,
    "mười bảy": 17,
    "mười tám": 18,
    "mười chín": 19,
    "hai mươi": 20,
}


def _vi_number_value(token: str) -> Optional[int]:
    t = " ".join(str(token or "").strip().lower().split())
    if re.fullmatch(r"\d{1,4}", t):
        return int(t)
    return _VI_NUMBERS.get(t)


def _normalized_evidence_text(rows: Sequence[Dict[str, Any]]) -> str:
    return "\n".join(
        str(row.get("text", "") or "").strip()
        for row in rows
        if str(row.get("text", "") or "").strip()
    )


def _fast_text_answer(
    question: str,
    evidence_plan: EvidencePlan,
    asr_rows: Sequence[Dict[str, Any]],
    ocr_rows: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Conservative direct answer extraction from nearby ASR/OCR."""
    q = " ".join(str(question or "").lower().split())
    asr_text = _normalized_evidence_text(asr_rows)
    ocr_text = _normalized_evidence_text(ocr_rows)
    evidence = "\n".join(x for x in [asr_text, ocr_text] if x).strip()
    if not evidence:
        return None

    source = "asr" if asr_text else "ocr"
    number_atom = (
        r"(?:\d{1,4}|"
        r"hai\s+mươi|mười\s+(?:một|hai|ba|bốn|lăm|năm|sáu|bảy|tám|chín)|"
        r"không|một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín|mười)"
    )

    if re.search(r"(?:bao\s+nhiêu|mấy).{0,30}(?:tỉnh|thành)", q):
        patterns = [
            rf"(?:gồm|bao\s+gồm|có)\s+(?P<n>{number_atom})\s+(?:tỉnh|thành)",
            rf"(?P<n>{number_atom})\s+(?:tỉnh|thành)\b",
        ]
        for pattern in patterns:
            m = re.search(pattern, evidence, re.I)
            if not m:
                continue
            value = _vi_number_value(m.group("n"))
            if value is None:
                continue
            return {
                "answer": str(value),
                "confidence": 0.98,
                "source": source,
                "reason": "direct province/city count in transcript/OCR",
                "evidence_text": m.group(0),
            }

    if re.search(r"(?:lớp\s+mấy|học\s+lớp|lên\s+(?:học\s+)?lớp)", q):
        m = re.search(
            rf"\blớp\s+(?P<n>{number_atom})\b",
            evidence,
            re.I,
        )
        if m:
            value = _vi_number_value(m.group("n"))
            if value is not None:
                return {
                    "answer": str(value),
                    "confidence": 0.98,
                    "source": source,
                    "reason": "direct class/grade number in transcript/OCR",
                    "evidence_text": m.group(0),
                }

    if re.search(
        r"(?:lượng|khối\s+lượng|trọng\s+lượng|nước\s+tương|bao\s+nhiêu)",
        q,
    ):
        unit = (
            r"(?:ml|mL|l|L|g|kg|gam|gram|"
            r"muỗng(?:\s+cà\s+phê|\s+canh)?|"
            r"thìa(?:\s+cà\s+phê|\s+canh)?|"
            r"chén|bát)"
        )
        m = re.search(
            rf"(?P<n>\d+(?:[.,]\d+)?)\s*(?P<u>{unit})\b",
            evidence,
            re.I,
        )
        if m:
            return {
                "answer": f"{m.group('n')} {m.group('u')}".strip(),
                "confidence": 0.96,
                "source": source,
                "reason": "direct quantity with unit in transcript/OCR",
                "evidence_text": m.group(0),
            }

    return None


def _answer_literal_supported(
    answer: str,
    asr_rows: Sequence[Dict[str, Any]],
    ocr_rows: Sequence[Dict[str, Any]],
) -> bool:
    ans = " ".join(str(answer or "").lower().split())
    if not ans:
        return False
    text = " ".join(
        _normalized_evidence_text(list(asr_rows) + list(ocr_rows))
        .lower()
        .split()
    )
    if ans in text:
        return True
    nums = re.findall(r"\d+(?:[.,]\d+)?", ans)
    return bool(nums) and all(n in text for n in nums)


class QAEngine:
    """QA Stage A+B: evidence-aware localization and answer extraction.

    Stage A:
      KIS query compiler -> broad candidate retrieval
      -> VIDEO-oriented ranking (no submission portfolio)
      -> evidence-aware temporal grid.

    Stage B:
      exact nearby ASR/OCR + ordered grid -> evidence-constrained answer VLM.

    The contact-sheet/grid behavior intentionally preserves the established
    legacy QA workflow while making cell selection aware of OCR/ASR evidence.
    """

    def __init__(
        self,
        root: Path,
        index: RetrievalIndex,
        *,
        video_catalog_path: Path | None = None,
        vlm_model: str = "gemini-lite",
        provider: str = "gemini",
        visual_language=None,
    ):
        self.root = Path(root)
        self.index = index
        self.analyzer = QAQueryAnalyzer()
        self.visual_language = visual_language
        self.last_query_spec = None
        self.last_qa_trace: Dict[str, Any] = {}
        self.vlm = create_vlm_backend(self.root, vlm_model, provider=provider)

        catalog_path = (
            Path(video_catalog_path)
            if video_catalog_path
            else PipelinePaths(self.root).processed / "videos.jsonl"
        )
        self.video_catalog = (
            load_video_catalog(catalog_path)
            if catalog_path.exists()
            else {}
        )

    @staticmethod
    def _progress(
        callback: Optional[Callable[[str, str, str], None]],
        level: str,
        stage: str,
        message: str,
    ) -> None:
        if callback is None:
            return
        try:
            callback(str(level), str(stage), str(message))
        except Exception:
            # Logging must never break retrieval.
            pass


    def _vlm_label(self) -> str:
        provider = str(
            getattr(self.vlm, "provider", "")
            or getattr(
                getattr(self.vlm, "spec", None),
                "provider",
                "",
            )
            or self.vlm.__class__.__name__
        )
        model = str(
            getattr(self.vlm, "model_name", "")
            or getattr(
                getattr(self.vlm, "spec", None),
                "model_name",
                "",
            )
            or "unknown"
        )
        return f"{provider}:{model}"


    @staticmethod
    def _plan_summary(plan: EvidencePlan) -> str:
        scope = str(plan.temporal_scope.get("type", "local"))
        return (
            f"answer={plan.answer_type}/{plan.answer_format}; aggregation={plan.aggregation}; "
            f"scope={scope}; priority={'>'.join(plan.evidence_priority)}; "
            f"ops={'→'.join(plan.operations)}"
        )

    # ------------------------------------------------------------------
    # Candidate localization
    # ------------------------------------------------------------------
    @staticmethod
    def _dedupe_videos(
        rows: Sequence[Dict[str, Any]],
        *,
        limit: int,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen = set()
        for row in rows:
            vid = str(row.get("video_id", ""))
            if not vid or vid in seen:
                continue
            seen.add(vid)
            out.append(dict(row))
            if len(out) >= int(limit):
                break
        return out

    def _retrieve_candidates(
        self,
        spec,
        *,
        raw_pool_k: int,
        candidate_k: int,
        video_pool_k: int,
    ) -> List[Dict[str, Any]]:
        """Retrieve a broad video pool without KIS submission diversification."""
        event_specs = list(getattr(spec, "event_specs", []) or [])
        if len(event_specs) >= 2:
            rows = self.index.search_event_aware(
                spec,
                raw_pool_k=max(int(raw_pool_k), 1400),
                candidate_k=max(int(candidate_k), 400),
                output_k=max(int(video_pool_k) * 4, 40),
                event_top_k=max(2500, int(raw_pool_k) * 4),
                temporal_top_videos=max(120, int(video_pool_k) * 8),
                max_per_video=8,
            )
        else:
            rows = self.index.search(
                spec,
                raw_pool_k=max(int(raw_pool_k), 700),
                candidate_k=max(int(candidate_k), 240),
                output_k=max(int(video_pool_k) * 5, 50),
                max_per_scene=1,
                max_per_video=5,
                submission_portfolio=False,
            )
        return self._dedupe_videos(rows, limit=max(1, int(video_pool_k)))

    # ------------------------------------------------------------------
    # Evidence helpers
    # ------------------------------------------------------------------
    def _nearest_gid(self, video_id: str, timestamp: float) -> int | None:
        gids = list(self.index.by_video.get(str(video_id), []) or [])
        times = list(self.index.video_times.get(str(video_id), []) or [])
        if not gids or not times:
            return None
        pos = bisect.bisect_left(times, float(timestamp))
        choices = []
        if 0 <= pos < len(gids):
            choices.append(int(gids[pos]))
        if pos - 1 >= 0:
            choices.append(int(gids[pos - 1]))
        if not choices:
            return None
        return min(
            choices,
            key=lambda gid: abs(
                float(self.index.frames[gid].timestamp) - float(timestamp)
            ),
        )

    def _sparse_context_frames(
        self,
        gid: int,
        margin_s: float,
        max_frames: int,
    ) -> List[int]:
        f = self.index.frames[int(gid)]
        ids = [
            int(i)
            for i in self.index.by_video.get(str(f.video_id), [])
            if abs(
                float(self.index.frames[int(i)].timestamp)
                - float(f.timestamp)
            )
            <= float(margin_s)
        ]
        ids.sort(key=lambda i: self.index.frames[i].timestamp)
        if len(ids) <= int(max_frames):
            return ids

        import numpy as np

        pos = np.linspace(
            0,
            len(ids) - 1,
            num=max(1, int(max_frames)),
            dtype=int,
        ).tolist()
        chosen = {ids[p] for p in pos}
        chosen.add(int(gid))
        rows = sorted(
            chosen,
            key=lambda i: self.index.frames[i].timestamp,
        )
        if len(rows) > int(max_frames):
            non_anchor = sorted(
                [i for i in rows if i != int(gid)],
                key=lambda i: abs(
                    float(self.index.frames[i].timestamp)
                    - float(f.timestamp)
                ),
            )
            rows = sorted(
                [int(gid)] + non_anchor[: max(0, int(max_frames) - 1)],
                key=lambda i: self.index.frames[i].timestamp,
            )
        return rows


    @staticmethod
    def _qa_filter_weak_asr_terms(
        terms: Sequence[str],
    ) -> List[str]:
        """Drop weak transcript anchors that are only script/category labels."""
        blocked = {
            "hán",
            "chữ hán",
            "ký tự",
            "ký tự chữ hán",
            "chữ",
            "văn bản",
            "text",
            "character",
            "characters",
        }
        out: List[str] = []
        for term in terms:
            normalized = re.sub(
                r"\s+",
                " ",
                str(term or "").strip().casefold(),
            )
            if not normalized or normalized in blocked:
                continue
            out.append(str(term).strip())
        return out


    def _event_anchors_from_scout(
        self,
        candidate: Optional[Dict[str, Any]],
        spec,
    ) -> List[Dict[str, Any]]:
        if not candidate:
            return []
        gids = [
            int(x)
            for x in list(candidate.get("event_global_frame_ids", []) or [])
        ]
        if not gids:
            return []

        supports = list(candidate.get("event_supports", []) or [])
        event_specs = list(getattr(spec, "event_specs", []) or [])
        out: List[Dict[str, Any]] = []
        for i, gid in enumerate(gids):
            if gid < 0 or gid >= len(self.index.frames):
                continue
            ev = event_specs[i] if i < len(event_specs) else None
            if isinstance(ev, dict):
                text_vi = str(ev.get("text_vi", "") or "")
                text_en = str(ev.get("text_en", "") or "")
            else:
                text_vi = str(getattr(ev, "text_vi", "") or "") if ev else ""
                text_en = str(getattr(ev, "text_en", "") or "") if ev else ""
            out.append(
                {
                    "event_index": i + 1,
                    "gid": int(gid),
                    "score": float(
                        supports[i] if i < len(supports) else 0.0
                    ),
                    "text_vi": text_vi,
                    "text_en": text_en,
                    "source": "kis_scout_temporal_path",
                }
            )
        return out


    def _event_visual_anchors_for_video(
        self,
        spec,
        video_id: str,
        *,
        max_events: int = 4,
        per_event: int = 1,
    ) -> List[Dict[str, Any]]:
        """Find the strongest frame for every planned event in one candidate video."""
        event_specs = list(
            getattr(spec, "event_specs", []) or []
        )[: max(1, int(max_events))]
        if not event_specs:
            return []

        found: List[Dict[str, Any]] = []
        used_gids = set()

        for event_idx, event in enumerate(event_specs, start=1):
            if isinstance(event, dict):
                text_vi = str(event.get("text_vi", "") or "").strip()
                text_en = str(event.get("text_en", "") or "").strip()
            else:
                text_vi = str(getattr(event, "text_vi", "") or "").strip()
                text_en = str(getattr(event, "text_en", "") or "").strip()

            if not text_vi and not text_en:
                continue

            try:
                scores, _trace = self.index.bilingual_visual_candidates(
                    [text_vi] if text_vi else [],
                    [text_en] if text_en else [],
                    raw_pool_k=5000,
                    candidate_k=1600,
                    max_per_scene=1,
                    max_per_video=20,
                )
            except Exception:
                continue

            kept = 0
            for gid, score in scores.items():
                gid = int(gid)
                if gid in used_gids:
                    continue
                frame = self.index.frames[gid]
                if str(frame.video_id) != str(video_id):
                    continue
                used_gids.add(gid)
                found.append(
                    {
                        "event_index": int(event_idx),
                        "gid": gid,
                        "score": float(score),
                        "text_vi": text_vi,
                        "text_en": text_en,
                    }
                )
                kept += 1
                if kept >= max(1, int(per_event)):
                    break

        found.sort(
            key=lambda x: (
                int(x["event_index"]),
                -float(x["score"]),
            )
        )
        return found


    def _asr_hits_for_video(
        self,
        spec,
        video_id: str,
        *,
        limit: int = 8,
    ) -> List[Dict[str, Any]]:
        """Accepted ASR hits, including weak-route diagnostics."""
        if self.index.asr_index is None:
            return []

        strong_terms = list(getattr(spec, "asr_terms", []) or [])
        weak_terms = self._qa_filter_weak_asr_terms(
            list(getattr(spec, "asr_weak_terms", []) or [])
        )
        rows: List[Dict[str, Any]] = []

        if strong_terms:
            try:
                for hit in self.index._asr_search_hits(
                    strong_terms,
                    per_term_k=120,
                ):
                    if str(hit.get("video_id", "")) != str(video_id):
                        continue
                    row = dict(hit)
                    row["route"] = "strong"
                    rows.append(row)
            except Exception:
                pass

        if weak_terms:
            try:
                for hit in self.index._asr_search_hits(
                    weak_terms,
                    per_term_k=100,
                ):
                    if str(hit.get("video_id", "")) != str(video_id):
                        continue
                    row = dict(hit)
                    row["route"] = "weak"
                    rows.append(row)
            except Exception:
                pass

        rows.sort(
            key=lambda x: (
                1 if x.get("route") == "strong" else 0,
                float(x.get("score", 0.0) or 0.0),
            ),
            reverse=True,
        )
        return rows[: max(1, int(limit))]

    def _ocr_hits_for_video(
        self,
        spec,
        video_id: str,
        *,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Production OCR search restricted to the candidate video."""
        if self.index.ocr_search is None:
            return []

        terms = []
        for route, seq in (
            ("global", list(getattr(spec, "ocr_terms", []) or [])),
            ("local", list(getattr(spec, "ocr_local_terms", []) or [])),
        ):
            for term in seq:
                term = str(term or "").strip()
                if term and all(
                    str(x[1]).casefold() != term.casefold()
                    for x in terms
                ):
                    terms.append((route, term))

        rows: List[Dict[str, Any]] = []
        for route, term in terms:
            try:
                hits = self.index.ocr_search.search_in_videos(
                    term,
                    [str(video_id)],
                    limit=max(20, int(limit) * 4),
                )
            except Exception:
                continue
            for hit in hits:
                # Use the same production precision gate as KIS.
                try:
                    effective = self.index._is_effective_ocr_hit(hit)
                except Exception:
                    effective = hit.match_kind in {"phrase", "all_terms"}
                if not effective and str(hit.match_kind) == "partial":
                    continue
                rows.append(
                    {
                        "term": term,
                        "route": route,
                        "video_id": str(hit.video_id),
                        "start_time": float(hit.start_time),
                        "end_time": float(hit.end_time),
                        "best_gid": int(hit.best_gid),
                        "text": str(hit.text),
                        "match_kind": str(hit.match_kind),
                        "coverage": float(hit.token_coverage),
                        "fuzzy": float(hit.fuzzy_similarity),
                        "score": float(hit.search_score),
                        "effective": bool(effective),
                    }
                )

        rows.sort(
            key=lambda x: (
                bool(x.get("effective", False)),
                float(x.get("score", 0.0) or 0.0),
                float(x.get("coverage", 0.0) or 0.0),
            ),
            reverse=True,
        )

        # Deduplicate nearly identical spans.
        out: List[Dict[str, Any]] = []
        seen = set()
        for row in rows:
            key = (
                str(row.get("term", "")).casefold(),
                int(row.get("best_gid", -1)),
            )
            if key in seen:
                continue
            seen.add(key)
            out.append(row)
            if len(out) >= max(1, int(limit)):
                break
        return out


    def _asr_rows_for_grid(
        self,
        video_id: str,
        grid: Dict[str, Any],
        *,
        margin_s: float,
        limit: int = 48,
    ) -> List[Dict[str, Any]]:
        """Collect transcript near informative evidence cells.

        Whole-video sparse fallback can span many minutes.  Taking the first N
        transcript rows from that huge min/max interval systematically misses
        the event anchor.  Instead, gather neighborhoods around ANCHOR/EV/OCR/
        ASR cells and only then fill with other grid times.
        """
        cells = list(grid.get("cells", []) or [])
        priority = []
        secondary = []
        for cell in cells:
            source = str(cell.get("source", "") or "")
            ts = float(cell.get("timestamp", 0.0) or 0.0)
            if (
                source == "ANCHOR"
                or source.startswith("EV")
                or source in {"OCR", "ASR", "ASR-W", "SCOPE"}
            ):
                priority.append(ts)
            elif source not in {"WIDE"}:
                secondary.append(ts)

        focus_times = []
        for ts in priority + secondary:
            if not any(abs(ts - x) < 1.0 for x in focus_times):
                focus_times.append(ts)

        # WIDE-only grid: use temporal center as a structural fallback.
        if not focus_times and cells:
            focus_times = [
                float(cells[len(cells) // 2].get("timestamp", 0.0))
            ]

        candidates: List[Tuple[float, float, Dict[str, Any]]] = []
        for row in self.index.asr_rows:
            if str(row.get("video_id", "")) != str(video_id):
                continue
            rs = float(row.get("start_time", 0.0) or 0.0)
            re_ = float(row.get("end_time", rs) or rs)
            text = str(row.get("text", "") or "").strip()
            if not text:
                continue
            mid = (rs + re_) / 2.0
            if focus_times:
                distance = min(abs(mid - t) for t in focus_times)
                if distance > float(margin_s):
                    continue
            else:
                distance = 0.0
            candidates.append(
                (
                    float(distance),
                    rs,
                    {
                        "start_time": rs,
                        "end_time": re_,
                        "text": text,
                    },
                )
            )

        candidates.sort(key=lambda x: (x[0], x[1]))
        picked = candidates[: max(1, int(limit))]
        # Display transcript chronologically after relevance selection.
        picked.sort(key=lambda x: x[1])
        return [row for _d, _s, row in picked]


    def _window_asr_rows(
        self,
        video_id: str,
        start: float,
        end: float,
        *,
        limit: int = 40,
    ) -> List[Dict[str, Any]]:
        rows = []
        for r in self.index.asr_rows:
            if str(r.get("video_id", "")) != str(video_id):
                continue
            rs = float(r.get("start_time", 0.0))
            re_ = float(r.get("end_time", rs))
            if re_ < float(start) or rs > float(end):
                continue
            text = str(r.get("text", "")).strip()
            if not text:
                continue
            rows.append(
                {
                    "start_time": rs,
                    "end_time": re_,
                    "text": text,
                }
            )
            if len(rows) >= int(limit):
                break
        return rows

    def _ocr_rows_for_gids(
        self,
        gids: Sequence[int],
        *,
        limit: int = 30,
    ) -> List[Dict[str, Any]]:
        wanted = {int(x) for x in gids}
        rows = []
        for r in self.index.ocr_rows:
            gid = int(r.get("global_frame_id", -1))
            if gid not in wanted:
                continue
            text = str(r.get("text", "")).strip()
            if not text:
                continue
            frame = self.index.frames[gid]
            rows.append(
                {
                    "global_frame_id": gid,
                    "timestamp": float(frame.timestamp),
                    "text": text,
                }
            )
            if len(rows) >= int(limit):
                break
        return rows

    # ------------------------------------------------------------------
    # Evidence-aware grid
    # ------------------------------------------------------------------
    def _dense_anchor_frames(
        self,
        gid: int,
        plan,
        *,
        max_frames: int,
        radius_override_s: float = 0.0,
    ) -> List[Tuple[int, float, Path]]:
        anchor = self.index.frames[int(gid)]
        video = self.video_catalog.get(str(anchor.video_id))
        if video is None or not Path(video.video_path).exists():
            return []

        dense_dir = (
            PipelinePaths(self.root).processed
            / "qa_dense"
            / str(anchor.video_id)
        )
        try:
            evidence = write_dense_window_jpegs(
                video,
                center_frame=int(anchor.raw_frame_idx),
                output_dir=dense_dir,
                radius_s=(
                    float(radius_override_s)
                    if float(radius_override_s) > 0
                    else min(
                        float(plan.context_margin_s),
                        10.0,
                    )
                ),
                max_frames=max(4, int(max_frames)),
            )
        except Exception:
            return []
        return list(evidence or [])


    def _scope_raw_frames(
        self,
        video_id: str,
        evidence_plan: EvidencePlan,
        *,
        max_frames: int,
    ) -> List[Tuple[int, float, Path]]:
        """Sample an explicitly requested temporal scope with one generic primitive.

        Currently the high-value deterministic scope is "first N seconds".
        Other questions fall back to event/local evidence rather than inventing
        a bespoke query strategy.
        """
        scope = dict(evidence_plan.temporal_scope or {})
        if scope.get("type") != "first_seconds":
            return []

        video = self.video_catalog.get(str(video_id))
        if video is None or not Path(video.video_path).exists() or video.fps <= 0:
            return []

        seconds = max(0.5, float(scope.get("seconds", 0.0) or 0.0))
        center_s = seconds / 2.0
        center_frame = int(round(center_s * float(video.fps)))
        out_dir = (
            PipelinePaths(self.root).processed
            / "qa_scope"
            / str(video_id)
        )
        try:
            return list(
                write_dense_window_jpegs(
                    video,
                    center_frame=center_frame,
                    output_dir=out_dir,
                    radius_s=seconds / 2.0,
                    max_frames=max(4, int(max_frames)),
                )
                or []
            )
        except Exception:
            return []

    def _whole_video_sparse_gids(
        self,
        video_id: str,
        *,
        max_frames: int,
    ) -> List[int]:
        gids = list(self.index.by_video.get(str(video_id), []) or [])
        if not gids:
            return []
        if len(gids) <= int(max_frames):
            return [int(x) for x in gids]

        import numpy as np

        pos = np.linspace(
            0,
            len(gids) - 1,
            num=max(2, int(max_frames)),
            dtype=int,
        ).tolist()
        return [int(gids[int(i)]) for i in pos]

    def _evidence_grid(
        self,
        gid: int,
        spec,
        plan,
        rank: int,
        *,
        max_frames_override: int = 0,
        margin_override: float = 0.0,
        grid_profile_override: str = "auto",
        expanded: bool = False,
        evidence_plan: Optional[EvidencePlan] = None,
        whole_video_sparse: bool = False,
        precomputed_event_anchors: Optional[
            Sequence[Dict[str, Any]]
        ] = None,
    ) -> Dict[str, Any]:
        anchor = self.index.frames[int(gid)]
        video_id = str(anchor.video_id)

        max_frames = (
            max(3, int(max_frames_override))
            if int(max_frames_override) > 0
            else max(4, int(plan.max_frames))
        )
        if expanded:
            max_frames = max(max_frames, 9)
        max_frames = min(max_frames, 12)

        margin_s = (
            float(margin_override)
            if float(margin_override) > 0
            else float(plan.context_margin_s)
        )
        profile = (
            str(grid_profile_override)
            if str(grid_profile_override) not in {"", "auto"}
            else str(plan.grid_profile)
        )

        asr_hits = self._asr_hits_for_video(spec, video_id)
        ocr_hits = self._ocr_hits_for_video(spec, video_id)

        # Canonical evidence cells. Priority:
        # anchor -> strong OCR/ASR -> weak/local lexical -> temporal context.
        cells: List[Dict[str, Any]] = []
        seen_gid = set()

        def add_gid(g: int | None, source: str, note: str = "") -> None:
            if g is None:
                return
            g = int(g)
            if g < 0 or g >= len(self.index.frames) or g in seen_gid:
                return
            fr = self.index.frames[g]
            if str(fr.video_id) != video_id:
                return
            seen_gid.add(g)
            cells.append(
                {
                    "kind": "canonical",
                    "gid": g,
                    "raw_frame_idx": int(fr.raw_frame_idx),
                    "timestamp": float(fr.timestamp),
                    "path": Path(fr.image_path),
                    "source": str(source),
                    "note": str(note),
                }
            )

        add_gid(int(gid), "ANCHOR", "retrieval anchor")

        event_anchors = [
            dict(x) for x in list(precomputed_event_anchors or [])
        ]
        if not event_anchors:
            event_anchors = self._event_visual_anchors_for_video(
                spec,
                video_id,
                max_events=4,
                per_event=1,
            )
        for ev in event_anchors:
            if len(cells) >= max_frames:
                break
            label = f"EV{int(ev['event_index'])}"
            note = str(
                ev.get("text_en")
                or ev.get("text_vi")
                or ""
            )[:90]
            add_gid(
                int(ev["gid"]),
                label,
                note,
            )

        # Explicit temporal scope (e.g. "first 16 seconds") is handled by the
        # same OBSERVE primitive rather than a hard-coded QA strategy.
        scope_frames = (
            self._scope_raw_frames(
                video_id,
                evidence_plan,
                max_frames=max_frames,
            )
            if evidence_plan is not None
            else []
        )
        for raw_idx, ts, path in scope_frames:
            if len(cells) >= max_frames:
                break
            if any(
                abs(float(c["timestamp"]) - float(ts)) < 0.30
                for c in cells
            ):
                continue
            cells.append(
                {
                    "kind": "scope_raw",
                    "gid": None,
                    "raw_frame_idx": int(raw_idx),
                    "timestamp": float(ts),
                    "path": Path(path),
                    "source": "SCOPE",
                    "note": str(
                        (evidence_plan.temporal_scope if evidence_plan else {}).get(
                            "type",
                            "scope",
                        )
                    ),
                }
            )

        if whole_video_sparse and len(cells) < max_frames:
            for sparse_gid in self._whole_video_sparse_gids(
                video_id,
                max_frames=max_frames,
            ):
                if len(cells) >= max_frames:
                    break
                add_gid(
                    int(sparse_gid),
                    "WIDE",
                    "whole-video sparse observation",
                )

        for hit in ocr_hits:
            if len(cells) >= max_frames:
                break
            add_gid(
                int(hit.get("best_gid", -1)),
                "OCR",
                f"{hit.get('term','')} · {hit.get('match_kind','')}",
            )

        for hit in asr_hits:
            if len(cells) >= max_frames:
                break
            ngid = self._nearest_gid(
                video_id,
                float(hit.get("mid_time", 0.0)),
            )
            add_gid(
                ngid,
                "ASR" if hit.get("route") == "strong" else "ASR-W",
                str(hit.get("term", "")),
            )

        # Dense raw context around event-specific anchors first.
        for ev in event_anchors:
            if len(cells) >= max_frames:
                break
            ev_dense = self._dense_anchor_frames(
                int(ev["gid"]),
                plan,
                max_frames=3 if not expanded else 5,
                radius_override_s=3.0 if not expanded else 7.0,
            )
            for raw_idx, ts, path in ev_dense:
                if len(cells) >= max_frames:
                    break
                if any(
                    abs(float(c["timestamp"]) - float(ts)) < 0.30
                    for c in cells
                ):
                    continue
                cells.append(
                    {
                        "kind": "dense_raw",
                        "gid": None,
                        "raw_frame_idx": int(raw_idx),
                        "timestamp": float(ts),
                        "path": Path(path),
                        "source": f"EV{int(ev['event_index'])}-CTX",
                        "note": "dense event context",
                    }
                )

        # Dense raw context around the global retrieval anchor.
        dense = self._dense_anchor_frames(
            int(gid),
            plan,
            max_frames=max_frames * 2,
            radius_override_s=(
                max(20.0, margin_s * 2.0)
                if expanded
                else 0.0
            ),
        )
        if dense and len(cells) < max_frames:
            # Add temporally spread dense raw cells, but don't crowd out lexical
            # evidence. They do not have canonical GIDs.
            slots = max_frames - len(cells)
            if len(dense) > slots:
                import numpy as np
                pos = np.linspace(
                    0,
                    len(dense) - 1,
                    num=slots,
                    dtype=int,
                )
                picked_dense = [dense[int(i)] for i in pos]
            else:
                picked_dense = dense
            for raw_idx, ts, path in picked_dense:
                if len(cells) >= max_frames:
                    break
                # Skip if a canonical evidence cell is essentially the same time.
                if any(
                    abs(float(c["timestamp"]) - float(ts)) < 0.35
                    for c in cells
                ):
                    continue
                cells.append(
                    {
                        "kind": "dense_raw",
                        "gid": None,
                        "raw_frame_idx": int(raw_idx),
                        "timestamp": float(ts),
                        "path": Path(path),
                        "source": "CTX",
                        "note": "dense raw context",
                    }
                )

        # If there is still room, fill with canonical temporal context.
        if len(cells) < max_frames:
            context = self._sparse_context_frames(
                int(gid),
                (
                    max(30.0, margin_s * 2.5)
                    if expanded
                    else margin_s
                ),
                max_frames=max_frames * 3,
            )
            for cg in context:
                if len(cells) >= max_frames:
                    break
                add_gid(int(cg), "CTX", "canonical context")

        # Order by time so the VLM sees a temporal sheet, while the label keeps
        # source provenance visible.
        cells.sort(key=lambda x: float(x["timestamp"]))

        paths: List[Path] = []
        labels: List[str] = []
        final_cells: List[Dict[str, Any]] = []
        for idx, cell in enumerate(cells, start=1):
            p = Path(cell["path"])
            if not p.exists():
                continue
            paths.append(p)
            label = (
                f"{cell['source']} "
                f"f={cell['raw_frame_idx']} "
                f"t={float(cell['timestamp']):.2f}s"
            )
            if cell.get("note"):
                label += f" {cell['note']}"[:80]
            labels.append(label)
            item = dict(cell)
            item["cell"] = f"F{idx}"
            item["path"] = str(p)
            final_cells.append(item)

        if not paths:
            paths = [Path(anchor.image_path)]
            labels = [
                f"ANCHOR f={anchor.raw_frame_idx} "
                f"t={float(anchor.timestamp):.2f}s"
            ]
            final_cells = [
                {
                    "cell": "F1",
                    "kind": "canonical",
                    "gid": int(gid),
                    "raw_frame_idx": int(anchor.raw_frame_idx),
                    "timestamp": float(anchor.timestamp),
                    "path": str(anchor.image_path),
                    "source": "ANCHOR",
                    "note": "fallback anchor",
                }
            ]

        grid_path = (
            PipelinePaths(self.root).processed
            / "qa_grids"
            / f"qa11_{video_id}_{anchor.raw_frame_idx}_{rank}.jpg"
        )

        high_detail = bool(
            evidence_plan is not None
            and (
                evidence_plan.answer_type in {"read_number", "read_text"}
                or evidence_plan.aggregation
                in {"exact_text", "structured_reasoning"}
            )
        )
        if high_detail:
            cols = 2
            cell_size = (640, 448)
        elif profile == "detail":
            cols = 2
            cell_size = (560, 394)
        else:
            cols = 3
            cell_size = (384, 270)

        make_image_grid(
            paths,
            grid_path,
            cols=cols,
            cell_size=cell_size,
            labels=labels,
        )

        timestamps = [float(c["timestamp"]) for c in final_cells]
        start = min(timestamps) if timestamps else float(anchor.timestamp)
        end = max(timestamps) if timestamps else float(anchor.timestamp)

        # OCR exists only on canonical sparse keyframes.
        sparse_ids = [
            int(c["gid"])
            for c in final_cells
            if c.get("gid") is not None
        ]

        return {
            "grid_path": grid_path,
            "cells": final_cells,
            "start": float(start),
            "end": float(end),
            "sparse_ids": sparse_ids,
            "asr_hits": asr_hits,
            "ocr_hits": ocr_hits,
            "event_anchors": event_anchors,
            "expanded": bool(expanded),
            "scope_frames": len(scope_frames),
            "whole_video_sparse": bool(whole_video_sparse),
            "profile": profile,
        }

    # ------------------------------------------------------------------
    # Answer extraction
    # ------------------------------------------------------------------
    @staticmethod
    def _format_asr_evidence(
        rows: Sequence[Dict[str, Any]],
        *,
        max_chars: int = 7000,
    ) -> str:
        parts = []
        total = 0
        for i, row in enumerate(rows, start=1):
            s = (
                f"A{i} [{float(row.get('start_time',0)):.2f}-"
                f"{float(row.get('end_time',0)):.2f}s] "
                f"{str(row.get('text','')).strip()}"
            )
            if total + len(s) > max_chars:
                break
            parts.append(s)
            total += len(s)
        return "\n".join(parts)

    @staticmethod
    def _format_ocr_evidence(
        rows: Sequence[Dict[str, Any]],
        *,
        max_chars: int = 5000,
    ) -> str:
        parts = []
        total = 0
        for i, row in enumerate(rows, start=1):
            ts = row.get("timestamp")
            if ts is None:
                s = f"O{i}: {str(row.get('text','')).strip()}"
            else:
                s = (
                    f"O{i} [t={float(ts):.2f}s] "
                    f"{str(row.get('text','')).strip()}"
                )
            if total + len(s) > max_chars:
                break
            parts.append(s)
            total += len(s)
        return "\n".join(parts)


    def _ask_vlm_on_grid(
        self,
        *,
        question: str,
        localization: str,
        plan,
        grid: Dict[str, Any],
        asr_window: Sequence[Dict[str, Any]],
        ocr_window: Sequence[Dict[str, Any]],
        max_new_tokens: int,
        evidence_plan: EvidencePlan,
        round_index: int = 1,
        force_nonempty: bool = False,
    ) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
        asr_text = self._format_asr_evidence(asr_window)
        ocr_text = self._format_ocr_evidence(ocr_window)

        cell_map = "\n".join(
            (
                f"{cell['cell']}: {cell['source']} "
                f"t={float(cell['timestamp']):.2f}s "
                f"frame={cell['raw_frame_idx']} "
                f"{cell.get('note','')}"
            ).strip()
            for cell in grid["cells"]
        )

        plan_json = json.dumps(
            evidence_plan.to_dict(),
            ensure_ascii=False,
            indent=2,
        )

        force_rule = ""
        if force_nonempty:
            force_rule = """
- FINAL FALLBACK MODE: answer MUST be non-empty.
- If evidence is imperfect, choose the single best-supported answer visible or
  stated in the supplied evidence and lower confidence accordingly.
- Never return an empty string. If absolutely no answer can be inferred, return
  "không xác định" with confidence 0.0.
"""

        prompt = f"""You answer an AIC video QA question from ONE candidate video.

ORIGINAL QUESTION:
<<<{question}>>>

LOCALIZATION DESCRIPTION USED TO FIND THIS VIDEO:
{localization}

ANSWER-TYPE INSTRUCTION:
{plan.answer_instruction}

GENERAL EVIDENCE PLAN:
{plan_json}

OUTPUT FORMAT REQUIREMENT:
{evidence_plan.answer_format}

CONTROLLER ROUND:
{int(round_index)} / {int(evidence_plan.max_rounds)}

ORDERED GRID CELL MAP:
{cell_map}

ASR EVIDENCE FROM THIS VIDEO/WINDOW:
{asr_text or '(none)'}

OCR EVIDENCE FROM GRID / MATCHED SPANS:
{ocr_text or '(none)'}

EVIDENCE RULES:
- The grid is an ordered temporal contact sheet. Read F1..Fn by timestamp.
- EV1/EV2/etc are event-specific visual anchors from the question sequence.
- SCOPE cells come from an explicit temporal scope such as the first N seconds.
- WIDE cells are sparse observations across the same candidate video.
- Grid labels explicitly mark ANCHOR / EV# / SCOPE / WIDE / OCR / ASR / ASR-W / CTX provenance.
- ASR and OCR are evidence, not truth by default. Ignore unrelated transcript/OCR.
- For a requested spoken name/fact, ASR may be primary evidence.
- For a requested visible word/number/sign, OCR + visible grid evidence may be primary.
- For count/color/action/object questions, visual evidence is primary.
- Do not answer from outside knowledge or from the wording of the question alone.
- Do not convert a localization clue into the answer unless the evidence itself supports it.
- If the candidate video does not contain enough answer-bearing evidence,
  relevant=false and answer="".
- Apply the evidence plan's aggregation operation when present:
  * last_stable: use the last stable reading supported across ordered evidence.
  * set_difference: collect observed candidate values across the requested scope,
    then return the missing value(s).
  * count: count only requested targets and obey exclusions.
  * exact_text: preserve wording; do not paraphrase.
  * structured_reasoning: read the supplied chart/map/table evidence, not outside knowledge.
  * constraint_reasoning: solve only the explicit constraints visible/stated in the supplied evidence.
- For answer_format=single_digit, output exactly one digit and nothing else in answer.
- For answer_format=quantity_with_unit, preserve the visible/spoken number and unit.
- Keep ordinary short answers concise.
- For aggregation=exact_text, preserve the complete requested text and allow up
  to 600 characters; do not truncate or paraphrase it.

EVIDENCE CONTROLLER:
- If the current evidence is sufficient, status="answer", request="none".
- If the likely video is useful but answer-bearing evidence is missing, return
  status="need_more_evidence" and exactly one bounded request:
  expand_temporal | event_dense | scope_scan | whole_video_sparse | lexical_scan.
- If this candidate video is clearly wrong, status="irrelevant".
- Do not invent a new tool/request name.
{force_rule}

Return JSON ONLY:
{{"status":"answer|need_more_evidence|irrelevant",
  "request":"none|expand_temporal|event_dense|scope_scan|whole_video_sparse|lexical_scan",
  "answer":"short answer","confidence":0.0,"relevant":true,
  "source":"visual|ocr|asr|mixed|none",
  "evidence_cell":"F# or empty",
  "reason":"brief evidence reason"}}
"""
        raw, metrics = self.vlm.answer(
            Path(grid["grid_path"]),
            prompt,
            max_new_tokens=max(32, int(max_new_tokens)),
        )
        parsed = _json_answer(raw)
        parsed["answer"] = _normalize_answer_format(
            parsed.get("answer", ""),
            evidence_plan.answer_format,
        )
        if force_nonempty and not parsed["answer"]:
            parsed["answer"] = "không xác định"
            parsed["confidence"] = 0.0
            parsed["relevant"] = False
            parsed["source"] = "none"
            parsed["reason"] = parsed["reason"] or "forced non-empty fallback"
            parsed["status"] = "answer"
            parsed["request"] = "none"
        return parsed, raw, metrics



    def _verify_candidate_answer(
        self,
        *,
        question: str,
        candidate_answer: str,
        evidence_plan: EvidencePlan,
        grid: Dict[str, Any],
        asr_window: Sequence[Dict[str, Any]],
        ocr_window: Sequence[Dict[str, Any]],
        max_new_tokens: int,
    ) -> Tuple[bool, float, str, str, Dict[str, Any]]:
        """Independent bounded VERIFY primitive over the same acquired evidence."""
        asr_text = self._format_asr_evidence(asr_window, max_chars=4500)
        ocr_text = self._format_ocr_evidence(ocr_window, max_chars=3500)
        cell_map = "\\n".join(
            (
                f"{cell['cell']}: {cell['source']} "
                f"t={float(cell['timestamp']):.2f}s "
                f"frame={cell['raw_frame_idx']}"
            )
            for cell in grid["cells"]
        )

        prompt = f"""Verify a candidate answer using ONLY the supplied AIC video evidence.

QUESTION:
<<<{question}>>>

CANDIDATE ANSWER:
<<<{candidate_answer}>>>

EVIDENCE PLAN:
{json.dumps(evidence_plan.to_dict(), ensure_ascii=False)}

GRID CELLS:
{cell_map}

ASR:
{asr_text or '(none)'}

OCR:
{ocr_text or '(none)'}

Return JSON ONLY:
{{"supported":true,"confidence":0.0,
  "answer":"same answer or evidence-supported correction",
  "reason":"brief reason"}}

Rules:
- No outside knowledge.
- For exact_text preserve evidence wording.
- For numeric/quantity answers preserve requested unit/format when visible.
- If evidence does not support the candidate, supported=false.
"""
        raw, metrics = self.vlm.answer(
            Path(grid["grid_path"]),
            prompt,
            max_new_tokens=max(64, min(int(max_new_tokens), 128)),
        )

        m = re.search(r"\\{.*\\}", str(raw or ""), re.S)
        if not m:
            return False, 0.0, str(candidate_answer), "non-JSON verifier", metrics

        try:
            data = json.loads(m.group(0))
        except Exception:
            return False, 0.0, str(candidate_answer), "invalid verifier JSON", metrics

        corrected = str(data.get("answer", "") or "").strip()[:600]
        return (
            bool(data.get("supported", False)),
            float(data.get("confidence", 0.0) or 0.0),
            corrected or str(candidate_answer),
            str(data.get("reason", "") or "").strip()[:240],
            metrics,
        )


    def answer(
        self,
        question: str,
        *,
        use_llm_plan: bool = False,
        raw_pool_k: int = 700,
        candidate_k: int = 240,
        candidate_tries: int = 3,
        adaptive_max_tries: int = 4,
        video_pool_k: int = 12,
        return_attempted: bool = False,
        dense_rescan: bool = True,
        grid_profile: str = "auto",
        max_frames: int = 0,
        context_margin_s: float = 0.0,
        max_new_tokens: int = 0,
        prebuilt_spec=None,
        scout_rows: Optional[Sequence[Dict[str, Any]]] = None,
        progress_callback: Optional[
            Callable[[str, str, str], None]
        ] = None,
    ) -> List[Dict[str, Any]]:
        del dense_rescan  # evidence grid always includes dense context when available

        self._progress(
            progress_callback,
            "INFO",
            "START",
            f"query started: {str(question)[:180]}",
        )

        localization = self.analyzer.localization_text(question)
        anchors = self.analyzer.localization_anchors(question)
        plan = self.analyzer.analyze(question)

        self._progress(
            progress_callback,
            "STEP",
            "PLAN",
            (
                f"deterministic answer_type={plan.answer_type}; "
                f"visual anchors={len(anchors)}"
            ),
        )
        if prebuilt_spec is None:
            self._progress(
                progress_callback,
                "STEP",
                "RETRIEVE",
                "compiling localization query with Gemini planner...",
            )
            spec = build_query_spec(
                self.root,
                localization,
                use_llm=use_llm_plan,
                visual_language=self.visual_language,
            )
        else:
            spec = prebuilt_spec
            self._progress(
                progress_callback,
                "SUCCESS",
                "SCOUT",
                "reusing QuerySpec already compiled by KIS QA Scout",
            )
        self.last_query_spec = spec
        evidence_plan = _build_evidence_plan(
            question,
            plan,
            spec,
            anchors,
        )

        planner_trace = dict(
            getattr(spec, "planner_trace", {}) or {}
        )
        planner_metrics = dict(
            planner_trace.get("metrics", {}) or {}
        )
        planner_model = str(
            planner_metrics.get("model_name", "")
            or planner_trace.get("model", "")
            or "deterministic/fallback"
        )
        self._progress(
            progress_callback,
            "STEP",
            "PLAN",
            self._plan_summary(evidence_plan),
        )
        self._progress(
            progress_callback,
            "INFO",
            "PLAN",
            (
                f"query_mode={getattr(spec, 'query_mode', 'unknown')}; "
                f"events={len(getattr(spec, 'event_specs', []) or [])}; "
                f"OCR={list(getattr(spec, 'ocr_terms', []) or []) + list(getattr(spec, 'ocr_local_terms', []) or [])}; "
                f"ASR={list(getattr(spec, 'asr_terms', []) or [])}; "
                f"planner_model={planner_model}"
            ),
        )

        failovers = list(planner_metrics.get("failover_attempts", []) or [])
        for failover in failovers[:5]:
            self._progress(
                progress_callback,
                "WARN",
                "LLM",
                f"planner failover: {str(failover)[:180]}",
            )

        if scout_rows:
            self._progress(
                progress_callback,
                "STEP",
                "SCOUT",
                (
                    f"reusing {len(scout_rows)} KIS-ranked frame candidates "
                    "for QA video shortlist"
                ),
            )
            candidates = self._dedupe_videos(
                scout_rows,
                limit=max(video_pool_k, candidate_tries * 3),
            )
        else:
            self._progress(
                progress_callback,
                "STEP",
                "RETRIEVE",
                "searching candidate videos...",
            )
            candidates = self._retrieve_candidates(
                spec,
                raw_pool_k=raw_pool_k,
                candidate_k=candidate_k,
                video_pool_k=max(video_pool_k, candidate_tries * 3),
            )
        self._progress(
            progress_callback,
            "SUCCESS",
            "RETRIEVE",
            f"{len(candidates)} distinct candidate video(s) retained",
        )

        if not candidates:
            self._progress(
                progress_callback,
                "ERROR",
                "RETRIEVE",
                "no candidate video found",
            )
            self.last_qa_trace = {
                "engine_version": QA_ENGINE_VERSION,
                "localization": localization,
                "anchors": anchors,
                "evidence_plan": evidence_plan.to_dict(),
                "candidate_videos": [],
            }
            return []

        out: List[Dict[str, Any]] = []
        attempted: List[Dict[str, Any]] = []

        initial_try_limit = max(1, int(candidate_tries))
        adaptive_try_limit = max(
            initial_try_limit,
            min(
                len(candidates),
                max(1, int(adaptive_max_tries)),
            ),
        )

        for rank, c in enumerate(
            candidates[:adaptive_try_limit],
            start=1,
        ):
            if rank == initial_try_limit + 1:
                self._progress(
                    progress_callback,
                    "WARN",
                    "ADAPTIVE",
                    (
                        f"initial {initial_try_limit} visual candidate(s) "
                        "did not yield a usable answer; expanding shortlist "
                        f"up to {adaptive_try_limit}"
                    ),
                )
            gid = int(c["global_frame_id"])
            anchor = self.index.frames[gid]
            self._progress(
                progress_callback,
                "STEP",
                "VIDEO",
                (
                    f"candidate #{rank}: {anchor.video_id} "
                    f"backbone_score={float(c.get('score', 0.0) or 0.0):.4f} "
                    f"fusion={float(c.get('event_fusion_support', 0.0) or 0.0):.6f} "
                    f"anchor={float(anchor.timestamp):.2f}s"
                ),
            )

            scout_event_anchors = self._event_anchors_from_scout(
                c,
                spec,
            )
            if scout_event_anchors:
                self._progress(
                    progress_callback,
                    "SUCCESS",
                    "EVENT",
                    (
                        f"reused {len(scout_event_anchors)} EV# anchor(s) "
                        "from KIS temporal path"
                    ),
                )

            grid = self._evidence_grid(
                gid,
                spec,
                plan,
                rank,
                max_frames_override=max_frames,
                margin_override=context_margin_s,
                grid_profile_override=grid_profile,
                evidence_plan=evidence_plan,
                precomputed_event_anchors=scout_event_anchors,
            )

            ev_summary = ", ".join(
                (
                    f"EV{int(x.get('event_index', 0))}="
                    f"{float(self.index.frames[int(x['gid'])].timestamp):.2f}s"
                )
                for x in grid.get("event_anchors", [])
                if int(x.get("gid", -1)) >= 0
            )
            if ev_summary:
                self._progress(
                    progress_callback,
                    "INFO",
                    "EVENT",
                    ev_summary,
                )
            self._progress(
                progress_callback,
                "STEP",
                "OBSERVE",
                (
                    f"grid={len(grid.get('cells', []))} cell(s); "
                    f"span={float(grid['start']):.2f}-{float(grid['end']):.2f}s; "
                    f"scope_cells={int(grid.get('scope_frames', 0) or 0)}"
                ),
            )

            # Text evidence covers the complete time range represented by the
            # selected grid plus the plan margin. Lexical hits elsewhere in the
            # candidate video are listed separately for diagnostics.
            margin = (
                float(context_margin_s)
                if float(context_margin_s) > 0
                else float(plan.context_margin_s)
            )
            asr_window = self._asr_rows_for_grid(
                str(anchor.video_id),
                grid,
                margin_s=max(14.0, float(margin)),
                limit=48,
            )
            ocr_window = self._ocr_rows_for_gids(
                grid["sparse_ids"],
            )

            # Add matched OCR spans even if their canonical JSONL row was not in
            # the limited window dump.
            for hit in grid["ocr_hits"]:
                ocr_window.append(
                    {
                        "timestamp": (
                            float(hit["start_time"]) + float(hit["end_time"])
                        )
                        / 2.0,
                        "text": (
                            f"[match {hit['term']} / {hit['match_kind']}] "
                            f"{hit['text']}"
                        ),
                    }
                )

            self._progress(
                progress_callback,
                "INFO",
                "READ",
                (
                    f"ASR rows={len(asr_window)}; OCR rows={len(ocr_window)}; "
                    f"matched_ASR={len(grid.get('asr_hits', []))}; "
                    f"matched_OCR={len(grid.get('ocr_hits', []))}"
                ),
            )

            fast_answer = _fast_text_answer(
                question,
                evidence_plan,
                asr_window,
                ocr_window,
            )
            if fast_answer is not None:
                normalized_fast = _normalize_answer_format(
                    str(fast_answer["answer"]),
                    evidence_plan.answer_format,
                )
                fast_row = {
                    **dict(c),
                    "global_frame_id": int(gid),
                    "video_id": str(anchor.video_id),
                    "scene_id": str(anchor.scene_id),
                    "raw_frame_idx": int(anchor.raw_frame_idx),
                    "timestamp": float(anchor.timestamp),
                    "frame_path": str(anchor.image_path),
                    "answer": str(normalized_fast),
                    "qa_confidence": float(fast_answer["confidence"]),
                    "qa_relevant": True,
                    "qa_answer_source": str(fast_answer["source"]),
                    "qa_evidence_cell": "",
                    "qa_reason": str(fast_answer["reason"]),
                    "qa_metrics": {
                        "fast_text_path": True,
                        "inference_s": 0.0,
                    },
                    "qa_raw": "",
                    "qa_retry_raw": "",
                    "qa_retry_used": False,
                    "qa_retry_metrics": {},
                    "qa_grid_cells": list(grid.get("cells", [])),
                    "qa_asr_evidence": list(asr_window),
                    "qa_ocr_evidence": list(ocr_window),
                    "qa_asr_matched_hits": list(grid.get("asr_hits", [])),
                    "qa_ocr_matched_hits": list(grid.get("ocr_hits", [])),
                    "qa_event_anchors": list(grid.get("event_anchors", [])),
                    "qa_grid_expanded": bool(grid.get("expanded", False)),
                    "qa_forced_fallback": False,
                    "qa_plan": plan.to_dict(),
                    "qa_evidence_plan": evidence_plan.to_dict(),
                    "qa_controller_status": "answer",
                    "qa_controller_request": "none",
                    "qa_verify_supported": True,
                    "qa_verify_confidence": float(fast_answer["confidence"]),
                    "qa_verify_reason": (
                        "deterministic direct-text fast path: "
                        + str(fast_answer.get("evidence_text", ""))
                    )[:300],
                    "qa_verify_metrics": {"fast_text_path": True},
                    "qa_verify_inconclusive": False,
                    "qa_preverify_answer": str(normalized_fast),
                    "qa_preverify_confidence": float(
                        fast_answer["confidence"]
                    ),
                    "qa_preverify_relevant": True,
                    "qa_fast_text_path": True,
                    "qa_adaptive_attempt": bool(rank > initial_try_limit),
                    "qa_attempt_rank": int(rank),
                }
                attempted.append(fast_row)
                out.append(fast_row)
                self._progress(
                    progress_callback,
                    "SUCCESS",
                    "FASTPATH",
                    (
                        f"direct text answer={normalized_fast!r} "
                        f"source={fast_answer['source']} "
                        f"confidence={float(fast_answer['confidence']):.2f}; "
                        "skipping visual Gemini"
                    ),
                )
                break

            token_budget = (
                int(max_new_tokens)
                if int(max_new_tokens) > 0
                else int(plan.max_new_tokens)
            )
            # Legacy QA plans used 32-48 tokens because they returned only a
            # short answer.  The evidence controller returns structured JSON, so
            # those budgets truncate before the answer/reason fields.
            token_budget = max(token_budget, 96)
            if evidence_plan.aggregation == "exact_text":
                token_budget = max(token_budget, 224)
            elif evidence_plan.aggregation == "structured_reasoning":
                token_budget = max(token_budget, 144)

            self._progress(
                progress_callback,
                "STEP",
                "LLM",
                (
                    f"round=1 sending {len(grid.get('cells', []))} cell(s) "
                    f"to {self._vlm_label()} tokens={token_budget}"
                ),
            )
            parsed, raw, metrics = self._ask_vlm_on_grid(
                question=question,
                localization=localization,
                plan=plan,
                grid=grid,
                asr_window=asr_window,
                ocr_window=ocr_window,
                max_new_tokens=token_budget,
                evidence_plan=evidence_plan,
                round_index=1,
                force_nonempty=False,
            )

            self._progress(
                progress_callback,
                "INFO",
                "LLM",
                (
                    f"round=1 status={parsed.get('status')} "
                    f"request={parsed.get('request')} "
                    f"confidence={float(parsed.get('confidence', 0.0)):.2f}; "
                    f"inference={float((metrics or {}).get('inference_s', 0.0) or 0.0):.2f}s; "
                    f"model={(metrics or {}).get('model_name', self._vlm_label())}"
                ),
            )

            retry_used = False
            retry_raw = ""
            retry_metrics: Dict[str, Any] = {}

            controller_needs_more = bool(
                parsed.get("status") == "need_more_evidence"
                or (
                    bool(parsed.get("relevant", False))
                    and not parsed.get("answer")
                )
            )

            if parsed.get("status") == "irrelevant":
                self._progress(
                    progress_callback,
                    "INFO",
                    "VIDEO",
                    (
                        f"candidate #{rank} explicitly irrelevant; "
                        "skipping expanded retry and moving to next video"
                    ),
                )

            if controller_needs_more:
                retry_used = True
                request = str(parsed.get("request", "") or "expand_temporal")
                self._progress(
                    progress_callback,
                    "WARN",
                    "EXPAND",
                    f"controller requested {request}; acquiring more evidence",
                )
                retry_grid = self._evidence_grid(
                    gid,
                    spec,
                    plan,
                    rank,
                    max_frames_override=max(max_frames, 9),
                    margin_override=max(
                        float(context_margin_s or 0.0),
                        float(plan.context_margin_s),
                    ),
                    grid_profile_override=grid_profile,
                    expanded=True,
                    evidence_plan=evidence_plan,
                    whole_video_sparse=(
                        request == "whole_video_sparse"
                    ),
                    precomputed_event_anchors=scout_event_anchors,
                )
                retry_margin = max(
                    20.0,
                    float(context_margin_s or 0.0),
                    float(plan.context_margin_s) * 2.0,
                )
                retry_asr = self._asr_rows_for_grid(
                    str(anchor.video_id),
                    retry_grid,
                    margin_s=max(20.0, float(retry_margin)),
                    limit=56,
                )
                retry_ocr = self._ocr_rows_for_gids(
                    retry_grid["sparse_ids"],
                )
                for hit in retry_grid["ocr_hits"]:
                    retry_ocr.append(
                        {
                            "timestamp": (
                                float(hit["start_time"])
                                + float(hit["end_time"])
                            )
                            / 2.0,
                            "text": (
                                f"[match {hit['term']} / {hit['match_kind']}] "
                                f"{hit['text']}"
                            ),
                        }
                    )

                self._progress(
                    progress_callback,
                    "STEP",
                    "LLM",
                    (
                        f"round=2 sending expanded {len(retry_grid.get('cells', []))} "
                        f"cell(s) to {self._vlm_label()} tokens={token_budget}"
                    ),
                )
                retry_parsed, retry_raw, retry_metrics = self._ask_vlm_on_grid(
                    question=question,
                    localization=localization,
                    plan=plan,
                    grid=retry_grid,
                    asr_window=retry_asr,
                    ocr_window=retry_ocr,
                    max_new_tokens=token_budget,
                    evidence_plan=evidence_plan,
                    round_index=2,
                    force_nonempty=False,
                )

                self._progress(
                    progress_callback,
                    "INFO",
                    "LLM",
                    (
                        f"round=2 status={retry_parsed.get('status')} "
                        f"request={retry_parsed.get('request')} "
                        f"confidence={float(retry_parsed.get('confidence', 0.0)):.2f}; "
                        f"inference={float((retry_metrics or {}).get('inference_s', 0.0) or 0.0):.2f}s; "
                        f"model={(retry_metrics or {}).get('model_name', self._vlm_label())}"
                    ),
                )

                if (
                    retry_parsed["answer"]
                    and retry_parsed["relevant"]
                ) or (
                    float(retry_parsed["confidence"])
                    > float(parsed["confidence"])
                ):
                    parsed = retry_parsed
                    raw = retry_raw
                    metrics = retry_metrics
                    grid = retry_grid
                    asr_window = retry_asr
                    ocr_window = retry_ocr


            preverify_answer = str(parsed.get("answer", "") or "")
            preverify_confidence = float(parsed.get("confidence", 0.0) or 0.0)
            preverify_relevant = bool(parsed.get("relevant", False))

            verify_supported = False
            verify_confidence = 0.0
            verify_reason = ""
            verify_metrics: Dict[str, Any] = {}
            verify_inconclusive = False

            if parsed.get("answer") and parsed.get("relevant"):
                cheap_text_verify = bool(
                    float(parsed.get("confidence", 0.0) or 0.0) >= 0.90
                    and str(parsed.get("source", "") or "").lower()
                    in {"asr", "ocr", "mixed"}
                    and _answer_literal_supported(
                        str(parsed.get("answer", "")),
                        asr_window,
                        ocr_window,
                    )
                )

                if cheap_text_verify:
                    verify_supported = True
                    verify_confidence = float(
                        parsed.get("confidence", 0.0) or 0.0
                    )
                    verified_answer = str(parsed.get("answer", ""))
                    verify_reason = (
                        "high-confidence answer is literally supported "
                        "by nearby ASR/OCR; Gemini verifier skipped"
                    )
                    verify_metrics = {
                        "cheap_text_verify": True,
                        "inference_s": 0.0,
                    }
                    self._progress(
                        progress_callback,
                        "SUCCESS",
                        "VERIFY",
                        (
                            "literal ASR/OCR support found; skipping second "
                            f"Gemini call for answer={verified_answer!r}"
                        ),
                    )
                else:
                    self._progress(
                        progress_callback,
                        "STEP",
                        "VERIFY",
                        f"verifying candidate answer={parsed['answer']!r}",
                    )
                    (
                        verify_supported,
                        verify_confidence,
                        verified_answer,
                        verify_reason,
                        verify_metrics,
                    ) = self._verify_candidate_answer(
                        question=question,
                        candidate_answer=str(parsed["answer"]),
                        evidence_plan=evidence_plan,
                        grid=grid,
                        asr_window=asr_window,
                        ocr_window=ocr_window,
                        max_new_tokens=token_budget,
                    )
                self._progress(
                    progress_callback,
                    "SUCCESS" if verify_supported else "WARN",
                    "VERIFY",
                    (
                        f"supported={verify_supported}; "
                        f"confidence={verify_confidence:.2f}; "
                        f"answer={verified_answer!r}"
                    ),
                )
                if verify_supported and verified_answer:
                    parsed["answer"] = verified_answer
                    parsed["confidence"] = max(
                        float(parsed.get("confidence", 0.0)),
                        float(verify_confidence),
                    )
                elif (
                    not verify_supported
                    and float(verify_confidence) >= 0.75
                ):
                    parsed["relevant"] = False
                else:
                    verify_inconclusive = True
                    self._progress(
                        progress_callback,
                        "WARN",
                        "VERIFY",
                        (
                            "verifier inconclusive; preserving candidate "
                            f"answer={parsed.get('answer')!r} "
                            f"(answer_conf={float(parsed.get('confidence', 0.0)):.2f})"
                        ),
                    )

            row = {
                **c,
                "answer": parsed["answer"],
                "qa_confidence": float(parsed["confidence"]),
                "qa_relevant": bool(parsed["relevant"]),
                "qa_answer_source": str(parsed["source"]),
                "qa_evidence_cell": str(parsed["evidence_cell"]),
                "qa_reason": str(parsed["reason"]),
                "qa_raw": raw,
                "qa_metrics": metrics,
                "qa_retry_used": bool(retry_used),
                "qa_retry_raw": str(retry_raw),
                "qa_retry_metrics": dict(retry_metrics or {}),
                "qa_event_anchors": list(grid.get("event_anchors", []) or []),
                "qa_grid_expanded": bool(grid.get("expanded", False)),
                "qa_forced_fallback": False,
                "qa_evidence_path": str(grid["grid_path"]),
                "qa_dense_rescan": True,
                "qa_window": [float(grid["start"]), float(grid["end"])],
                "qa_grid_cells": grid["cells"],
                "qa_grid_profile": grid["profile"],
                "qa_asr_evidence": asr_window,
                "qa_ocr_evidence": ocr_window,
                "qa_asr_matched_hits": grid["asr_hits"],
                "qa_ocr_matched_hits": grid["ocr_hits"],
                "qa_engine_version": QA_ENGINE_VERSION,
                "qa_localization_text": localization,
                "qa_localization_anchors": anchors,
                "qa_plan": plan.to_dict(),
                "qa_evidence_plan": evidence_plan.to_dict(),
                "qa_controller_status": str(parsed.get("status", "")),
                "qa_controller_request": str(parsed.get("request", "")),
                "qa_verify_supported": bool(verify_supported),
                "qa_verify_confidence": float(verify_confidence),
                "qa_verify_reason": str(verify_reason),
                "qa_verify_metrics": dict(verify_metrics or {}),
                "qa_verify_inconclusive": bool(verify_inconclusive),
                "qa_preverify_answer": preverify_answer,
                "qa_preverify_confidence": float(preverify_confidence),
                "qa_preverify_relevant": bool(preverify_relevant),
                "qa_adaptive_attempt": bool(rank > initial_try_limit),
                "qa_attempt_rank": int(rank),
            }
            attempted.append(row)

            if parsed["answer"] and parsed["relevant"]:
                out.append(row)
                # Stop early only when evidence is strong enough.
                if (
                    bool(verify_supported)
                    and float(verify_confidence) >= evidence_plan.verify_threshold
                ) or (
                    bool(verify_inconclusive)
                    and _meaningful_answer(parsed.get("answer"))
                    and float(parsed["confidence"]) >= 0.92
                    and str(parsed.get("source", "") or "").lower() != "none"
                ):
                    self._progress(
                        progress_callback,
                        "SUCCESS",
                        "ANSWER",
                        (
                            f"accepted answer={parsed['answer']!r}; "
                            f"confidence={float(parsed['confidence']):.2f}"
                        ),
                    )
                    break

            if (
                rank >= initial_try_limit
                and out
            ):
                self._progress(
                    progress_callback,
                    "INFO",
                    "ADAPTIVE",
                    (
                        f"usable answer found within initial "
                        f"{initial_try_limit} candidate(s); no further expansion"
                    ),
                )
                break

        # Submission invariant: QA answer must never be blank.
        if not out and attempted:
            fallback = max(attempted, key=_qa_fallback_score)
            fallback_gid = int(fallback["global_frame_id"])
            fallback_anchor = self.index.frames[fallback_gid]

            self._progress(
                progress_callback,
                "WARN",
                "FALLBACK",
                (
                    f"all normal candidates rejected; selected best attempted "
                    f"video={fallback_anchor.video_id} "
                    f"answer={fallback.get('answer')!r} "
                    f"preverify={fallback.get('qa_preverify_answer')!r} "
                    f"answer_conf={float(fallback.get('qa_confidence', 0.0) or 0.0):.2f}"
                ),
            )
            self._progress(
                progress_callback,
                "STEP",
                "FALLBACK",
                f"building expanded whole-video evidence for {fallback_anchor.video_id}",
            )
            fallback_scout_anchors = self._event_anchors_from_scout(
                fallback,
                spec,
            )
            fallback_grid = self._evidence_grid(
                fallback_gid,
                spec,
                plan,
                999,
                max_frames_override=max(max_frames, 9),
                margin_override=max(
                    float(context_margin_s or 0.0),
                    float(plan.context_margin_s),
                ),
                grid_profile_override=grid_profile,
                expanded=True,
                evidence_plan=evidence_plan,
                whole_video_sparse=True,
                precomputed_event_anchors=fallback_scout_anchors,
            )
            fallback_margin = max(
                25.0,
                float(context_margin_s or 0.0),
                float(plan.context_margin_s) * 2.5,
            )
            fallback_asr = self._asr_rows_for_grid(
                str(fallback_anchor.video_id),
                fallback_grid,
                margin_s=max(24.0, float(fallback_margin)),
                limit=64,
            )
            fallback_ocr = self._ocr_rows_for_gids(
                fallback_grid["sparse_ids"],
            )
            for hit in fallback_grid["ocr_hits"]:
                fallback_ocr.append(
                    {
                        "timestamp": (
                            float(hit["start_time"])
                            + float(hit["end_time"])
                        )
                        / 2.0,
                        "text": (
                            f"[match {hit['term']} / {hit['match_kind']}] "
                            f"{hit['text']}"
                        ),
                    }
                )

            token_budget = (
                int(max_new_tokens)
                if int(max_new_tokens) > 0
                else int(plan.max_new_tokens)
            )
            # Legacy QA plans used 32-48 tokens because they returned only a
            # short answer.  The evidence controller returns structured JSON, so
            # those budgets truncate before the answer/reason fields.
            token_budget = max(token_budget, 96)
            if evidence_plan.aggregation == "exact_text":
                token_budget = max(token_budget, 224)
            elif evidence_plan.aggregation == "structured_reasoning":
                token_budget = max(token_budget, 144)
            self._progress(
                progress_callback,
                "STEP",
                "LLM",
                (
                    f"round=3 sending fallback {len(fallback_grid.get('cells', []))} "
                    f"cell(s) from {fallback_anchor.video_id} "
                    f"to {self._vlm_label()} tokens={token_budget}"
                ),
            )
            forced_parsed, forced_raw, forced_metrics = self._ask_vlm_on_grid(
                question=question,
                localization=localization,
                plan=plan,
                grid=fallback_grid,
                asr_window=fallback_asr,
                ocr_window=fallback_ocr,
                max_new_tokens=token_budget,
                evidence_plan=evidence_plan,
                round_index=3,
                force_nonempty=True,
            )

            self._progress(
                progress_callback,
                "WARN",
                "EXPAND",
                "final whole-video sparse fallback round completed",
            )
            self._progress(
                progress_callback,
                "WARN",
                "ANSWER",
                (
                    f"forced non-empty answer={forced_parsed.get('answer')!r}; "
                    f"confidence={float(forced_parsed.get('confidence', 0.0)):.2f}"
                ),
            )

            previous_meaningful = (
                str(fallback.get("answer", "") or "")
                if _meaningful_answer(fallback.get("answer"))
                else str(fallback.get("qa_preverify_answer", "") or "")
            )
            forced_answer = str(forced_parsed.get("answer", "") or "")
            preserve_previous = bool(
                _meaningful_answer(previous_meaningful)
                and not _meaningful_answer(forced_answer)
            )
            final_fallback_answer = (
                previous_meaningful
                if preserve_previous
                else (forced_answer or "không xác định")
            )
            final_fallback_conf = (
                float(
                    fallback.get(
                        "qa_preverify_confidence",
                        fallback.get("qa_confidence", 0.0),
                    )
                    or 0.0
                )
                if preserve_previous
                else float(forced_parsed["confidence"])
            )

            if preserve_previous:
                self._progress(
                    progress_callback,
                    "WARN",
                    "ANSWER",
                    (
                        "forced round returned no meaningful answer; "
                        f"preserving earlier candidate answer={previous_meaningful!r}"
                    ),
                )

            fallback.update(
                {
                    "answer": str(final_fallback_answer),
                    "qa_confidence": float(final_fallback_conf),
                    "qa_relevant": bool(
                        True if preserve_previous else forced_parsed["relevant"]
                    ),
                    "qa_answer_source": str(
                        fallback.get("qa_answer_source", "")
                        if preserve_previous
                        else forced_parsed["source"]
                    ),
                    "qa_evidence_cell": str(
                        fallback.get("qa_evidence_cell", "")
                        if preserve_previous
                        else forced_parsed["evidence_cell"]
                    ),
                    "qa_reason": str(
                        (
                            "Preserved meaningful pre-fallback answer because "
                            "forced fallback returned an unknown answer."
                        )
                        if preserve_previous
                        else forced_parsed["reason"]
                    ),
                    "qa_raw": forced_raw,
                    "qa_metrics": forced_metrics,
                    "qa_forced_fallback": True,
                    "qa_preserved_pre_fallback_answer": bool(preserve_previous),
                    "qa_event_anchors": list(
                        fallback_grid.get("event_anchors", []) or []
                    ),
                    "qa_grid_expanded": True,
                    "qa_evidence_path": str(fallback_grid["grid_path"]),
                    "qa_window": [
                        float(fallback_grid["start"]),
                        float(fallback_grid["end"]),
                    ],
                    "qa_grid_cells": fallback_grid["cells"],
                    "qa_asr_evidence": fallback_asr,
                    "qa_ocr_evidence": fallback_ocr,
                    "qa_asr_matched_hits": fallback_grid["asr_hits"],
                    "qa_ocr_matched_hits": fallback_grid["ocr_hits"],
                }
            )
            out = [fallback]
        elif not out:
            out = [{
                "answer": "không xác định",
                "qa_confidence": 0.0,
                "qa_relevant": False,
                "qa_answer_source": "none",
                "qa_evidence_cell": "",
                "qa_reason": "no QA candidates",
                "qa_forced_fallback": True,
            }]

        selected_row_ids = {id(x) for x in out}
        for i, row in enumerate(attempted, start=1):
            row["qa_attempt_rank"] = int(
                row.get("qa_attempt_rank", i) or i
            )
            row["qa_selected"] = bool(id(row) in selected_row_ids)

        self.last_qa_trace = {
            "engine_version": QA_ENGINE_VERSION,
            "localization": localization,
            "anchors": anchors,
            "evidence_plan": evidence_plan.to_dict(),
            "candidate_videos": [
                {
                    "video_id": str(x.get("video_id", "")),
                    "score": float(x.get("score", 0.0) or 0.0),
                    "gid": int(x.get("global_frame_id", -1)),
                }
                for x in candidates
            ],
            "attempted": len(attempted),
            "initial_try_limit": int(initial_try_limit),
            "adaptive_try_limit": int(adaptive_try_limit),
            "adaptive_attempts": sum(
                1
                for x in attempted
                if bool(x.get("qa_adaptive_attempt", False))
            ),
            "answered": sum(
                1
                for x in attempted
                if x.get("qa_relevant") and x.get("answer")
            ),
        }
        final_answer = ""
        for _row in out:
            if str(_row.get("answer", "")).strip():
                final_answer = str(_row.get("answer", "")).strip()
                break

        returned_rows = attempted if bool(return_attempted) else out
        self._progress(
            progress_callback,
            "SUCCESS",
            "DONE",
            (
                f"finished; answer={final_answer!r}; "
                f"selected_rows={len(out)}; "
                f"attempted_rows={len(attempted)}; "
                f"returned_rows={len(returned_rows)}"
            ),
        )
        return returned_rows
