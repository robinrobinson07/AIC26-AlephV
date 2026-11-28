from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, asdict
from typing import Dict, List


# Keep this list conservative: every canonical name must exist in the frozen
# COCO-style YOLO11x sidecar.  Do not map generic gender words ("nam", "nữ")
# because they create catastrophic false positives inside phrases such as
# "Việt Nam".  Human-role aliases are safer and more useful for AIC queries.
_YOLO_ALIASES = {
    "người": "person",
    "đàn ông": "person",
    "người đàn ông": "person",
    "phụ nữ": "person",
    "người phụ nữ": "person",
    "vận động viên": "person",
    "tay đua": "person",
    "đầu bếp": "person",
    "giáo viên": "person",
    "thanh niên": "person",
    "xe đạp": "bicycle",
    "xe máy": "motorcycle",
    "mô tô": "motorcycle",
    "ô tô": "car",
    "xe hơi": "car",
    "xe buýt": "bus",
    "xe tải": "truck",
    "tàu thủy": "boat",
    "tàu": "boat",
    "thuyền": "boat",
    "chó": "dog",
    "mèo": "cat",
    "ngựa": "horse",
    "chim": "bird",
    "bò": "cow",
    "cừu": "sheep",
    "ô": "umbrella",
    "dù": "umbrella",
    "chai": "bottle",
    "cốc": "cup",
    "ly": "cup",
    "ghế": "chair",
    "laptop": "laptop",
    "điện thoại": "cell phone",
    "sách": "book",
    "horse": "horse",
    "dog": "dog",
    "dogs": "dog",
    "cat": "cat",
    "cats": "cat",
    "person": "person",
    "people": "person",
    "car": "car",
    "cars": "car",
    "motorbike": "motorcycle",
    "motorcycle": "motorcycle",
    "bicycle": "bicycle",
    "umbrella": "umbrella",
    "bottle": "bottle",
}
_YOLO_CANONICAL = set(_YOLO_ALIASES.values())

_NUMBER_WORDS = {
    "một": 1,
    "hai": 2,
    "ba": 3,
    "bốn": 4,
    "năm": 5,
    "sáu": 6,
    "bảy": 7,
    "tám": 8,
    "chín": 9,
    "mười": 10,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_COLOR_RE = re.compile(
    r"\b(?:màu\s+)?(?:đỏ|xanh(?:\s+biển|\s+dương|\s+lá\s+cây)?|vàng|cam|trắng|đen|"
    r"tím|hồng|nâu|xám|ghi|red|blue|green|yellow|orange|white|black|purple|pink|brown|gray|grey)\b",
    re.I,
)
_NUMBER_RE = re.compile(
    r"\b(?:\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|one|two|three|four|five|six|seven|eight|nine|ten)\b",
    re.I,
)
_SPATIAL_RE = re.compile(
    r"\b(?:bên cạnh|phía sau|phía trước|ngay phía sau|bên dưới|bên trên|gần với|ở giữa|xung quanh|"
    r"góc (?:trên|dưới|trái|phải)|behind|beside|next to|under|above|near|around)\b",
    re.I,
)
_DETAIL_RE = re.compile(
    r"\b(?:mũ|nón|dây|áo|quần|thớt|băng[- ]?rôn|tàu|thuyền|bí|lân|rồng|sư tử|graffiti|"
    r"cửa sổ|bảng|slide|biểu đồ|chảo|xiên|đĩa|tô|helmet|strap|shirt|jersey|boat|pumpkin|banner|chart)\b",
    re.I,
)


@dataclass
class ObjectConstraint:
    name: str
    count: int | None = None
    comparator: str = "approx"
    min_total_area: float | None = None
    min_confidence: float = 0.20
    hard: bool = False

    def to_dict(self):
        return asdict(self)


@dataclass
class EventSpec:
    """One retrieval event with optional lexical/object support."""
    text_vi: str
    text_en: str = ""
    weight: float = 1.0
    ocr_terms: List[str] = field(default_factory=list)
    asr_terms: List[str] = field(default_factory=list)
    object_terms: List[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class QuerySpec:
    raw_text: str
    visual_prompts: List[str] = field(default_factory=list)
    visual_prompt_weights: Dict[str, float] = field(default_factory=dict)
    visual_prompts_en: List[str] = field(default_factory=list)
    visual_prompt_weights_en: Dict[str, float] = field(default_factory=dict)
    visual_language_trace: Dict[str, object] = field(default_factory=dict)
    # Deterministic fine-grained clauses used by late interaction.  These
    # are *not* independent final queries; they are detail checks (colour,
    # count, secondary object, spatial relation, etc.) over a bounded candidate
    # pool or over a candidate video for temporal descriptions.
    visual_facets: List[str] = field(default_factory=list)
    visual_facet_weights: Dict[str, float] = field(default_factory=dict)
    events: List[str] = field(default_factory=list)
    event_specs: List[EventSpec] = field(default_factory=list)
    ocr_terms: List[str] = field(default_factory=list)
    ocr_local_terms: List[str] = field(default_factory=list)
    asr_terms: List[str] = field(default_factory=list)
    asr_weak_terms: List[str] = field(default_factory=list)
    object_constraints: List[ObjectConstraint] = field(default_factory=list)
    temporal: bool = False
    planner_used: bool = False
    planner_notes: str = ""
    planner_trace: Dict[str, object] = field(default_factory=dict)
    discriminative_details: List[str] = field(default_factory=list)
    structured_facets_en: List[str] = field(default_factory=list)
    open_vocab_objects: List[str] = field(default_factory=list)
    role_slots: List[Dict[str, str]] = field(default_factory=list)
    query_mode: str = "simple_single"
    strict_temporal: bool = False
    channel_weights: Dict[str, float] = field(default_factory=dict)
    routing_reason: Dict[str, str] = field(default_factory=dict)

    def to_dict(self):
        out = asdict(self)
        out["object_constraints"] = [x.to_dict() for x in self.object_constraints]
        out["event_specs"] = [x.to_dict() for x in self.event_specs]
        return out


def _unique(items: List[str], limit: int = 8) -> List[str]:
    out, seen = [], set()
    for x in items:
        x = re.sub(r"\s+", " ", str(x or "")).strip()
        k = x.casefold()
        if x and k not in seen:
            seen.add(k)
            out.append(x)
        if len(out) >= limit:
            break
    return out


def _clean_ocr_cue(text: str, *, max_chars: int = 100) -> str:
    cue = re.sub(r"\s+", " ", str(text or "")).strip(" \t\r\n'\"“”.,;:!?-")
    if len(cue) > max_chars:
        cue = cue[:max_chars].rsplit(" ", 1)[0].strip()
    return cue


def _accent_fold(text: str) -> str:
    raw = unicodedata.normalize("NFD", str(text or ""))
    raw = "".join(ch for ch in raw if unicodedata.category(ch) != "Mn")
    raw = raw.replace("đ", "d").replace("Đ", "D")
    return re.sub(r"\s+", " ", raw).strip()


def _expand_short_ocr_terms(terms: List[str]) -> List[str]:
    out: List[str] = []
    for term in terms:
        term = _clean_ocr_cue(term)
        if not term:
            continue
        out.append(term)
        if 1 <= len(term.split()) <= 5 and len(term) <= 40:
            folded = _accent_fold(term)
            if folded and folded.casefold() != term.casefold():
                out.append(folded)
    return _unique(out, limit=10)



_SOURCE_COLOR_ALIASES = {
    "đỏ", "trắng", "đen", "vàng", "cam", "xanh",
    "xanh dương", "xanh biển", "xanh nước biển", "xanh đậm",
    "xanh lá", "xanh lá cây", "tím", "hồng", "nâu", "xám",
}


def _normalize_grounding_text(text: str) -> str:
    return re.sub(r"\s+", " ", _accent_fold(str(text or "")).casefold()).strip()


def _source_grounded_term(term: str, raw_query: str, *, max_words: int = 8) -> str:
    """Keep only source-surface lexical clues.

    Diacritics/script are preserved here. OCR's own index already has an
    accent-insensitive companion field, so `SẮC CỔ` stays `SẮC CỔ` in the
    QuerySpec while the OCR retriever can still match `SAC CO` internally.
    """
    term = re.sub(r"\s+", " ", str(term or "")).strip(" \t\r\n'\"“”.,;:!?-")
    if not term or len(term.split()) > max_words or len(term) > 120:
        return ""

    surface_term = unicodedata.normalize("NFKC", term).casefold()
    surface_raw = unicodedata.normalize("NFKC", str(raw_query or "")).casefold()
    surface_raw = re.sub(r"\s+", " ", surface_raw)

    if surface_term in surface_raw:
        return term

    tokens = [
        token
        for token in re.findall(r"[^\W_]+", surface_term, flags=re.UNICODE)
        if len(token) >= 2
    ]
    if tokens and all(
        re.search(rf"(?<!\w){re.escape(token)}(?!\w)", surface_raw)
        for token in tokens
    ):
        return term
    return ""


def _extract_local_ocr_terms(raw: str) -> List[str]:
    """Generic short numbers are local OCR clues, not global candidates."""
    out: List[str] = []
    for pat in (
        r"(?:đếm\s+ngược(?:\s+đến)?|hiển\s+thị|con\s+số|số)\s+(?P<num>\d{1,4})",
        r"(?P<num>\d{1,3})\s*giây",
    ):
        for m in re.finditer(pat, str(raw or ""), re.I):
            value = str(m.group("num")).strip()
            if value:
                out.append(value)
    return _unique(out, limit=5)


def _extract_source_asr_entities(raw: str) -> List[str]:
    """Exact Vietnamese/original-language proper nouns for transcript search."""
    raw = re.sub(r"\s+", " ", str(raw or "")).strip()
    out: List[str] = []
    for pat in (
        r"\b(?:đường|phố)\s+(?P<cue>[A-ZÀ-ỸĐ][\wÀ-ỹĐđ-]+(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ-]+){1,5})",
        r"\b(?:tỉnh|thành\s+phố|xã|huyện)\s+(?P<cue>[A-ZÀ-ỸĐ][\wÀ-ỹĐđ-]+(?:\s+[A-ZÀ-ỸĐ][\wÀ-ỹĐđ-]+){0,5})",
        r"\bngười\s+(?P<cue>[A-ZÀ-ỸĐ][\wÀ-ỹĐđ-]{2,30})\b",
        r"\b(?P<cue>[A-ZĐ]{2,8})\b",
    ):
        for m in re.finditer(pat, raw):
            cue = re.sub(r"\s+", " ", m.group("cue")).strip(" ,.;:-")
            if cue:
                out.append(cue)
    for phrase in (
        "Hồ Tùng Mậu",
        "Quảng Nam",
        "về đích",
        "Địa lí",
        "Sinh học",
        "mạng lưới đô thị",
        "phân bố đô thị",
        "Nguyễn Trung Trực",
    ):
        if _normalize_grounding_text(phrase) in _normalize_grounding_text(raw):
            out.append(phrase)
    for m in re.finditer(r'["“”]([^"“”]{2,50})["“”]', raw):
        cue = re.sub(r"\s+", " ", m.group(1)).strip()
        if cue and re.search(r"[A-Za-z]", cue):
            out.append(cue)
    return _unique(out, limit=8)


def _sanitize_role_slots(
    rows: List[Dict[str, object]],
    raw_query: str,
) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    raw_norm = _normalize_grounding_text(raw_query)
    for row in rows:
        if not isinstance(row, dict):
            continue
        role = _source_grounded_term(
            row.get("role_vi", ""),
            raw_query,
            max_words=16,
        )
        action = _source_grounded_term(
            row.get("action_vi", ""),
            raw_query,
            max_words=12,
        )
        cleaned = {
            "role_vi": role,
            "torso_color_vi": "",
            "head_color_vi": "",
            "bottom_color_vi": "",
            "action_vi": action,
        }
        for field in (
            "torso_color_vi",
            "head_color_vi",
            "bottom_color_vi",
        ):
            value = re.sub(
                r"\s+",
                " ",
                str(row.get(field, "") or ""),
            ).strip().casefold()
            if not value:
                continue
            value_norm = _normalize_grounding_text(value)
            if value_norm not in raw_norm:
                continue
            for color in sorted(
                _SOURCE_COLOR_ALIASES,
                key=len,
                reverse=True,
            ):
                if value_norm == _normalize_grounding_text(color):
                    cleaned[field] = color
                    break
        if role or action or any(
            cleaned[k]
            for k in (
                "torso_color_vi",
                "head_color_vi",
                "bottom_color_vi",
            )
        ):
            out.append(cleaned)
        if len(out) >= 4:
            break
    return out


_DISCUSSION_KEYWORD_CONTEXT_RE = re.compile(
    r"\b(?:giảng\s+giải|giải\s+thích|phân\s+tích|trình\s+bày|"
    r"bài\s+giảng|giáo\s+viên|ngữ\s+pháp|động\s+từ|tính\s+từ|"
    r"danh\s+từ|từ\s+vựng|cách\s+dùng|trường\s+hợp\s+sử\s+dụng|"
    r"lecture|grammar|verb|word|keyword)\b",
    re.I,
)
_VISIBLE_TEXT_CONTEXT_RE = re.compile(
    r"\b(?:dòng\s+chữ|chữ\s+nổi|chữ|nội\s+dung|ghi|viết|hiển\s+thị|"
    r"trên\s+sân\s+khấu|sân\s+khấu|băng-?rôn|banner|biển\s+hiệu|"
    r"bảng|slide|màn\s+hình|tiêu\s+đề|tên\s+chương\s+trình|"
    r"written|shown|printed|displayed|title|sign|stage)\b",
    re.I,
)

def _extract_discussed_lexical_keywords(raw: str) -> List[str]:
    raw = str(raw or "")
    if not _DISCUSSION_KEYWORD_CONTEXT_RE.search(raw):
        return []
    out: List[str] = []
    patterns = (
        r"\b(?:động\s+từ|tính\s+từ|danh\s+từ|từ|từ\s+khóa|keyword|verb|word)"
        r"\s+[\"“”'‘’]?(?P<cue>[A-Za-z][A-Za-z0-9_-]{2,40})[\"“”'‘’]?",
        r"\b(?:cách\s+dùng|trường\s+hợp\s+sử\s+dụng|giảng\s+giải|giải\s+thích)"
        r"[^.!?]{0,60}?\b(?P<cue>[A-Za-z][A-Za-z0-9_-]{3,40})\b",
    )
    for pat in patterns:
        for m in re.finditer(pat, raw, re.I):
            cue = _clean_ocr_cue(m.group("cue"), max_chars=50)
            if cue:
                out.append(cue)
    for m in re.finditer(r'["“”\'‘’](?P<cue>[A-Za-z][A-Za-z0-9_-]{2,40})["“”\'‘’]', raw):
        cue = _clean_ocr_cue(m.group("cue"), max_chars=50)
        if cue:
            out.append(cue)
    return _unique(out, limit=6)

def _visible_text_to_weak_asr_terms(raw: str, explicit_ocr_terms: List[str]) -> List[str]:
    raw = str(raw or "")
    if not explicit_ocr_terms or not _VISIBLE_TEXT_CONTEXT_RE.search(raw):
        return []
    out: List[str] = []
    for term in explicit_ocr_terms:
        term = _clean_ocr_cue(term, max_chars=80)
        if not term:
            continue
        tokens = re.findall(r"[^\W_]+", term, flags=re.UNICODE)
        if not (1 <= len(tokens) <= 6):
            continue
        if all(token.isdigit() for token in tokens):
            continue
        if sum(ch.isalpha() for ch in term) < 3:
            continue
        out.append(term)
    return _unique(out, limit=5)

def _multichannel_lexical_routes(raw: str, explicit_ocr_terms: List[str], local_ocr_terms: List[str]) -> Dict[str, List[str]]:
    discussed = _extract_discussed_lexical_keywords(raw)
    weak_asr = _visible_text_to_weak_asr_terms(raw, explicit_ocr_terms)
    return {
        "strong_asr": _unique(discussed, limit=6),
        "weak_asr": _unique(weak_asr, limit=5),
        "local_ocr": _unique(list(local_ocr_terms) + list(discussed), limit=6),
    }


def _document_ocr_cues(raw: str) -> List[str]:
    """Compact OCR cues for slides/tables/charts.

    The old router used the *entire* natural-language query when it detected a
    document/OCR intent.  That is both noisy and, for very long prompts, can make
    the FTS branch unnecessarily expensive.  Pull short content phrases instead.
    """
    if not re.search(r"\b(?:bảng(?:\s+số\s+liệu)?|slide|bài\s+giảng|biểu\s+đồ|đề\s+thi|màn\s+hình|table|chart)\b", raw, re.I):
        return []

    out: List[str] = []
    patterns = [
        r"(?:bảng\s+số\s+liệu|biểu\s+đồ|slide|bài\s+giảng)[^.!?]{0,40}?\bvề\s+(?P<cue>[^,;.!?]{3,80})",
        r"\b(?P<cue>mạng\s+lưới\s+[^,;.!?]{2,60})",
        r"\b(?P<cue>phân\s+bố\s+[^,;.!?]{2,50})",
        r"\b(?P<cue>số\s+lượng\s+[^,;.!?]{2,40})",
        r"\b(?P<cue>dân\s+số\s+[^,;.!?]{2,40})",
        r"\b(?P<cue>Việt\s+Nam)\b",
    ]
    for pat in patterns:
        for m in re.finditer(pat, raw, re.I):
            cue = _clean_ocr_cue(m.group("cue"), max_chars=80)
            # Strip trailing explanatory clauses that are unlikely to appear as
            # literal slide text.
            cue = re.split(r"\b(?:thì|được|còn|lại|với|bằng)\b", cue, maxsplit=1, flags=re.I)[0].strip()
            if len(cue.split()) >= 2:
                out.append(cue)
    return _unique(out, limit=5)


def _deterministic_text_cues(text: str) -> tuple[List[str], List[str]]:
    raw = str(text or "")
    quoted = re.findall(r'["“”](.{2,120}?)["“”]', raw)
    ocr = _expand_short_ocr_terms(
        [_clean_ocr_cue(x) for x in quoted]
    )

    # Visible-text payload after explicit markers such as "dòng chữ".
    if not ocr:
        patterns = [
            r"(?:dòng\s+chữ|chữ)\s+(?:là\s+)?(?P<cue>[^,;.!?]{2,100})",
            r"(?:biển\s+hiệu|bảng|màn\s+hình)[^,;.!?]{0,40}?\b(?:ghi|viết|hiển\s+thị)\s+(?:là\s+)?(?P<cue>[^,;.!?]{2,100})",
            r"\b(?:text|words?)\s+(?:says?|reads?|showing)\s+(?P<cue>[^,;.!?]{2,100})",
        ]
        extracted: List[str] = []
        for pat in patterns:
            for m in re.finditer(pat, raw, re.I):
                cue = _clean_ocr_cue(m.group("cue"))
                if cue:
                    extracted.append(cue)
        ocr = _unique(extracted, limit=6)

    if not ocr:
        ocr = _document_ocr_cues(raw)

    speech: List[str] = []
    return ocr, speech


_GENERIC_ASR_TERMS = {
    "giảng bài", "bài giảng", "giáo viên", "về đích", "đua xe đạp",
    "tay đua", "vận động viên", "dẫn đầu",
}


def _is_generic_asr_term(term: str) -> bool:
    normalized = re.sub(r"\s+", " ", str(term or "").strip().casefold())
    return normalized in _GENERIC_ASR_TERMS


def _filter_discriminative_asr_terms(terms: List[str]) -> tuple[List[str], List[str]]:
    """Experimental guard: generic activity/category terms are diagnostics only."""
    strong: List[str] = []
    generic: List[str] = []
    for term in _unique(terms, limit=8):
        (generic if _is_generic_asr_term(term) else strong).append(term)
    return strong, generic


def _deterministic_asr_topic_cues(text: str) -> List[str]:
    raw = re.sub(r"\s+", " ", str(text or "")).strip()
    if not raw:
        return []
    out: List[str] = list(_extract_source_asr_entities(raw))
    has_context = bool(re.search(
        r"\b(?:bản\s+tin|mẩu\s+tin|mẫu\s+tin|phóng\s+sự|nghiên\s+cứu|đại\s+học|"
        r"giới\s+thiệu\s+về|đua\s+xe\s+đạp|tay\s+đua|vận\s+động\s+viên|"
        r"về\s+đích|giáo\s+viên|bài\s+giảng|giảng\s+bài|news|report|research|university)\b",
        raw, re.I,
    ))
    if not has_context:
        return _unique(out, limit=8)
    patterns = [
        r"(?:nghiên\s+cứu|giới\s+thiệu\s+về)\s+(?P<cue>[^,;.!?]{3,60})",
        r"\b(?P<cue>tàu\s+vũ\s+trụ[^,;.!?]{0,35})",
        r"\b(?P<cue>ánh\s+sáng\s+cực\s+quang[^,;.!?]{0,25})",
        r"\b(?P<cue>đàn\s+hổ[^,;.!?]{0,35})",
        r"\b(?P<cue>cơ\s+chế\s+bay[^,;.!?]{0,35})",
        r"\b(?P<cue>câu\s+lạc\s+bộ\s+[A-ZÀ-Ỹ0-9_-]{2,20})",
    ]
    for pat in patterns:
        for m in re.finditer(pat, raw, re.I):
            cue = re.sub(r"\s+", " ", m.group("cue")).strip(" ,.;:-")
            words = cue.split()
            if len(words) > 8:
                cue = " ".join(words[:8])
            if 2 <= len(cue.split()) <= 8:
                out.append(cue)
    if re.search(
        r"\b(?:đua\s+xe\s+đạp|tay\s+đua|vận\s+động\s+viên|về\s+đích)\b",
        raw, re.I,
    ):
        for pat in (
            r"\b(?P<cue>Estonia)\b",
            r"\b(?P<cue>Quảng\s+Nam)\b",
            r"\b(?P<cue>về\s+đích)\b",
        ):
            for m in re.finditer(pat, raw, re.I):
                out.append(m.group("cue").strip())
    if re.search(r"\b(?:giáo\s+viên|bài\s+giảng|giảng\s+bài)\b", raw, re.I):
        for pat in (
            r'\b(?P<cue>remember)\b',
            r'\b(?P<cue>Địa\s+l[ií])\b',
            r'\b(?P<cue>Sinh\s+học)\b',
        ):
            for m in re.finditer(pat, raw, re.I):
                out.append(m.group("cue").strip())
    return _unique(out, limit=6)


def _facet_weight(clause: str) -> float:
    """Weight fine-grained clauses without using an LLM planner."""
    w = 0.72
    if _COLOR_RE.search(clause):
        w += 0.16
    if _NUMBER_RE.search(clause):
        w += 0.10
    if _SPATIAL_RE.search(clause):
        w += 0.08
    if _DETAIL_RE.search(clause):
        w += 0.08
    return min(1.10, w)


def _deterministic_visual_facets(text: str) -> tuple[List[str], Dict[str, float]]:
    """Split a long natural-language query into detail-bearing visual facets.

    SigLIP is good at coarse scene semantics, but a single long embedding tends
    to wash out details such as *yellow lion*, *blue toy boat*, *red helmet*,
    or *ten cutting boards hanging behind the women*.  We keep clauses that are
    sufficiently descriptive and later require candidate agreement across them.
    """
    raw = re.sub(r"\s+", " ", str(text or "")).strip()
    if not raw:
        return [], {}

    # First split sentences and comma/semicolon clauses.  Then split on a small
    # set of relation/sequence markers while preserving the marker in the next
    # clause, because "phía sau ..." / "gần với ..." carries useful geometry.
    chunks: List[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", raw):
        for piece in re.split(r"\s*[,;]\s*", sent):
            piece = piece.strip(" .")
            if not piece:
                continue
            rel = re.split(
                r"(?=\b(?:bên cạnh|phía sau|phía trước|ngay phía sau|bên dưới|gần với|sau đó|cuối cùng|trước khi|còn|thì)\b)",
                piece,
                flags=re.I,
            )
            chunks.extend(x.strip(" .") for x in rel if x.strip(" ."))

    candidates: List[tuple[int, float, str]] = []
    for order, clause in enumerate(chunks):
        words = clause.split()
        if len(words) < 4:
            continue
        if len(words) > 34:
            clause = " ".join(words[:34])
            words = clause.split()
        marker_count = sum(
            bool(rx.search(clause))
            for rx in (_COLOR_RE, _NUMBER_RE, _SPATIAL_RE, _DETAIL_RE)
        )
        # Keep informative clauses even without an explicit marker, but strongly
        # prefer detail-bearing ones when the query is long.
        importance = _facet_weight(clause) + 0.04 * marker_count
        candidates.append((order, importance, clause))

    if not candidates:
        return [], {}

    # Cap at 8 facets.  Pick the most informative, then restore narrative order
    # so temporal descriptions remain interpretable in debug traces.
    selected = sorted(candidates, key=lambda x: (-x[1], x[0]))[:8]
    selected.sort(key=lambda x: x[0])
    facets = _unique([x[2] for x in selected], limit=8)
    weights = {f: _facet_weight(f) for f in facets}
    return facets, weights


def _deterministic_object_constraints(text: str) -> List[ObjectConstraint]:
    out: List[ObjectConstraint] = []
    low = str(text or "").casefold()

    # "ván ngựa" is a traditional wooden platform/bed, not the animal horse.
    low = re.sub(r"\bván\s+ngựa\b", "ván_go", low, flags=re.I)

    # Figures rendered/drawn on a slide are not real COCO persons.
    low = re.sub(
        r"\bnhân\s+vật\s+(?:người\s+)?(?:3d|ba\s+chiều|hoạt\s+hình)\b",
        "hinh_ve_nhan_vat",
        low,
        flags=re.I,
    )
    low = re.sub(
        r"\b(?:người|nhân\s+vật)\s+3d\b",
        "hinh_ve_nhan_vat",
        low,
        flags=re.I,
    )

    for raw_name, canonical in sorted(_YOLO_ALIASES.items(), key=lambda kv: len(kv[0]), reverse=True):
        name_pat = re.escape(raw_name)
        pats = [
            rf"(?P<num>\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\s+(?:con\s+|chiếc\s+|cái\s+)?{name_pat}\b",
            rf"(?P<num>\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+{name_pat}\b",
        ]
        matched_count = False
        for pat in pats:
            m = re.search(pat, low, re.I)
            if m:
                token = m.group("num").casefold()
                value = int(token) if token.isdigit() else _NUMBER_WORDS.get(token)
                out.append(ObjectConstraint(name=canonical, count=value, comparator="approx"))
                matched_count = True
                break
        if not matched_count and re.search(rf"\b{name_pat}\b", low, re.I):
            out.append(ObjectConstraint(name=canonical))

    best: Dict[str, ObjectConstraint] = {}
    for c in out:
        prev = best.get(c.name)
        if prev is None or (prev.count is None and c.count is not None):
            best[c.name] = c
    return list(best.values())


_NARRATIVE_START_RE = re.compile(
    r"\b(?:bắt đầu|mở đầu|ban đầu|đầu tiên|starts?\s+with|begins?\s+with|initially|first)\b",
    re.I,
)
_NARRATIVE_NEXT_RE = re.compile(
    r"\b(?:sau đó|tiếp theo|kế tiếp|rồi|cuối cùng|về sau|sau cùng|then|next|afterwards?|finally|later)\b",
    re.I,
)
_NARRATIVE_TOPIC_SHIFT_RE = re.compile(
    r"\b(?:một trong những nhiệm vụ|nhiệm vụ dự kiến|mục tiêu tiếp theo|another mission|one of the missions|the mission)\b",
    re.I,
)
_TOPIC_PREAMBLE_RE = re.compile(
    r"^(?:đây\s+là|đoạn\s+clip\s+(?:nói|giới thiệu)|video\s+(?:nói|giới thiệu)|this\s+(?:clip|video)\s+(?:is|introduces|shows))",
    re.I,
)



_LECTURE_CONTAINER_QUERY_RE = re.compile(
    r"\b(?:slide|bài\s+giảng|giảng\s+bài|giáo\s+viên|trình\s+chiếu|presentation(?:\s+slide)?|lecture(?:\s+slide)?|teacher)\b",
    re.I,
)
_LECTURE_EMBEDDED_QUERY_RE = re.compile(
    r"\b(?:trên\s+slide\s+(?:bao\s+gồm|có|chứa)|"
    r"slide\s+(?:bao\s+gồm|có|chứa)|"
    r"bức\s+ảnh|ảnh\s+minh\s+họa|hình\s+ảnh\s+minh\s+họa|"
    r"nhân\s+vật|hoạt\s+hình|3d|ba\s+chiều|"
    r"photograph|photo|illustration|cartoon|3d\s+(?:figure|character))\b",
    re.I,
)
_LECTURE_LAYOUT_QUERY_RE = re.compile(
    r"\b(?:bảng\s+số\s+liệu|bảng\s+biểu|biểu\s+đồ|sơ\s+đồ|bản\s+đồ|"
    r"khung\s+viền|thanh\s+tiêu\s+đề|tầng\s+\d+|khối\s+hộp|"
    r"mũi\s+tên|ô\s+vuông|ma\s+trận|timeline|"
    r"diagram|table|chart|map|title\s+bar|border|tier|matrix|arrow)\b",
    re.I,
)
_GENERIC_LECTURE_PROMPT_RE = re.compile(
    r"^(?:đây\s+là\s+(?:một\s+)?đoạn\s+trong\s+bài\s+giảng|"
    r"đây\s+là\s+(?:một\s+)?bài\s+giảng|"
    r"this\s+is\s+(?:a\s+)?(?:segment\s+from\s+)?(?:a\s+)?lecture)"
    r"[.!]?$",
    re.I,
)
_GENERIC_PRESENTATION_OPEN_VOCAB = {
    "slide",
    "screen",
    "monitor",
    "presentation",
    "presentation slide",
    "display",
}


def _is_lecture_embedded_content_query(text: str) -> bool:
    raw = str(text or "")
    return bool(
        _LECTURE_CONTAINER_QUERY_RE.search(raw)
        and _LECTURE_EMBEDDED_QUERY_RE.search(raw)
        and not _LECTURE_LAYOUT_QUERY_RE.search(raw)
    )


def _drop_generic_lecture_prompts(
    prompts: List[str],
    weights: Dict[str, float],
) -> tuple[List[str], Dict[str, float], List[str]]:
    """Drop category-only prompts that retrieve generic lecture templates."""
    kept: List[str] = []
    dropped: List[str] = []
    out_weights: Dict[str, float] = {}
    for prompt in prompts:
        text = re.sub(r"\s+", " ", str(prompt or "")).strip()
        if not text:
            continue
        if _GENERIC_LECTURE_PROMPT_RE.match(text):
            dropped.append(text)
            continue
        kept.append(text)
        out_weights[text] = float(weights.get(prompt, weights.get(text, 1.0)))
    return kept, out_weights, dropped


def _embedded_conjunctive_variant(
    structured_facets_en: List[str],
    discriminative_details: List[str],
) -> str:
    """Build one grounded co-occurrence prompt from already-grounded planner cues.

    No new noun/action is introduced; this only asks SigLIP to see multiple
    distinctive pieces in the SAME slide/frame instead of rewarding a candidate
    that matches just one flashy sub-facet.
    """
    cues = _unique(
        [
            str(x).strip()
            for x in (structured_facets_en + discriminative_details)
            if str(x).strip()
        ],
        limit=4,
    )
    if len(cues) < 2:
        return ""
    # Keep it short enough that one cue does not completely drown the other.
    cues = cues[:3]
    return "A single lecture slide/frame showing both: " + " AND ".join(cues)


def _deterministic_event_fallback(
    query_text: str,
    existing_events: List[str],
    query_mode: str,
) -> List[str]:
    """Recall-safe fallback for prose that clearly describes a sequence.

    The legacy analyzer stays primary. This only expands when sequence markers
    are strong enough; descriptive sentences about the same scene are left as a
    single event.
    """
    existing = _unique([str(x).strip() for x in existing_events if str(x).strip()], limit=6)
    if str(query_mode) == "temporal_multi" or len(existing) >= 2:
        return existing

    raw = re.sub(r"\s+", " ", str(query_text or "")).strip()
    sentences = [
        x.strip(" .")
        for x in re.split(r"(?<=[.!?])\s+", raw)
        if x.strip(" .")
    ]
    if len(sentences) < 2:
        return existing

    has_start = any(_NARRATIVE_START_RE.search(x) for x in sentences)
    has_next = any(_NARRATIVE_NEXT_RE.search(x) for x in sentences[1:])
    has_topic_shift = any(_NARRATIVE_TOPIC_SHIFT_RE.search(x) for x in sentences[1:])
    should_expand = (
        (len(sentences) == 2 and has_next)
        or (len(sentences) >= 3 and has_start and (has_next or has_topic_shift))
    )
    if not should_expand:
        return existing

    # A generic topic sentence before an explicit "starts with" sentence is
    # treated as global context, not as an ordered event. The whole-query visual
    # branch already carries that context, while the temporal branch should not
    # force a possibly false order on it.
    start_positions = [i for i, x in enumerate(sentences) if _NARRATIVE_START_RE.search(x)]
    event_sentences = list(sentences)
    if start_positions and start_positions[0] > 0:
        prefix = sentences[: start_positions[0]]
        if prefix and all(_TOPIC_PREAMBLE_RE.search(x) for x in prefix):
            event_sentences = sentences[start_positions[0]:]

    events = _unique(event_sentences, limit=6)
    return events if len(events) >= 2 else existing


def build_query_spec(project_root, query_text: str, *, use_llm: bool = False, visual_language=None) -> QuerySpec:
    """Compile a raw KIS/QA description into retrieval cues."""
    from .query_analyzer import KISQueryAnalyzer

    analyzer = KISQueryAnalyzer()
    analysis = analyzer.analyze(query_text)
    event_rows = list(analysis.get("events", []) or [])
    events = [str(e.get("search_text") or e.get("text") or "").strip() for e in event_rows]
    events = [x for x in events if x]
    query_mode = str(analysis.get("query_mode", "simple_single") or "simple_single")
    lecture_embedded_guard = _is_lecture_embedded_content_query(query_text)
    if lecture_embedded_guard and query_mode == "structured_single":
        query_mode = "complex_single"
    events = _deterministic_event_fallback(query_text, events, query_mode)
    temporal = query_mode == "temporal_multi" or len(events) > 1
    if temporal and query_mode != "temporal_multi":
        query_mode = "temporal_multi_fallback"
    strict_temporal = bool(analysis.get("strict_temporal", False))

    visual = [str(query_text).strip()]
    prompt_weights: Dict[str, float] = {str(query_text).strip(): 1.0}
    for ev in event_rows:
        for ps in ev.get("prompt_specs", []) or []:
            ptext = str(ps.get("text", "")).strip()
            if not ptext:
                continue
            w = float(ps.get("weight", 1.0) or 1.0)
            visual.append(ptext)
            prompt_weights[ptext] = max(prompt_weights.get(ptext, 0.0), w)

    facets, facet_weights = _deterministic_visual_facets(query_text)
    det_ocr, det_asr = _deterministic_text_cues(query_text)
    channel_weights = dict(analysis.get("channel_weights", {}) or {})
    routing_reason = dict(analysis.get("routing_reason", {}) or {})
    ocr_terms: List[str] = list(det_ocr)
    ocr_local_terms: List[str] = _extract_local_ocr_terms(query_text)
    asr_terms: List[str] = list(det_asr)
    asr_weak_terms: List[str] = []

    lexical_routes = _multichannel_lexical_routes(
        query_text,
        ocr_terms,
        ocr_local_terms,
    )
    asr_terms.extend(lexical_routes["strong_asr"])
    asr_weak_terms.extend(lexical_routes["weak_asr"])
    ocr_local_terms = _unique(lexical_routes["local_ocr"], limit=6)

    if ocr_local_terms:
        channel_weights["ocr"] = max(
            float(channel_weights.get("ocr", 0.0) or 0.0),
            0.35,
        )
        routing_reason["ocr"] = (
            str(routing_reason.get("ocr", ""))
            + " | deterministic local OCR route: "
            + ", ".join(ocr_local_terms)
        ).strip(" |")

    if lexical_routes["strong_asr"]:
        channel_weights["asr"] = max(
            float(channel_weights.get("asr", 0.0) or 0.0),
            0.35,
        )
        routing_reason["asr"] = (
            str(routing_reason.get("asr", ""))
            + " | discussed lexical ASR route: "
            + ", ".join(lexical_routes["strong_asr"])
        ).strip(" |")

    if asr_weak_terms:
        channel_weights["asr_weak"] = 1.0
        routing_reason["asr_weak"] = (
            "visible title/name -> weak ASR corroboration only: "
            + ", ".join(asr_weak_terms)
        )

    # Never feed a long natural-language description verbatim to OCR FTS.  If
    # the legacy router wants OCR but no literal/compact cue can be extracted,
    # keep OCR as an evidence channel with no lexical union rather than inventing
    # a huge low-precision search string.
    if float(channel_weights.get("asr", 0.0) or 0.0) > 0 and not asr_terms:
        asr_terms.extend(_deterministic_asr_topic_cues(query_text))

    object_terms: List[str] = []
    notes = ""
    planner_used = False
    planner_trace: Dict[str, object] = {}
    planner_translation_en = ""
    planner_visual_en: List[str] = []
    planner_events: List[Dict[str, object]] = []
    discriminative_details: List[str] = []
    structured_facets_en: List[str] = []
    open_vocab_objects: List[str] = []
    role_slots: List[Dict[str, str]] = []

    if use_llm:
        from .query_planner import PaperGroundedQueryPlanner
        plan = PaperGroundedQueryPlanner(project_root).plan(
            query_text,
            analysis,
        )
        planner_trace = {
            "used": bool(plan.get("used", False)),
            "partial": bool(plan.get("partial", False)),
            "cache_hit": bool(plan.get("cache_hit", False)),
            "reason": str(plan.get("reason", "")),
            "query_type": str(plan.get("query_type", "")),
            "metrics": dict(plan.get("metrics") or {}),
        }
        if plan.get("used"):
            planner_used = True
            planner_translation_en = str(
                plan.get("translation_en", "")
            ).strip()
            planner_visual_en = _unique(
                list(plan.get("visual_prompts_en") or []),
                limit=3,
            )
            planner_events = [
                {
                    "text_vi": str(row.get("text_vi", "")).strip(),
                    "text_en": str(row.get("text_en", "")).strip(),
                    "ocr_terms": [str(x).strip() for x in list(row.get("ocr_terms") or []) if str(x).strip()][:3],
                    "asr_terms": [str(x).strip() for x in list(row.get("asr_terms") or []) if 1 < len(str(x).split()) <= 8][:3],
                    "object_terms": [str(x).strip() for x in list(row.get("object_terms") or []) if str(x).strip()][:4],
                }
                for row in list(plan.get("events") or [])
                if isinstance(row, dict)
                and str(row.get("text_vi", "")).strip()
                and str(row.get("text_en", "")).strip()
            ][:5]
            for _ocr in list(plan.get("ocr_terms") or []):
                _cue = _source_grounded_term(
                    _clean_ocr_cue(_ocr, max_chars=100),
                    query_text,
                    max_words=8,
                )
                if _cue:
                    ocr_terms.append(_cue)
            for _asr in list(plan.get("asr_terms") or []):
                _cue = _source_grounded_term(
                    _asr,
                    query_text,
                    max_words=8,
                )
                if _cue:
                    asr_terms.append(_cue)
            role_slots = _sanitize_role_slots(
                list(plan.get("role_slots") or []),
                query_text,
            )
            object_terms += list(
                plan.get("object_terms") or []
            )
            discriminative_details = _unique(
                list(plan.get("discriminative_details") or []), limit=8
            )
            structured_facets_en = _unique(
                list(plan.get("structured_facets_en") or []), limit=8
            )
            open_vocab_objects = _unique(
                list(plan.get("open_vocab_objects") or []), limit=6
            )
            if lecture_embedded_guard:
                open_vocab_objects = [
                    obj
                    for obj in open_vocab_objects
                    if str(obj).strip().casefold()
                    not in _GENERIC_PRESENTATION_OPEN_VOCAB
                ]
            notes = str(plan.get("notes", ""))

            if str(plan.get("query_type", "")) == "structured_single":
                if lecture_embedded_guard:
                    query_mode = "complex_single"
                    routing_reason["visual"] = (
                        "experimental lecture embedded-content guard: "
                        "planner structured_single -> complex_single"
                    )
                else:
                    query_mode = "structured_single"
                temporal = False
                events = []

            # Only a genuine multi-event planner output can replace event
            # boundaries. Full-query VI retrieval remains active regardless.
            if (
                str(plan.get("query_type", ""))
                == "multi_event"
                and len(planner_events) >= 2
            ):
                events = _unique(
                    [
                        row["text_vi"]
                        for row in planner_events
                    ],
                    limit=5,
                )
                temporal = True
                query_mode = "temporal_multi_llm"

    if float(channel_weights.get("asr", 0.0) or 0.0) > 0:
        asr_terms.extend(_extract_source_asr_entities(query_text))
        asr_terms.extend(_deterministic_asr_topic_cues(query_text))

    # Planner may return speculative channel cues even when deterministic
    # routing disabled that modality. Never allow those terms to silently turn
    # a channel back on.
    if float(channel_weights.get("asr", 0.0) or 0.0) <= 0:
        asr_terms = []
    else:
        asr_terms = [
            x for x in _unique(
                [
                    _source_grounded_term(term, query_text, max_words=8)
                    for term in asr_terms
                ],
                limit=8,
            )
            if x
        ]
        asr_terms, generic_asr_terms = _filter_discriminative_asr_terms(asr_terms)
        if generic_asr_terms:
            routing_reason["asr"] = (
                str(routing_reason.get("asr", ""))
                + " | experimental generic-ASR suppressed: "
                + ", ".join(generic_asr_terms)
            ).strip(" |")
        if not asr_terms:
            channel_weights["asr"] = 0.0
            routing_reason["asr"] = (
                str(routing_reason.get("asr", ""))
                + " | effective=0: no discriminative source-language ASR terms"
            ).strip(" |")

    if float(channel_weights.get("ocr", 0.0) or 0.0) <= 0:
        ocr_terms = []
        ocr_local_terms = [
            x for x in _unique(ocr_local_terms, limit=6)
            if _source_grounded_term(x, query_text, max_words=3)
        ]
    else:
        ocr_terms = _unique(
            [
                x for x in (
                    _source_grounded_term(term, query_text, max_words=8)
                    for term in ocr_terms
                )
                if x
            ],
            limit=8,
        )
        ocr_local_terms = [
            x for x in _unique(
                [
                    _source_grounded_term(term, query_text, max_words=3)
                    for term in ocr_local_terms
                ],
                limit=5,
            )
            if x
        ]
        if not ocr_terms and not ocr_local_terms:
            channel_weights["ocr"] = 0.0
            routing_reason["ocr"] = (
                str(routing_reason.get("ocr", ""))
                + " | effective=0: no grounded source-language terms"
            ).strip(" |")

    _strong_asr_keys = {term.casefold() for term in asr_terms}
    asr_weak_terms = [
        x for x in _unique(
            [
                _source_grounded_term(term, query_text, max_words=8)
                for term in asr_weak_terms
            ],
            limit=6,
        )
        if x and x.casefold() not in _strong_asr_keys
    ]
    if not asr_weak_terms:
        channel_weights.pop("asr_weak", None)

    planner_detail_facets = _unique(
        structured_facets_en + discriminative_details,
        limit=8,
    )
    if planner_detail_facets:
        facets = _unique(facets + planner_detail_facets, limit=12)
        for facet in planner_detail_facets:
            facet_weights[facet] = max(
                float(facet_weights.get(facet, 0.0)),
                0.98 if query_mode == "structured_single" else 0.88,
            )

    constraints: List[ObjectConstraint] = _deterministic_object_constraints(query_text)

    # Keep only legacy count constraints that map to an actual frozen YOLO
    # class.  V6 accidentally created constraints such as "vật" and "hat",
    # which cannot be satisfied by COCO YOLO and distort the score.
    stylized_person_query = bool(re.search(
        r"\b(?:nhân\s+vật(?:\s+người)?\s+(?:3d|ba\s+chiều|hoạt\s+hình)|(?:người|nhân\s+vật)\s+3d)\b",
        str(query_text),
        re.I,
    ))

    legacy_aliases = {
        "person": "person",
        "người": "person",
        "vận động viên": "person",
        "tay đua": "person",
        "xe đạp": "bicycle",
        "bicycle": "bicycle",
        "xe máy": "motorcycle",
        "motorcycle": "motorcycle",
        "ô tô": "car",
        "car": "car",
    }
    for ev in analysis.get("events", []):
        for c in ev.get("weak_constraints", []) or []:
            if c.get("type") != "count":
                continue
            target = str(c.get("target", "")).strip().casefold()
            name = legacy_aliases.get(target)
            if name == "person" and stylized_person_query:
                continue
            if name not in _YOLO_CANONICAL:
                continue
            value = c.get("value")
            constraints.append(
                ObjectConstraint(
                    name=name,
                    count=int(value) if value is not None else None,
                    comparator=str(c.get("comparator", "approx")),
                )
            )

    for t in object_terms:
        canonical = _YOLO_ALIASES.get(t.casefold())
        if canonical in _YOLO_CANONICAL:
            constraints.append(ObjectConstraint(name=canonical))

    merged: Dict[str, ObjectConstraint] = {}
    for c in constraints:
        prev = merged.get(c.name)
        if prev is None or (prev.count is None and c.count is not None):
            merged[c.name] = c
    constraints = list(merged.values())

    visual += events
    dropped_lecture_prompts: List[str] = []
    if lecture_embedded_guard:
        visual, prompt_weights, dropped_lecture_prompts = _drop_generic_lecture_prompts(
            visual,
            prompt_weights,
        )
        if dropped_lecture_prompts:
            routing_reason["visual"] = (
                str(routing_reason.get("visual", ""))
                + " | dropped generic lecture-only prompts: "
                + "; ".join(dropped_lecture_prompts[:3])
            ).strip(" |")

    final_visual = _unique(visual, limit=12)
    for ptext in final_visual:
        prompt_weights.setdefault(
            ptext,
            0.82 if ptext != str(query_text).strip() else 1.0,
        )

    # Planner-first English branch: translation + variants + events came
    # from one Gemini call. Avoid a second translation call when the planner
    # succeeds; fall back to the old translator only if planning fails.
    visual_en: List[str] = []
    visual_en_weights: Dict[str, float] = {}
    visual_language_trace: Dict[str, object] = {}
    event_specs: List[EventSpec] = [
        EventSpec(text_vi=event)
        for event in _unique(events, limit=6)
    ]

    if planner_used and planner_translation_en:
        visual_en.append(planner_translation_en)
        visual_en_weights[planner_translation_en] = 1.0

        for prompt in planner_visual_en:
            if (
                prompt.casefold()
                == planner_translation_en.casefold()
            ):
                continue
            visual_en.append(prompt)
            visual_en_weights[prompt] = 0.90

        if lecture_embedded_guard:
            conjunctive = _embedded_conjunctive_variant(
                structured_facets_en,
                discriminative_details,
            )
            if conjunctive:
                visual_en.append(conjunctive)
                visual_en_weights[conjunctive] = 1.00
                routing_reason["visual"] = (
                    str(routing_reason.get("visual", ""))
                    + " | added embedded-content conjunctive EN variant"
                ).strip(" |")

        visual_en = _unique(visual_en, limit=6)
        visual_en_weights = {
            prompt: float(
                visual_en_weights.get(prompt, 0.90)
            )
            for prompt in visual_en
        }

        planner_event_map = {
            re.sub(r"\s+", " ", str(row["text_vi"]))
            .strip().casefold(): row
            for row in planner_events
        }
        translated_events: List[EventSpec] = []
        for event in event_specs:
            event_key = re.sub(r"\s+", " ", event.text_vi).strip().casefold()
            event_row = planner_event_map.get(event_key, {})
            translated_events.append(
                EventSpec(
                    text_vi=event.text_vi,
                    text_en=str(event_row.get("text_en", "")).strip(),
                    weight=event.weight,
                    ocr_terms=[
                        x for x in (
                            _source_grounded_term(term, query_text, max_words=6)
                            for term in list(event_row.get("ocr_terms", []))
                        )
                        if x
                    ][:3],
                    asr_terms=[
                        x for x in (
                            _source_grounded_term(term, query_text, max_words=6)
                            for term in list(event_row.get("asr_terms", []))
                        )
                        if x
                    ][:3],
                    object_terms=list(event_row.get("object_terms", [])),
                )
            )
        event_specs = translated_events

        metrics = dict(
            planner_trace.get("metrics") or {}
        )
        visual_language_trace = {
            "enabled": True,
            "provider": "gemini-query-planner",
            "model": str(
                metrics.get("model_name", "")
            ),
            "requested_model": str(
                metrics.get(
                    "requested_model_name",
                    "",
                )
            ),
            "cache_hit": bool(
                planner_trace.get(
                    "cache_hit",
                    False,
                )
            ),
            "translated": 1,
            "variants": len(planner_visual_en),
            "events": len(event_specs),
            "failed": 0,
        }

    elif visual_language is not None:
        try:
            translation_inputs = _unique(
                final_visual[:8]
                + [event.text_vi for event in event_specs],
                limit=14,
            )
            compiled = visual_language.compile_many(
                translation_inputs
            )
            compiled_by_raw = {
                str(row.get("raw", "")): row
                for row in compiled
                if str(row.get("raw", "")).strip()
            }

            for raw_prompt in final_visual[:8]:
                row = compiled_by_raw.get(
                    raw_prompt,
                    {},
                )
                canonical = str(
                    row.get("canonical", "")
                    or ""
                ).strip()
                if (
                    not canonical
                    or canonical.casefold()
                    == raw_prompt.casefold()
                ):
                    continue
                visual_en.append(canonical)
                visual_en_weights[canonical] = max(
                    visual_en_weights.get(
                        canonical,
                        0.0,
                    ),
                    float(
                        prompt_weights.get(
                            raw_prompt,
                            1.0,
                        )
                    ),
                )

            visual_en = _unique(
                visual_en,
                limit=8,
            )
            visual_en_weights = {
                prompt: float(
                    visual_en_weights.get(
                        prompt,
                        1.0,
                    )
                )
                for prompt in visual_en
            }

            translated_events: List[EventSpec] = []
            for event in event_specs:
                row = compiled_by_raw.get(
                    event.text_vi,
                    {},
                )
                canonical = str(
                    row.get("canonical", "")
                    or ""
                ).strip()
                if (
                    canonical.casefold()
                    == event.text_vi.casefold()
                ):
                    canonical = ""
                translated_events.append(
                    EventSpec(
                        text_vi=event.text_vi,
                        text_en=canonical,
                        weight=event.weight,
                    )
                )
            event_specs = translated_events
            visual_language_trace = dict(
                getattr(
                    visual_language,
                    "last_trace",
                    {},
                )
                or {}
            )
            if planner_used and not planner_translation_en:
                visual_language_trace = {
                    **visual_language_trace,
                    "fallback_reason": "planner_missing_translation_en",
                    "planner_partial": bool(
                        planner_trace.get("partial", False)
                    ),
                }

        except Exception as exc:
            visual_language_trace = {
                "enabled": True,
                "translated": 0,
                "failed": len(final_visual[:8]),
                "error": (
                    f"{type(exc).__name__}: "
                    f"{exc}"
                ),
            }

    return QuerySpec(
        raw_text=str(query_text),
        visual_prompts=final_visual,
        visual_prompt_weights={k: float(prompt_weights.get(k, 1.0)) for k in final_visual},
        visual_prompts_en=visual_en,
        visual_prompt_weights_en=visual_en_weights,
        visual_language_trace=visual_language_trace,
        visual_facets=facets,
        visual_facet_weights={k: float(facet_weights.get(k, 0.8)) for k in facets},
        events=_unique(events, limit=6),
        event_specs=event_specs,
        ocr_terms=_unique(ocr_terms, limit=8),
        ocr_local_terms=_unique(ocr_local_terms, limit=6),
        asr_terms=_unique(asr_terms, limit=8),
        asr_weak_terms=_unique(asr_weak_terms, limit=6),
        object_constraints=constraints,
        temporal=temporal,
        planner_used=planner_used,
        planner_notes=notes,
        planner_trace=planner_trace,
        discriminative_details=discriminative_details,
        structured_facets_en=structured_facets_en,
        open_vocab_objects=open_vocab_objects,
        role_slots=role_slots,
        query_mode=query_mode,
        strict_temporal=strict_temporal,
        channel_weights={str(k): float(v) for k, v in channel_weights.items()},
        routing_reason={str(k): str(v) for k, v in routing_reason.items()},
    )
