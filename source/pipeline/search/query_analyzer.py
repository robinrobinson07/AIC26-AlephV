from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_TEMPORAL_START = re.compile(
    r"^\s*(?:"
    r"tiếp\s+theo|tiếp\s+đến|sau\s+đó|sau\s+đấy|kế\s+đến|cuối\s+cùng|sau\s+cùng|"
    r"đoạn\s+clip\s+kết\s+thúc|mẫu\s+tin\s+kết\s+thúc|cảnh\s+cuối|"
    r"then|next|after(?:wards)?|subsequently|finally|the\s+clip\s+ends|at\s+the\s+end|later"
    r")\b",
    re.I,
)
_TEMPORAL_ANY = re.compile(
    r"\b(?:tiếp\s+theo|sau\s+đó|sau\s+đấy|kế\s+đến|cuối\s+cùng|sau\s+cùng|"
    r"bắt\s+đầu|kết\s+thúc|then|next|after(?:wards)?|subsequently|finally|begins?|ends?|later)\b",
    re.I,
)

# Explicit transitions that may occur *inside* one sentence.  AIC descriptions
# frequently write "..., tiếp đến ..." without a full stop, so sentence-only
# splitting merges two different visual events and dilutes both CLIP queries.
_TEMPORAL_INLINE = re.compile(
    r"(?:(?<=,)|(?<=;))\s*(?=(?:tiếp\s+đến|tiếp\s+theo|sau\s+đó|kế\s+đến|cuối\s+cùng|"
    r"then|next|after(?:wards)?|subsequently|finally)\b)",
    re.I,
)

_REPEAT_RE = re.compile(
    r"\b(?:lần\s+lượt\s+)?(?:xuất\s+hiện|appear(?:s|ed|ing)?)\s+"
    r"(?P<num>một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
    r"(?:lần|times?)\b",
    re.I,
)

# Some AIC descriptions encode a chronological story as consecutive sentences
# without explicit connectors such as "sau đó" / "tiếp theo".  Treat only
# strong state-changing/action cues as implicit transitions; ordinary descriptive
# continuation (clothes, left/right, another person in the same shot) stays in
# the same event.
_IMPLICIT_SEQUENCE_STRONG = re.compile(
    r"\b(?:"
    r"đi\s+giấu|mang\s+.+?\s+đi\s+giấu|đem\s+.+?\s+đi\s+giấu|giấu\s+(?:đi|vào|xuống)|"
    r"thức\s+dậy|đánh\s+thức|không\s+thấy|biến\s+mất|rời\s+đi|quay\s+lại|đi\s+tìm|"
    r"nhặt\s+lên|đặt\s+xuống|lấy\s+ra|cất\s+đi|mở\s+ra|đóng\s+lại|"
    r"wake(?:s|d)?\s+up|wakes?\s+(?:him|her|the)|hide(?:s|d)?\s+(?:it|the)|hid\s+(?:it|the)|"
    r"cannot\s+find|can't\s+find|does\s+not\s+find|disappears?|leaves?|returns?|goes?\s+to\s+find"
    r")\b",
    re.I,
)
_IMPLICIT_SEQUENCE_ASPECT = re.compile(
    r"\b(?:đã|rồi|bỗng|liền|suddenly|already)\b", re.I
)
_CONTINUATION_START = re.compile(
    r"^\s*(?:"
    r"bên\s+phải|bên\s+trái|bên\s+cạnh|ở\s+giữa|xung\s+quanh|trong\s+nhóm|"
    r"các\s+nguyên\s+liệu|phần\s+nguyên\s+liệu|người\s+phụ\s+nữ|người\s+đàn\s+ông|"
    r"chiếc|cái|phía\s+trước|phía\s+sau|đồng\s+thời|và\s+|"
    r"on\s+the\s+right|on\s+the\s+left|beside|around|the\s+ingredients|the\s+woman|the\s+man"
    r")\b",
    re.I,
)

# Details that are valuable for verification but often weaken first-stage CLIP recall.
_COUNT_RE = re.compile(
    r"\b(?:"
    r"(?:(?:chỉ\s+có|đúng|hơn|ít\s+nhất|khoảng)\s+)?(?:một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|\d+)\s+(?:người|chiếc|cái|nón|mũ|đĩa|bát|tô|ly|vật|miếng|thanh|lát)"
    r"|"
    r"(?:(?:only|exactly|more\s+than|over|at\s+least|about|approximately)\s+)?(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:people|persons?|hats?|caps?|plates?|bowls?|cups?|objects?|pieces?)"
    r")\b",
    re.I,
)
_COLOR_RE = re.compile(
    r"\b(?:màu\s+)?(?:đỏ|xanh(?:\s+đậm|\s+nhạt)?|trắng|đen|hồng(?:\s+tím)?|tím|vàng|cam|nâu|xám|"
    r"red|blue|white|black|pink|purple|yellow|orange|brown|gray|grey)\b",
    re.I,
)
_SPATIAL_RE = re.compile(
    r"\b(?:bên\s+phải|bên\s+trái|ở\s+giữa|xung\s+quanh|phía\s+trước|phía\s+sau|"
    r"on\s+the\s+right|on\s+the\s+left|in\s+the\s+center|around)\b",
    re.I,
)
_ACCESSORY_RE = re.compile(
    r"\b(?:đeo\s+kính|đội\s+(?:nón|mũ)|mặc\s+(?:vest|áo|quần|váy)|wearing\s+glasses|wearing\s+(?:(?:a|red|blue|white|black|yellow)\s+)?(?:hat|hats|cap|caps))\b",
    re.I,
)

_ASR_STRONG = re.compile(
    r"\b(?:nói|phát\s+biểu|trả\s+lời|đọc|hỏi|người\s+dẫn|mc|lời\s+thoại|âm\s+thanh|"
    r"says?|speaks?|speech|asks?|voice|narrat(?:or|ion))\b",
    re.I,
)
_ASR_WEAK = re.compile(
    r"\b(?:bản\s+tin|mẩu\s+tin|mẫu\s+tin|phóng\s+sự|chương\s+trình|"
    r"nghiên\s+cứu|đại\s+học|giới\s+thiệu\s+về|news|report|research|university)\b",
    re.I,
)
_EDUCATION_ASR = re.compile(
    r"\b(?:giáo\s+viên|giảng\s+bài|bài\s+giảng|lecture|teacher|lesson)\b",
    re.I,
)
_SPORTS_CONTEXT_ASR = re.compile(
    r"\b(?:đua\s+xe\s+đạp|tay\s+đua|vận\s+động\s+viên|về\s+đích|chặng\s+đua|cycling|cyclist|finish\s+line)\b",
    re.I,
)
_SPORTS_NAMED_CONTEXT = re.compile(
    r"\b(?:tỉnh|thành\s+phố|quận|huyện|đường|Estonia|Quảng\s+Nam|Khánh\s+Hòa)\b",
    re.I,
)
_OCR_STRONG = re.compile(
    r"\b(?:chữ|ghi|viết|biển\s+hiệu|bảng|logo|phụ\s+đề|dòng\s+chữ|màn\s+hình|tên\s+hiển\s+thị|"
    r"text|written|sign|logo|subtitle|caption|screen\s+shows?)\b",
    re.I,
)
_ACTION_HINT = re.compile(
    r"\b(?:đang|tập\s+thể\s+dục|chạm|cúi|xếp|đặt|lấy|cầm|đưa|quan\s+sát|đảo|luộc|hấp|chiên|"
    r"đi|chạy|ngồi|đứng|mỉm\s+cười|sắp\s+xếp|trình\s+bày|khai\s+thác|cân|"
    r"exercis|touch|bend|arrang|place|hold|weigh|inspect|boil|cook|stir|stand|sit|walk|run|smil)\w*\b",
    re.I,
)

_STRUCTURED_SINGLE_RE = re.compile(
    r"\b(?:slide|bài\s+giảng|bảng\s+số\s+liệu|bảng\s+biểu|biểu\s+đồ|sơ\s+đồ|"
    r"đề\s+thi|bản\s+đồ|khung\s+viền|thanh\s+tiêu\s+đề|tầng\s+\d+|"
    r"cột|hàng|ô\s+vuông|khối\s+hộp|diagram|table|chart|map|title\s+bar|border|tier|row|column)\b",
    re.I,
)


# A lecture/presentation can contain an ordinary semantic scene or illustration.
# In that case the hard part is the depicted content, not the slide layout.
_LECTURE_CONTAINER_RE = re.compile(
    r"\b(?:slide|bài\s+giảng|giảng\s+bài|giáo\s+viên|trình\s+chiếu|presentation(?:\s+slide)?|lecture(?:\s+slide)?|teacher)\b",
    re.I,
)
_EMBEDDED_CONTENT_RE = re.compile(
    r"\b(?:trên\s+slide\s+(?:bao\s+gồm|có|chứa)|"
    r"slide\s+(?:bao\s+gồm|có|chứa)|"
    r"bức\s+ảnh|ảnh\s+minh\s+họa|hình\s+ảnh\s+minh\s+họa|"
    r"nhân\s+vật|hoạt\s+hình|3d|ba\s+chiều|"
    r"photograph|photo|illustration|cartoon|3d\s+(?:figure|character))\b",
    re.I,
)
_LAYOUT_DOMINANT_RE = re.compile(
    r"\b(?:bảng\s+số\s+liệu|bảng\s+biểu|biểu\s+đồ|sơ\s+đồ|bản\s+đồ|"
    r"khung\s+viền|thanh\s+tiêu\s+đề|tầng\s+\d+|khối\s+hộp|"
    r"mũi\s+tên|ô\s+vuông|ma\s+trận|timeline|"
    r"diagram|table|chart|map|title\s+bar|border|tier|matrix|arrow)\b",
    re.I,
)


def _is_lecture_embedded_content_query(text: str) -> bool:
    """True when a lecture/slide query is mainly about depicted semantic content.

    Examples:
      - teacher + a photo of a woman on a sofa with laptop
      - slide with 3D characters + tug-of-war cartoon

    Counterexample:
      - 3-tier box diagram with arrows / borders / table / chart
    """
    raw = str(text or "")
    return bool(
        _LECTURE_CONTAINER_RE.search(raw)
        and _EMBEDDED_CONTENT_RE.search(raw)
        and not _LAYOUT_DOMINANT_RE.search(raw)
    )

_NUMBER_WORDS = {
    "một": 1, "hai": 2, "ba": 3, "bốn": 4, "năm": 5, "sáu": 6, "bảy": 7,
    "tám": 8, "chín": 9, "mười": 10,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10,
}


@dataclass
class PromptSpec:
    text: str
    kind: str
    weight: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class KISEvent:
    event_id: int
    text: str
    search_text: str
    prompt_specs: List[PromptSpec]
    importance: float = 1.0
    temporal_marker: bool = False
    weak_constraints: List[Dict[str, Any]] | None = None

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["prompt_specs"] = [p.to_dict() for p in self.prompt_specs]
        out["prompt_texts"] = [p.text for p in self.prompt_specs]  # backwards compatibility
        out["weak_constraints"] = self.weak_constraints or []
        return out


class KISQueryAnalyzer:
    """Deterministic query router for long-form KIS.

    Three modes are distinguished deliberately:
      * simple_single: short one-scene query -> mature hybrid baseline.
      * complex_single: one visual scene with many details -> short-anchor multi-prompt retrieval.
      * temporal_multi: multiple ordered visual events -> event retrieval + temporal alignment.

    Exact counts are relaxed in first-stage retrieval, while visual attributes such as
    colors/accessories remain in a primary prompt and also get a broader relaxed branch.
    """

    def __init__(self, *, max_events: int = 6, max_prompts_per_event: int = 6):
        self.max_events = int(max_events)
        self.max_prompts_per_event = int(max_prompts_per_event)

    @staticmethod
    def _clean(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip(" \t\r\n-•")

    @staticmethod
    def _strip_temporal_intro(text: str) -> str:
        pats = [
            r"^cảnh\s+quay\s+",
            r"^mẫu\s+tin\s+bắt\s+đầu\s+với\s+hình\s+ảnh\s+",
            r"^đoạn\s+(?:clip|phim)\s+bắt\s+đầu\s+(?:bằng\s+)?(?:cảnh\s+|hình\s+ảnh\s+)?",
            r"^đoạn\s+(?:clip|phim)\s+kết\s+thúc\s+(?:bằng\s+)?(?:cảnh\s+|hình\s+ảnh\s+)?",
            r"^tiếp\s+theo\s+(?:có\s+)?(?:hình\s+ảnh\s+)?",
            r"^sau\s+đó\s*,?\s*", r"^tiếp\s+đến\s+(?:là\s+)?", r"^kế\s+đến\s+(?:là\s+)?", r"^cuối\s+cùng\s*,?\s*",
            r"^chuyển\s+sang\s+(?:cảnh\s+|hình\s+ảnh\s+)?", r"^là\s+cảnh\s+",
            r"^the\s+clip\s+(?:begins?|starts?)\s+(?:with\s+)?",
            r"^the\s+clip\s+ends\s+(?:with\s+)?",
            r"^(?:then|next|afterwards|subsequently|finally)\s*,?\s*",
        ]
        out = text.strip()
        for pat in pats:
            out = re.sub(pat, "", out, flags=re.I)
        # Remove generic camera-language wrappers after temporal markers. They
        # carry no visual semantics and can weaken short CLIP event prompts.
        for pat in (
            r"^(?:hình\s+ảnh|cảnh)\s+(?:là\s+)?",
            r"^(?:có\s+)?cảnh\s+(?:một\s+)?",
            r"^(?:có\s+)?hình\s+ảnh\s+(?:một\s+)?",
            r"^(?:an?\s+)?(?:image|scene|shot)\s+(?:of\s+)?",
        ):
            out = re.sub(pat, "", out, flags=re.I)
        return out.strip(" ,.;")

    @staticmethod
    def _word_to_int(word: str) -> int | None:
        w = word.lower().strip()
        if w.isdigit():
            return int(w)
        return _NUMBER_WORDS.get(w)

    def _structured_constraints(self, text: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen = set()
        # Count phrases: parse Vietnamese and English into the same canonical schema.
        count_patterns = [
            re.compile(
                r"\b(?P<cmp>chỉ\s+có|đúng|hơn|ít\s+nhất|khoảng)?\s*"
                r"(?P<num>một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|\d+)\s+"
                r"(?P<target>người|chiếc|cái|nón|mũ|đĩa|bát|tô|ly|vật|miếng|thanh|lát)\b"
                r"(?P<qualifier>\s+(?:đeo\s+kính|đội\s+(?:(?:màu\s+)?(?:đỏ|xanh|trắng|đen|vàng)\s+)?(?:nón|mũ)))?",
                re.I,
            ),
            re.compile(
                r"\b(?P<cmp>only|exactly|more\s+than|over|at\s+least|about|approximately)?\s*"
                r"(?P<num>one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
                r"(?P<target>people|persons?|hats?|caps?|plates?|bowls?|cups?|objects?|pieces?)\b"
                r"(?P<qualifier>\s+(?:wearing\s+glasses|wearing\s+(?:(?:red|blue|white|black|yellow)\s+)?(?:hats?|caps?)))?",
                re.I,
            ),
        ]
        for count_pat in count_patterns:
            for m in count_pat.finditer(text):
                cmp_raw = (m.group("cmp") or "").lower()
                comparator = "exact"
                if "hơn" in cmp_raw or "more than" in cmp_raw or cmp_raw == "over":
                    comparator = "greater_than"
                elif "ít nhất" in cmp_raw or "at least" in cmp_raw:
                    comparator = "at_least"
                elif "khoảng" in cmp_raw or cmp_raw in {"about", "approximately"}:
                    comparator = "approx"
                target = m.group("target").lower()
                if target in {"people", "person", "persons"}:
                    target = "person"
                elif target in {"hat", "hats", "cap", "caps"}:
                    target = "hat"
                item = {
                    "type": "count",
                    "raw": m.group(0).strip(),
                    "value": self._word_to_int(m.group("num")),
                    "target": target,
                    "qualifier": (m.group("qualifier") or "").strip().lower() or None,
                    "comparator": comparator,
                }
                key = (item["type"], item["raw"].lower())
                if key not in seen:
                    seen.add(key); out.append(item)
        for m in _REPEAT_RE.finditer(text):
            item = {
                "type": "repeat_count",
                "raw": m.group(0).strip(),
                "value": self._word_to_int(m.group("num")),
            }
            key = (item["type"], item["raw"].lower())
            if key not in seen:
                seen.add(key); out.append(item)
        for rgx, ctype in ((_COLOR_RE, "color"), (_SPATIAL_RE, "spatial"), (_ACCESSORY_RE, "accessory")):
            for m in rgx.finditer(text):
                item = {"type": ctype, "raw": m.group(0).strip()}
                key = (ctype, item["raw"].lower())
                if key not in seen:
                    seen.add(key); out.append(item)
        return out

    @staticmethod
    def _remove_verification_details(text: str) -> str:
        out = text
        # Remove the numeric/comparator part but preserve the target noun.
        # "hơn 5 người" -> "người" is much better for CLIP than deleting it.
        preserve_target = re.compile(
            r"\b(?:chỉ\s+có\s+|đúng\s+|hơn\s+|ít\s+nhất\s+|khoảng\s+)?"
            r"(?:một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|\d+)\s+"
            r"(?P<target>người|chiếc|cái|nón|mũ|đĩa|bát|tô|ly|vật|miếng|thanh|lát)\b",
            re.I,
        )
        out = preserve_target.sub(lambda m: m.group("target"), out)
        preserve_target_en = re.compile(
            r"\b(?:(?:only|exactly|more\s+than|over|at\s+least|about|approximately)\s+)?"
            r"(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
            r"(?P<target>people|persons?|hats?|caps?|plates?|bowls?|cups?|objects?|pieces?)\b",
            re.I,
        )
        out = preserve_target_en.sub(lambda m: m.group("target"), out)
        # Color is often useful but should not dominate. Remove only explicit "màu X" forms here.
        out = re.sub(r"\bmàu\s+(?:đỏ|xanh(?:\s+đậm|\s+nhạt)?|trắng|đen|hồng(?:\s+tím)?|tím|vàng|cam|nâu|xám)\b", "", out, flags=re.I)
        # Exact repetition counts are verification evidence, not a useful CLIP
        # phrase.  Preserve the action itself: "xuất hiện bốn lần" -> "xuất hiện".
        out = _REPEAT_RE.sub(lambda m: "xuất hiện" if re.search(r"xuất", m.group(0), re.I) else "appears", out)
        out = re.sub(r"\b(?:chỉ\s+có|đúng\s+có)\b", "", out, flags=re.I)
        out = re.sub(r"\s+", " ", out)
        out = re.sub(r"\s+,", ",", out)
        return out.strip(" ,.;")

    @staticmethod
    def _remove_numeric_details(text: str) -> str:
        """Relax exact counts/repetitions while preserving visual attributes.

        Colors, accessories and spatial relations are often genuinely
        discriminative (red shirt, wearing glasses, on the left). V7 keeps them
        in the primary prompt and only removes them in a lower-weight relaxed
        recall prompt.
        """
        out = text
        preserve_target = re.compile(
            r"\b(?:chỉ\s+có\s+|đúng\s+|hơn\s+|ít\s+nhất\s+|khoảng\s+)?"
            r"(?:một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|\d+)\s+"
            r"(?P<target>người|chiếc|cái|nón|mũ|đĩa|bát|tô|ly|vật|miếng|thanh|lát)\b",
            re.I,
        )
        out = preserve_target.sub(lambda m: m.group("target"), out)
        preserve_target_en = re.compile(
            r"\b(?:(?:only|exactly|more\s+than|over|at\s+least|about|approximately)\s+)?"
            r"(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+"
            r"(?P<target>people|persons?|hats?|caps?|plates?|bowls?|cups?|objects?|pieces?)\b",
            re.I,
        )
        out = preserve_target_en.sub(lambda m: m.group("target"), out)
        out = _REPEAT_RE.sub(lambda m: "xuất hiện" if re.search(r"xuất", m.group(0), re.I) else "appears", out)
        out = re.sub(r"\b(?:chỉ\s+có|đúng\s+có)\b", "", out, flags=re.I)
        out = re.sub(r"\s+", " ", out)
        out = re.sub(r"\s+,", ",", out)
        return out.strip(" ,.;")

    def _sentences(self, text: str) -> List[str]:
        parts = [self._clean(x) for x in _SENTENCE_SPLIT.split(text) if self._clean(x)]
        if len(parts) <= 1:
            semi = [self._clean(x) for x in re.split(r"\s*;\s*", text) if self._clean(x)]
            if len(semi) > 1:
                return semi
        return parts or [self._clean(text)]

    def _split_temporal_units(self, sentences: List[str]) -> List[str]:
        units: List[str] = []
        for sent in sentences:
            parts = [self._clean(x) for x in _TEMPORAL_INLINE.split(sent) if self._clean(x)]
            units.extend(parts or [self._clean(sent)])
        return units

    @staticmethod
    def _implicit_temporal_transition(previous: str, current: str) -> bool:
        """Conservatively detect narrative progression without explicit markers.

        We only split on strong state-changing cues.  This intentionally does
        *not* split same-shot descriptive continuations such as "Bên phải là..."
        or "Ông cầm...".
        """
        prev = previous.strip()
        cur = current.strip()
        if not prev or not cur:
            return False
        if _TEMPORAL_START.search(cur):
            return True

        strong = bool(_IMPLICIT_SEQUENCE_STRONG.search(cur))
        if strong:
            # A strong transition is enough when the previous sentence already
            # contains a visible action/state, which is the common AIC narrative
            # pattern: play -> hide -> wake/search.
            return bool(_ACTION_HINT.search(prev) or _IMPLICIT_SEQUENCE_STRONG.search(prev))

        # "đã" by itself is too broad.  Use it only when the current sentence
        # contains a concrete action and is not a purely spatial/descriptive
        # continuation of the same shot.
        if _IMPLICIT_SEQUENCE_ASPECT.search(cur) and _ACTION_HINT.search(cur):
            if _CONTINUATION_START.search(cur) and not _IMPLICIT_SEQUENCE_STRONG.search(cur):
                return False
            return bool(_ACTION_HINT.search(prev))
        return False

    def _group_events(self, sentences: List[str], *, implicit_temporal: bool = False) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        for sent in sentences:
            temporal = bool(_TEMPORAL_START.search(sent))
            implicit = False
            if not groups:
                groups.append({"sentences": [sent], "temporal": temporal, "implicit_temporal": False})
                continue

            if implicit_temporal and not temporal:
                previous = groups[-1]["sentences"][-1]
                implicit = self._implicit_temporal_transition(previous, sent)

            # Explicit temporal markers always split.  Implicit splits are
            # deliberately conservative and only enabled by the KIS path; QA's
            # stable retrieval profile keeps the old grouping behavior.
            if temporal or implicit:
                groups.append({"sentences": [sent], "temporal": True, "implicit_temporal": implicit})
            else:
                groups[-1]["sentences"].append(sent)
        if len(groups) > self.max_events:
            head = groups[: self.max_events - 1]
            tail_sentences: List[str] = []
            tail_temporal = False
            tail_implicit = False
            for g in groups[self.max_events - 1:]:
                tail_sentences.extend(g["sentences"])
                tail_temporal = tail_temporal or bool(g["temporal"])
                tail_implicit = tail_implicit or bool(g.get("implicit_temporal"))
            groups = head + [{"sentences": tail_sentences, "temporal": tail_temporal, "implicit_temporal": tail_implicit}]
        return groups

    @staticmethod
    def _is_verification_heavy(sentence: str) -> bool:
        words = max(len(sentence.split()), 1)
        detail_hits = len(_COUNT_RE.findall(sentence)) + len(_COLOR_RE.findall(sentence)) + len(_ACCESSORY_RE.findall(sentence))
        has_action = bool(_ACTION_HINT.search(sentence))
        return detail_hits >= 2 and not has_action and words <= 28

    def _prompt_specs_for_group(self, group: Dict[str, Any]) -> List[PromptSpec]:
        sentences = [self._strip_temporal_intro(s) for s in group["sentences"]]
        sentences = [s for s in sentences if s]
        specs: List[PromptSpec] = []

        semantic_sentences = [s for s in sentences if not self._is_verification_heavy(s)] or sentences[:1]
        combined_specific = self._remove_numeric_details(" ".join(semantic_sentences))
        combined_relaxed = self._remove_verification_details(" ".join(semantic_sentences))
        combined_full = self._strip_temporal_intro(" ".join(sentences))

        # Primary prompts preserve colors/accessories/spatial relations. Exact
        # counts/repetition are relaxed because CLIP is unreliable at counting.
        for s in semantic_sentences:
            specific = self._remove_numeric_details(s)
            clauses = [self._clean(x) for x in re.split(r"[,;:]", specific) if self._clean(x)]
            action_clauses = [c for c in clauses if 4 <= len(c.split()) <= 24 and _ACTION_HINT.search(c)]
            generic = re.compile(r"^(?:đang\s+)?(?:ngồi|đứng|đi|mỉm\s+cười|sit|stand|walk|smil)", re.I)
            action_clauses.sort(key=lambda c: (0 if generic.search(c) else 1, min(len(c.split()), 20)), reverse=True)
            for c in action_clauses[:2]:
                specs.append(PromptSpec(c, "anchor_clause_specific", 1.00 if not generic.search(c) else 0.82))

            if 4 <= len(specific.split()) <= 28:
                specs.append(PromptSpec(specific, "anchor_sentence_specific", 0.98))
            elif len(specific.split()) > 28 and clauses:
                useful = [c for c in clauses if len(c.split()) >= 4][:2]
                if useful:
                    specs.append(PromptSpec(", ".join(useful), "anchor_compact_specific", 0.95))

            relaxed = self._remove_verification_details(s)
            if relaxed and relaxed.lower() != specific.lower() and len(relaxed.split()) >= 4:
                specs.append(PromptSpec(relaxed, "anchor_relaxed", 0.72))

        # A detail-only sentence can still contain useful visible attributes
        # (glasses, red hats, left/right). Keep one count-relaxed attribute
        # prompt as auxiliary evidence instead of deleting the sentence.
        for s in sentences:
            if not self._is_verification_heavy(s):
                continue
            attr = self._remove_numeric_details(s)
            if attr and len(attr.split()) >= 3:
                specs.append(PromptSpec(attr, "attribute_specific", 0.76))

        if combined_specific:
            specs.append(PromptSpec(combined_specific, "scene_core_specific", 0.90))
        if combined_relaxed and combined_relaxed.lower() != combined_specific.lower():
            specs.append(PromptSpec(combined_relaxed, "scene_core_relaxed", 0.68))
        if combined_full:
            specs.append(PromptSpec(combined_full, "full_context", 0.62))

        best: Dict[str, PromptSpec] = {}
        order: List[str] = []
        for p in specs:
            text = self._clean(p.text)
            if len(text.split()) < 3:
                continue
            key = re.sub(r"[^\wÀ-ỹ]+", " ", text.lower(), flags=re.UNICODE).strip()
            if key not in best:
                best[key] = PromptSpec(text, p.kind, p.weight)
                order.append(key)
            elif p.weight > best[key].weight:
                best[key] = PromptSpec(text, p.kind, p.weight)
        out = [best[k] for k in order]
        out.sort(key=lambda p: p.weight, reverse=True)
        return out[: self.max_prompts_per_event]

    def analyze(self, query_text: str, *, implicit_temporal: bool = True) -> Dict[str, Any]:
        raw = self._clean(query_text)
        sentences = self._sentences(raw)
        event_units = self._split_temporal_units(sentences)
        groups = self._group_events(event_units, implicit_temporal=implicit_temporal)

        events: List[KISEvent] = []
        for i, g in enumerate(groups, start=1):
            full = self._clean(" ".join(g["sentences"]))
            specs = self._prompt_specs_for_group(g)
            search_text = specs[0].text if specs else self._remove_verification_details(full)
            events.append(
                KISEvent(
                    event_id=i,
                    text=full,
                    search_text=search_text,
                    prompt_specs=specs or [PromptSpec(full, "fallback", 1.0)],
                    importance=1.0,
                    temporal_marker=bool(g["temporal"]),
                    weak_constraints=self._structured_constraints(full),
                )
            )

        explicit_temporal = len(events) > 1 and (
            any(e.temporal_marker for e in events[1:]) or bool(_TEMPORAL_ANY.search(raw))
        )
        constraints = self._structured_constraints(raw)
        word_count = len(raw.split())

        if len(events) > 1:
            query_mode = "temporal_multi"
        elif (
            _STRUCTURED_SINGLE_RE.search(raw)
            and not _is_lecture_embedded_content_query(raw)
        ):
            query_mode = "structured_single"
        elif word_count >= 18 or len(constraints) >= 2 or len(sentences) >= 2:
            query_mode = "complex_single"
        else:
            query_mode = "simple_single"

        # Conservative routing: a channel is not allowed to participate merely
        # because it exists.  Short visual queries such as "black monkey" were
        # being polluted by OCR/ASR/object evidence from unrelated frames.
        # Enable lexical channels only when the query itself contains a cue.
        if _ASR_STRONG.search(raw):
            asr_w = 0.95
            asr_reason = "explicit speech/audio cue"
        elif _ASR_WEAK.search(raw):
            asr_w = 0.40
            asr_reason = "broadcast/research/topic cue"
        elif _EDUCATION_ASR.search(raw):
            asr_w = 0.35
            asr_reason = "education/lecture weak transcript rescue"
        elif _SPORTS_CONTEXT_ASR.search(raw) and _SPORTS_NAMED_CONTEXT.search(raw):
            asr_w = 0.35
            asr_reason = "sports + named context weak transcript rescue"
        else:
            asr_w = 0.0
            asr_reason = "disabled: no transcript cue"

        if _OCR_STRONG.search(raw):
            ocr_w = 1.0
            ocr_reason = "explicit text/OCR cue"
        elif query_mode == "structured_single":
            ocr_w = 0.55
            ocr_reason = "structured slide/table weak OCR rescue"
        else:
            ocr_w = 0.0
            ocr_reason = "disabled: no text cue"

        caption_w = 0.0
        caption_reason = "not active in production ranking"

        global_visual_query = " ; ".join(e.search_text for e in events if e.search_text)
        if len(global_visual_query.split()) > 34:
            global_visual_query = " ; ".join((e.prompt_specs[0].text if e.prompt_specs else e.search_text) for e in events)

        return {
            "query_type": "kis",
            "analyzer_version": "v8.5-narrative-temporal-prompts" if implicit_temporal else "v7-paper-grounded-prompts-qa-stable",
            "query_mode": query_mode,
            "implicit_temporal_enabled": bool(implicit_temporal),
            "raw_text": raw,
            "word_count": word_count,
            "complex_query": query_mode != "simple_single",
            "strict_temporal": explicit_temporal,
            "global_visual_query": global_visual_query or raw,
            "events": [e.to_dict() for e in events],
            "verification_constraints": constraints,
            "channel_weights": {
                "visual": 1.0,
                "asr": asr_w,
                "ocr": ocr_w,
                "caption": caption_w,
            },
            # Simple queries are deliberately visual-only. OpenImages object
            # scores are noisy enough to boost costumes/illustrations over the
            # requested literal object, so object/meta priors are reserved for
            # complex modes where they are only weak tie-breakers.
            "object_weight": 0.0,
            "metadata_weight": 0.0,
            "routing_reason": {
                "asr": asr_reason,
                "ocr": ocr_reason,
                "caption": caption_reason,
            },
        }
