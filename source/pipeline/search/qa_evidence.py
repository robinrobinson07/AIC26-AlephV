from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageOps


@dataclass
class QAPlan:
    """Small, deterministic QA router. Keep this conservative.

    It does not try to solve the question. It only decides what kind of short
    answer the VLM should produce and how much visual detail to preserve.
    """

    answer_type: str
    answer_instruction: str
    grid_profile: str
    max_new_tokens: int
    max_frames: int
    context_margin_s: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class QAQueryAnalyzer:
    READ_NUMBER = "read_number"
    COUNT = "count"
    IDENTIFY = "identify"
    READ_TEXT = "read_text"
    ATTRIBUTE = "attribute"
    FREE_SHORT = "free_short"

    def localization_text(self, question: str) -> str:
        """Extract the scene description used for retrieval, not the requested answer.

        AIC QA prompts often contain a long KIS-like description followed by a
        short question (number/name/count). Encoding the final question into
        CLIP dilutes the visual anchor, so remove only the interrogative tail.
        The original question is still passed unchanged to the VLM.
        """
        raw = " ".join(str(question).strip().split())
        if not raw:
            return raw

        # Prefer an explicit final question sentence.
        qmark = raw.rfind("?")
        prefix = raw[:qmark].strip() if qmark >= 0 else raw
        # Vietnamese/English QA-tail cues. Keep the descriptive prefix whenever
        # it is substantial enough to localize a scene.
        patterns = [
            r"\bcon\s+số\s+(?:hiển\s+thị|được\s+ghi|ghi|được\s+viết|viết)\b",
            r"\bcó\s+bao\s+nhiêu\b",
            r"\b(?:số|con\s+số)[^?.!,]{0,100}\b(?:số\s+mấy|là\s+số\s+mấy|bao\s+nhiêu)\b",
            r"\btên\s+(?:của\s+)?[^?.!,]{0,80}\s+là\s+gì\b",
            r"\b(?:what\s+number|how\s+many|what\s+is\s+the\s+name|name\s+of\s+the)\b",
            r"\b(?:màu\s+gì|what\s+colou?r|ghi\s+gì|what\s+is\s+written)\b",
        ]
        cut = None
        for pat in patterns:
            m = re.search(pat, prefix, flags=re.I)
            if m and len(prefix[:m.start()].split()) >= 7:
                cut = m.start() if cut is None else min(cut, m.start())
        if cut is not None:
            prefix = prefix[:cut].strip(" ,.;:-")

        # If the last sentence is clearly interrogative but has no '?', drop it.
        parts = [x.strip() for x in re.split(r"(?<=[.!])\s+", prefix) if x.strip()]
        if len(parts) > 1 and re.search(r"(?:bao\s+nhiêu|là\s+gì|what|how\s+many|which)\b", parts[-1], re.I):
            candidate = " ".join(parts[:-1]).strip()
            if len(candidate.split()) >= 7:
                prefix = candidate

        # Short QA prompts are often pure interrogatives rather than a long
        # KIS-like description.  Convert the interrogative into a declarative
        # visual anchor instead of asking CLIP to embed the counting question.
        # Example: "ông lão bắt được bao nhiêu con cá" ->
        #          "ông lão bắt được con cá".
        if len(prefix.split()) <= 14:
            prefix = re.sub(r"\b(?:có\s+)?bao\s+nhiêu\b", "", prefix, flags=re.I)
            prefix = re.sub(r"\bhow\s+many\b", "", prefix, flags=re.I)
            prefix = re.sub(r"\bwhat\s+number\b", "number", prefix, flags=re.I)
            prefix = re.sub(r"\s+", " ", prefix).strip(" ,.;:-?")
        return prefix or raw

    def localization_anchors(self, question: str) -> List[str]:
        """Split a QA scene description into a few visual event anchors.

        The retrieval problem is different from answer extraction.  A long QA
        description often contains two or more rare visual events (for example
        "fish on a scale" followed by "a person holding another fish by the
        tail").  Encoding the whole sentence into one CLIP vector can collapse
        those constraints into the generic noun "fish".  Keep the split purely
        syntactic and conservative: no LLM, no guessed ontology.
        """
        text = self.localization_text(question)
        if not text:
            return []

        # Temporal connectors can occur after a comma, not only between full
        # sentences.  Keep the connector out of the actual CLIP text.
        connector = re.compile(
            r"\s*(?:[.;]|,?\s+(?:sau\s+đó|sau\s+đấy|tiếp\s+đến|tiếp\s+theo|kế\s+đến|rồi|"
            r"sau\s+cùng|cuối\s+cùng|after\s+that|then|next|finally))\s*",
            flags=re.I,
        )
        parts = [x.strip(" ,.;:-") for x in connector.split(text) if x and x.strip(" ,.;:-")]
        if not parts:
            parts = [text]

        cleaned: List[str] = []
        for part in parts:
            x = re.sub(
                r"^(?:hình\s+ảnh|đoạn\s+phim|đoạn\s+clip|video|cảnh\s+quay)\s+(?:cho\s+thấy\s+|ghi\s+lại\s+|mô\s+tả\s+)?",
                "",
                part,
                flags=re.I,
            ).strip(" ,.;:-")
            # "có cảnh ..." is boilerplate, while the noun/action after it is
            # the useful visual concept.
            x = re.sub(r"^(?:có\s+)?cảnh\s+", "", x, flags=re.I).strip()
            x = re.sub(
                r"^(?:sau\s+đó|sau\s+đấy|tiếp\s+đến|tiếp\s+theo|kế\s+đến|rồi|after\s+that|then|next)\s*[,;:-]?\s*",
                "",
                x,
                flags=re.I,
            ).strip()
            # Defensive guard: answer-tail interrogatives must never become CLIP anchors.
            if re.search(r"(?:số\s+mấy|bao\s+nhiêu|là\s+gì|what\s+number|how\s+many)\s*\??$", x, re.I):
                continue
            if x and len(x.split()) >= 2:
                cleaned.append(x)

        # Avoid exploding a long description into many weak fragments.  Three
        # anchors are enough for QA candidate localization; preserve order.
        if len(cleaned) > 3:
            cleaned = cleaned[:3]
        return cleaned or [text]

    def analyze(self, question: str) -> QAPlan:
        q = " ".join(str(question).strip().lower().split())

        # Number-reading must be checked before generic "bao nhiêu/how many".
        read_number = bool(
            re.search(
                r"(?:"
                r"con\s+số|"
                r"số\s+(?:hiển\s+thị|ghi|được\s+ghi)|"
                r"(?:là\s+)?số\s+mấy|"
                r"what\s+number|"
                r"number\s+(?:shown|displayed|written)|"
                r"(?:biển\s+báo|cân).{0,60}(?:bao\s+nhiêu|là\s+bao\s+nhiêu)|"
                r"(?:lượng|khối\s+lượng|trọng\s+lượng).{0,60}\bbao\s+nhiêu\b"
                r")",
                q,
            )
        )
        count = bool(
            re.search(
                r"(?:"
                r"(?:có|gồm|bao\s+gồm)\s+(?:tất\s+cả\s+)?bao\s+nhiêu|"
                r"bao\s+nhiêu\s+(?:"
                r"con|người|chiếc|cái|vị\s+trí|điểm|vật|lần|"
                r"tỉnh|thành|tỉnh\s*[,/-]?\s*thành|màu|câu|nhóm"
                r")|"
                r"(?:có|gồm)\s+mấy\s+(?:"
                r"con|người|chiếc|cái|vị\s+trí|điểm|vật|lần|"
                r"tỉnh|thành|màu|câu|nhóm"
                r")|"
                r"mấy\s+màu|"
                r"how\s+many|"
                r"đếm\s+(?:bao\s+nhiêu|số)|"
                r"count\s+the"
                r")",
                q,
            )
        )
        identify = bool(
            re.search(
                r"(?:tên\s+(?:của\s+)?[^?.!,]{0,60}\s+là\s+gì|(?:đó|này)\s+là\s+[^?.!,]{0,30}\s+nào|"
                r"what\s+is\s+the\s+name|which\s+.+\s+is\s+this|name\s+of\s+the)",
                q,
            )
        )
        read_text = bool(
            re.search(
                r"(?:ghi\s+gì|viết\s+gì|dòng\s+chữ|nội\s+dung\s+trên|what\s+does\s+.+\s+say|what\s+is\s+written|read\s+the\s+text)",
                q,
            )
        )
        attribute = bool(re.search(r"(?:màu\s+gì|what\s+colou?r|loại\s+gì|what\s+type)", q))

        if read_number:
            return QAPlan(
                answer_type=self.READ_NUMBER,
                answer_instruction=(
                    "Read the exact number requested by the question. Preserve a unit only when it is visibly attached "
                    "to the number or explicitly required. If the question asks for the final displayed value, use the "
                    "last stable value supported by the ordered frames."
                ),
                grid_profile="detail",
                max_new_tokens=32,
                max_frames=6,
                context_margin_s=16.0,
            )
        if count:
            return QAPlan(
                answer_type=self.COUNT,
                answer_instruction=(
                    "Count only the requested targets. Obey exclusions in the question exactly (for example, do not count "
                    "legend symbols when the question excludes the legend). Return the integer count only in the answer field."
                ),
                grid_profile="detail",
                max_new_tokens=32,
                max_frames=4,
                context_margin_s=8.0,
            )
        if identify:
            return QAPlan(
                answer_type=self.IDENTIFY,
                answer_instruction=(
                    "Identify the exact requested entity/name. Use visible text, nearby OCR and ASR as evidence when helpful. "
                    "Return only the short proper name or entity in the answer field."
                ),
                grid_profile="balanced",
                max_new_tokens=40,
                max_frames=6,
                context_margin_s=20.0,
            )
        if read_text:
            return QAPlan(
                answer_type=self.READ_TEXT,
                answer_instruction="Read the requested visible text exactly enough to answer the question. Keep the answer short.",
                grid_profile="detail",
                max_new_tokens=40,
                max_frames=4,
                context_margin_s=8.0,
            )
        if attribute:
            return QAPlan(
                answer_type=self.ATTRIBUTE,
                answer_instruction="Return only the requested visual attribute (for example the color or type).",
                grid_profile="fast",
                max_new_tokens=32,
                max_frames=4,
                context_margin_s=8.0,
            )
        return QAPlan(
            answer_type=self.FREE_SHORT,
            answer_instruction="Answer the question with the shortest evidence-supported answer, no longer than 100 characters.",
            grid_profile="balanced",
            max_new_tokens=48,
            max_frames=6,
            context_margin_s=14.0,
        )


def _profile_cell_size(profile: str) -> Tuple[int, int]:
    profile = str(profile or "balanced").lower()
    if profile == "fast":
        return (320, 224)
    if profile == "detail":
        # Number/text QA often depends on a small sign, display or analogue dial.
        # Preserve substantially more pixels than the generic QA grid.
        return (640, 448)
    return (384, 270)


def make_image_grid(
    image_paths: List[Path],
    output_path: Path,
    cols: int = 3,
    cell_size: tuple[int, int] = (384, 270),
    labels: Optional[Sequence[str]] = None,
) -> Path:
    images = [Image.open(p).convert("RGB") for p in image_paths]
    if not images:
        raise ValueError("Không có frame để tạo QA grid")
    cols = max(1, min(int(cols), len(images)))
    rows = (len(images) + cols - 1) // cols
    grid = Image.new("RGB", (cols * cell_size[0], rows * cell_size[1]), "white")
    draw = ImageDraw.Draw(grid)
    for i, img in enumerate(images):
        fitted = ImageOps.contain(img, cell_size)
        x0 = (i % cols) * cell_size[0]
        y0 = (i // cols) * cell_size[1]
        x = x0 + (cell_size[0] - fitted.width) // 2
        y = y0 + (cell_size[1] - fitted.height) // 2
        grid.paste(fitted, (x, y))
        draw.rectangle(
            [(x0, y0), (x0 + cell_size[0] - 1, y0 + cell_size[1] - 1)],
            outline="black",
            width=1,
        )
        label = f"F{i+1}"
        if labels and i < len(labels) and labels[i]:
            label = f"F{i+1} {labels[i]}"
        # Draw a small black label background for readability.
        bbox = draw.textbbox((x0 + 7, y0 + 6), label)
        draw.rectangle((bbox[0] - 3, bbox[1] - 2, bbox[2] + 3, bbox[3] + 2), fill="black")
        draw.text((x0 + 7, y0 + 6), label, fill="white")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(output_path, quality=90, optimize=True)
    return output_path
