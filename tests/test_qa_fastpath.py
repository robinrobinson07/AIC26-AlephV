
from pathlib import Path

from source.pipeline.search.qa import (
    QA_ENGINE_VERSION,
    _normalize_answer_format,
)


def test_version():
    assert QA_ENGINE_VERSION == "submission-scout-timeout"


def test_removed_undefined_normalizer():
    src = Path("source/pipeline/search/qa.py").read_text(encoding="utf-8")
    assert "_normalize_answer_for_plan" not in src
    assert "_normalize_answer_format(" in src


def test_single_digit_fastpath_normalization():
    assert _normalize_answer_format("Lớp 4", "single_digit") == "4"


def test_number_format_keeps_plain_number():
    assert _normalize_answer_format("6", "number") == "6"


def test_fastpath_uses_evidence_plan_answer_format():
    src = Path("source/pipeline/search/qa.py").read_text(encoding="utf-8")
    snippet = src[
        src.index("normalized_fast = _normalize_answer_format"):
        src.index("fast_row = {", src.index("normalized_fast = _normalize_answer_format"))
    ]
    assert "evidence_plan.answer_format" in snippet
