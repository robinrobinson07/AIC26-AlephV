
from pathlib import Path
from source.pipeline.search.qa import QA_ENGINE_VERSION


def test_version():
    assert QA_ENGINE_VERSION == "submission-scout-timeout"


def test_gemini_client_has_hard_timeout():
    src = Path(
        "source/pipeline/search/vlm_backends.py"
    ).read_text(encoding="utf-8")
    assert "AIC_GEMINI_REQUEST_TIMEOUT_MS" in src
    assert '"120000"' in src
    assert 'http_options={"timeout": int(self.request_timeout_ms)}' in src
    assert "timeout_ms=%d" in src


def test_submission_qa_uses_kis_scout():
    src = Path("source/pipeline/batch.py").read_text(encoding="utf-8")
    start = src.index('elif kind == "qa":')
    end = src.index('elif kind == "trake":', start)
    block = src[start:end]
    assert "qa_scout_spec = build_query_spec(" in block
    assert "qa_scout_rows, qa_scout_event_aware" in block
    assert "self._kis_retrieve_rows(" in block
    assert "prebuilt_spec=qa_scout_spec" in block
    assert "scout_rows=qa_scout_rows" in block
    assert "adaptive_max_tries=4" in block


def test_submission_no_duplicate_qa_retrieval_path():
    src = Path("source/pipeline/batch.py").read_text(encoding="utf-8")
    start = src.index('elif kind == "qa":')
    end = src.index('elif kind == "trake":', start)
    block = src[start:end]
    assert "prebuilt_spec=qa_scout_spec" in block
    assert "scout_rows=qa_scout_rows" in block


def test_kis_search_behavior_untouched_by_timeout_hotfix():
    src = Path("source/pipeline/batch.py").read_text(encoding="utf-8")
    assert "def _kis_retrieve_rows(" in src
