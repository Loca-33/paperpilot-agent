import json

from paperpilot.demo import (
    DEMO_FILE_NAME,
    DEMO_PAGE_COUNT,
    build_demo_session_payload,
    get_demo_paper,
)
from paperpilot.models import PaperAnalysis, PaperChunk


def test_demo_payload_is_complete_and_contains_no_api_key() -> None:
    payload = build_demo_session_payload()

    assert set(payload) == {
        "analysis",
        "was_trimmed",
        "report",
        "paper_text",
        "paper_chunks",
        "paper_qa_chunks",
        "paper_qa_history",
        "extraction_summary",
        "analysis_mode",
    }
    analysis = PaperAnalysis.model_validate(payload["analysis"])
    assert analysis.title.endswith("(Sample)")
    assert all(
        item.source_match_status == "exact"
        and item.claim_support_status == "supported"
        for item in analysis.evidence
    )
    assert payload["analysis_mode"] == "demo"
    assert payload["extraction_summary"]["file_name"] == DEMO_FILE_NAME
    assert payload["extraction_summary"]["analyzed_pages"] == DEMO_PAGE_COUNT
    assert payload["paper_qa_history"] == []
    assert "api_key" not in json.dumps(payload, ensure_ascii=False).casefold()


def test_demo_paper_builds_local_indexes_without_an_api_client() -> None:
    paper = get_demo_paper()
    chunks_by_id = {
        chunk.chunk_id: chunk.text for chunk in paper.analysis_chunks
    }

    assert paper.analysis_chunks
    assert paper.qa_chunks
    assert all(isinstance(chunk, PaperChunk) for chunk in paper.analysis_chunks)
    assert all(chunk.chunk_id.startswith("qa-chunk-") for chunk in paper.qa_chunks)
    assert "[PAGE 1]" in paper.paper_text
    assert all(item.quote in paper.paper_text for item in paper.analysis.evidence)
    assert all(
        item.quote in chunks_by_id[item.chunk_id]
        for item in paper.analysis.evidence
    )
