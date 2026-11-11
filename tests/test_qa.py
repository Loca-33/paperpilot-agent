from types import SimpleNamespace

import pytest

from paperpilot import qa
from paperpilot.chunking import build_paper_chunks
from paperpilot.models import (
    AnswerClaimDraft,
    EvidenceDraft,
    PaperQuestionAnswerDraft,
)
from paperpilot.semantic import SemanticScoreResult


PAPER_TEXT = """[PAGE 1]
Methods
The model uses two layers.

[PAGE 2]
Experimental Setup
The learning rate is 0.001 and the batch size is 32.
"""


@pytest.fixture(autouse=True)
def disable_real_semantic_model(monkeypatch) -> None:
    monkeypatch.setattr(
        qa,
        "build_semantic_scores",
        lambda chunks, query: SemanticScoreResult(
            scores={},
            available=False,
            message="测试中使用关键词与意图检索。",
        ),
    )
    monkeypatch.setattr(
        qa,
        "verify_claim_support",
        lambda evidence, **kwargs: [
            item.model_copy(
                update={
                    "claim_support_status": (
                        "supported"
                        if item.source_match_status in {"exact", "fuzzy"}
                        else "unsupported"
                    ),
                    "claim_support_reason": "测试语义核验结果",
                }
            )
            for item in evidence
        ],
    )


def test_question_answer_repairs_page_and_marks_verified_support(monkeypatch) -> None:
    captured = {}
    progress = []

    def fake_call_json_model(**kwargs):
        captured.update(kwargs)
        return PaperQuestionAnswerDraft(
            answer="论文使用的学习率是 0.001。",
            evidence=[
                EvidenceDraft(
                    claim="学习率为 0.001",
                    page=1,
                    chunk_id="chunk-001",
                    quote="The learning rate is 0.001",
                )
            ],
            insufficient_information=True,
        )

    monkeypatch.setattr(qa, "_call_json_model", fake_call_json_model)
    result = qa.answer_paper_question(
        question="学习率是多少？",
        paper_text=PAPER_TEXT,
        chunks=build_paper_chunks(PAPER_TEXT),
        model="test-model",
        client=SimpleNamespace(),
        progress_callback=progress.append,
    )

    assert result.support_status == "supported"
    assert result.insufficient_information is False
    assert result.evidence[0].page == 2
    assert result.evidence[0].verification_status == "verified_exact"
    assert result.retrieved_chunks[0].chunk_id == "chunk-002"
    assert captured["max_output_tokens"] == qa.QA_MAX_OUTPUT_TOKENS
    assert progress[-1] == "论文问答完成。"


def test_public_byok_qa_never_falls_back_to_environment_key(monkeypatch) -> None:
    captured = {}

    class FakeOpenAI:
        def __init__(self, **options):
            captured.update(options)

    monkeypatch.setattr(qa, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(
        qa,
        "load_dotenv",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Public BYOK must not read .env")
        ),
    )
    monkeypatch.setenv("OPENAI_API_KEY", "deployment-owner-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unexpected.example")
    monkeypatch.setattr(
        qa,
        "_call_json_model",
        lambda **kwargs: PaperQuestionAnswerDraft(
            answer="学习率为 0.001。",
            evidence=[
                EvidenceDraft(
                    claim="学习率为 0.001",
                    page=2,
                    chunk_id="chunk-002",
                    quote="The learning rate is 0.001",
                )
            ],
        ),
    )

    result = qa.answer_paper_question(
        question="学习率是多少？",
        paper_text=PAPER_TEXT,
        chunks=build_paper_chunks(PAPER_TEXT),
        api_key="visitor-session-key",
        allow_environment_key=False,
    )

    assert captured["api_key"] == "visitor-session-key"
    assert captured["base_url"] == qa.DEFAULT_API_BASE_URL
    assert "visitor-session-key" not in str(result.model_dump())


def test_production_qa_uses_environment_secret_without_loading_dotenv(monkeypatch) -> None:
    captured = {}

    class StopAfterClient(Exception):
        pass

    def fake_load_dotenv(*args, **kwargs):
        raise AssertionError("Production must not read .env")

    def fake_openai(**options):
        captured.update(options)
        raise StopAfterClient

    monkeypatch.setattr(qa, "load_dotenv", fake_load_dotenv)
    monkeypatch.setattr(qa, "OpenAI", fake_openai)
    monkeypatch.setenv("PAPERPILOT_ENV", "production")
    monkeypatch.setenv("OPENAI_API_KEY", "environment-secret")

    with pytest.raises(StopAfterClient):
        qa.answer_paper_question(
            question="学习率是多少？",
            paper_text=PAPER_TEXT,
            chunks=build_paper_chunks(PAPER_TEXT),
        )

    assert captured["api_key"] == "environment-secret"


def test_public_byok_qa_requires_an_explicit_key(monkeypatch) -> None:
    monkeypatch.setattr(
        qa,
        "load_dotenv",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Public BYOK must not read .env")
        ),
    )
    monkeypatch.setenv("OPENAI_API_KEY", "deployment-owner-key")

    with pytest.raises(ValueError, match="Live 模式需要提供自己的 API Key"):
        qa.answer_paper_question(
            question="学习率是多少？",
            paper_text=PAPER_TEXT,
            chunks=build_paper_chunks(PAPER_TEXT),
            allow_environment_key=False,
        )


def test_unverified_quote_is_needs_review_not_insufficient(monkeypatch) -> None:
    monkeypatch.setattr(
        qa,
        "_call_json_model",
        lambda **kwargs: PaperQuestionAnswerDraft(
            answer="论文给出了训练设置。",
            evidence=[
                EvidenceDraft(
                    claim="存在训练设置",
                    page=2,
                    chunk_id="chunk-002",
                    quote="A paraphrased quote that is not in the paper.",
                )
            ],
            insufficient_information=True,
        ),
    )

    result = qa.answer_paper_question(
        question="训练设置是什么？",
        paper_text=PAPER_TEXT,
        chunks=build_paper_chunks(PAPER_TEXT),
        client=SimpleNamespace(),
    )

    assert result.evidence
    assert result.evidence[0].verification_status == "unverified"
    assert result.support_status == "needs_review"
    assert result.insufficient_information is False


def test_no_retrieval_result_is_insufficient_without_model_call(monkeypatch) -> None:
    monkeypatch.setattr(
        qa,
        "_call_json_model",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("Model must not run when retrieval is empty")
        ),
    )

    result = qa.answer_paper_question(
        question="量子纠缠证明",
        paper_text=PAPER_TEXT,
        chunks=build_paper_chunks(PAPER_TEXT),
        client=SimpleNamespace(),
    )

    assert result.support_status == "insufficient"
    assert result.insufficient_information is True
    assert result.evidence == []


def test_low_confidence_candidates_abstain_before_model_call(monkeypatch) -> None:
    monkeypatch.setattr(
        qa,
        "build_semantic_scores",
        lambda chunks, query: SemanticScoreResult(
            scores={
                chunk.chunk_id: 0.18 + index * 0.02
                for index, chunk in enumerate(chunks)
            },
            available=True,
            message="测试中的弱语义候选。",
        ),
    )
    monkeypatch.setattr(
        qa,
        "_call_json_model",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("Model must not run when confidence is low")
        ),
    )

    result = qa.answer_paper_question(
        question="量子纠缠严格证明",
        paper_text=PAPER_TEXT,
        chunks=build_paper_chunks(PAPER_TEXT),
        client=SimpleNamespace(),
    )

    assert result.retrieval_confidence == "low"
    assert result.support_status == "insufficient"
    assert result.insufficient_information is True
    assert result.retrieved_chunks
    assert result.answer.startswith("当前论文中没有找到足够可靠的内容")


def test_general_overview_question_reaches_model_without_chinese_word_overlap(
    monkeypatch,
) -> None:
    paper_text = """[PAGE 1]
Abstract
We introduce a multilingual system for retrieving reliable evidence from papers.

[PAGE 2]
Introduction
Lexical search fails when readers paraphrase scientific questions.
"""
    captured = {}

    def fake_call_json_model(**kwargs):
        captured.update(kwargs)
        return PaperQuestionAnswerDraft(
            answer="论文研究面向科学论文的多语言证据检索。",
            evidence=[
                EvidenceDraft(
                    claim="论文提出多语言证据检索系统",
                    page=1,
                    chunk_id="chunk-001",
                    quote=(
                        "We introduce a multilingual system for retrieving "
                        "reliable evidence from papers."
                    ),
                )
            ],
        )

    monkeypatch.setattr(qa, "_call_json_model", fake_call_json_model)
    result = qa.answer_paper_question(
        question="请概括这项工作的主题和核心内容。",
        paper_text=paper_text,
        chunks=build_paper_chunks(paper_text),
        analysis_context={
            "one_sentence_summary": "多语言论文证据检索系统",
            "research_problem": "改写问题难以被纯关键词搜索命中",
        },
        client=SimpleNamespace(),
    )

    assert result.support_status == "supported"
    assert "overview" in result.question_intents
    assert result.retrieved_chunks
    assert "初次分析摘要" in captured["user_prompt"]


def test_paraphrased_quote_is_repaired_to_exact_source_sentence(monkeypatch) -> None:
    monkeypatch.setattr(
        qa,
        "_call_json_model",
        lambda **kwargs: PaperQuestionAnswerDraft(
            answer="学习率为 0.001。",
            evidence=[
                EvidenceDraft(
                    claim="学习率设置为 0.001",
                    page=1,
                    chunk_id="chunk-001",
                    quote="The learning rate was set at 0.001.",
                )
            ],
        ),
    )

    result = qa.answer_paper_question(
        question="训练采用了多大的学习率？",
        paper_text=PAPER_TEXT,
        chunks=build_paper_chunks(PAPER_TEXT),
        client=SimpleNamespace(),
    )

    assert result.support_status == "supported"
    assert result.evidence[0].page == 2
    assert result.evidence[0].verification_status == "verified_exact"
    assert result.evidence[0].quote.startswith("The learning rate is 0.001")


def test_qa_uses_claim_level_coverage_instead_of_any_single_evidence(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        qa,
        "_call_json_model",
        lambda **kwargs: PaperQuestionAnswerDraft(
            answer="论文报告了两个实验结论，并提出一个没有证据的延伸结论。",
            evidence=[
                EvidenceDraft(
                    claim="第一项结论",
                    page=1,
                    chunk_id="chunk-001",
                    quote="The model uses two layers.",
                ),
                EvidenceDraft(
                    claim="第二项结论",
                    page=2,
                    chunk_id="chunk-002",
                    quote="The learning rate is 0.001",
                ),
            ],
            claims=[
                AnswerClaimDraft(
                    claim_id="C-001",
                    text="第一项结论",
                    evidence_indices=[1],
                ),
                AnswerClaimDraft(
                    claim_id="C-002",
                    text="第二项结论",
                    evidence_indices=[2],
                ),
                AnswerClaimDraft(
                    claim_id="C-003",
                    text="没有证据的延伸结论",
                    evidence_indices=[],
                ),
            ],
        ),
    )

    result = qa.answer_paper_question(
        question="论文的实验结论是什么？",
        paper_text=PAPER_TEXT,
        chunks=build_paper_chunks(PAPER_TEXT),
        client=SimpleNamespace(),
    )

    assert result.support_status == "partially_supported"
    assert result.supported_claims == 2
    assert result.total_claims == 3
    assert result.evidence_coverage == 2 / 3
    assert [claim.claim_support_status for claim in result.claims] == [
        "supported",
        "supported",
        "unsupported",
    ]
