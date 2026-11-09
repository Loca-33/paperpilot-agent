from paperpilot.models import PaperChunk
import pytest

from paperpilot.retrieval import (
    QueryRoute,
    RetrievedChunk,
    assess_retrieval_confidence,
    infer_sections,
    retrieve_chunks,
    route_query,
)


def sample_chunks() -> list[PaperChunk]:
    return [
        PaperChunk(
            chunk_id="chunk-001",
            page_start=1,
            page_end=1,
            section="method",
            text="[PAGE 1]\nThe model minimizes a cross-entropy loss.",
        ),
        PaperChunk(
            chunk_id="chunk-002",
            page_start=2,
            page_end=2,
            section="experimental_setup",
            text="[PAGE 2]\nThe learning rate is 0.001 and batch size is 32.",
        ),
        PaperChunk(
            chunk_id="chunk-003",
            page_start=3,
            page_end=3,
            section="results",
            text="[PAGE 3]\nTable 3 reports an accuracy of 91.5.",
        ),
        PaperChunk(
            chunk_id="chunk-004",
            page_start=4,
            page_end=4,
            section="ablation",
            text="[PAGE 4]\nThe ablation removes the attention module.",
        ),
    ]


def test_bilingual_expansion_finds_learning_rate() -> None:
    results = retrieve_chunks(sample_chunks(), "论文的学习率是多少？", top_k=3)

    assert results
    assert results[0].chunk.chunk_id == "chunk-002"
    assert {"learning", "rate"}.intersection(results[0].matched_terms)


def test_numbers_and_section_intent_find_table_result() -> None:
    results = retrieve_chunks(sample_chunks(), "Table 3 的结果是什么？", top_k=3)

    assert results
    assert results[0].chunk.chunk_id == "chunk-003"


def test_manual_section_filter_is_respected() -> None:
    results = retrieve_chunks(
        sample_chunks(),
        "做了什么实验？",
        top_k=5,
        section="ablation",
    )

    assert [item.chunk.chunk_id for item in results] == ["chunk-004"]


def test_section_intent_is_soft_not_a_hard_filter() -> None:
    assert "experimental_setup" in infer_sections("学习率和优化器是什么？")
    results = retrieve_chunks(sample_chunks(), "loss 为什么这样设计？", top_k=2)
    assert results[0].chunk.chunk_id == "chunk-001"


def overview_chunks() -> list[PaperChunk]:
    return [
        PaperChunk(
            chunk_id="front",
            page_start=1,
            page_end=1,
            section=None,
            text="Cross-lingual Evidence Retrieval for Scientific Papers",
        ),
        PaperChunk(
            chunk_id="abstract",
            page_start=1,
            page_end=1,
            section="abstract",
            text=(
                "Abstract\nWe introduce a multilingual retrieval system that helps "
                "readers find evidence in scientific papers."
            ),
        ),
        PaperChunk(
            chunk_id="introduction",
            page_start=2,
            page_end=2,
            section="introduction",
            text="Introduction\nPrior lexical systems fail on paraphrased questions.",
        ),
        PaperChunk(
            chunk_id="method",
            page_start=3,
            page_end=3,
            section="method",
            text="Methods\nA gated memory network captures long-range context.",
        ),
    ]


@pytest.mark.parametrize(
    ("question", "expected_intent"),
    [
        ("这篇论文的主题和大意是什么？", "overview"),
        ("作者试图解决的核心挑战是什么？", "research_problem"),
        ("文章最重要的创新点有哪些？", "contributions"),
        ("整体技术路线和模型结构是什么？", "method"),
        ("实验采用了哪些训练设置和超参数？", "training"),
        ("论文有哪些不足和未来改进方向？", "limitations"),
        ("作者最终得出了什么主要结论？", "conclusion"),
        ("代码或项目地址公开了吗？", "resources"),
    ],
)
def test_general_question_router_recognizes_related_phrasings(
    question: str,
    expected_intent: str,
) -> None:
    assert expected_intent in route_query(question).intents


def test_overview_question_falls_back_to_abstract_without_exact_chinese_words() -> None:
    results = retrieve_chunks(
        overview_chunks(),
        "请概括这项研究主要讲了什么？",
        top_k=3,
    )

    assert results
    assert results[0].chunk.section in {None, "abstract", "introduction"}
    assert any("问题意图章节" in result.retrieval_reasons for result in results)


def test_semantic_scores_retrieve_paraphrase_without_word_overlap() -> None:
    results = retrieve_chunks(
        overview_chunks(),
        "它怎样处理很远位置之间的信息关联？",
        top_k=2,
        semantic_scores={
            "front": 0.21,
            "abstract": 0.30,
            "introduction": 0.28,
            "method": 0.91,
        },
    )

    assert results[0].chunk.chunk_id == "method"
    assert "多语言语义匹配" in results[0].retrieval_reasons


def test_unknown_zero_overlap_question_does_not_return_random_chunks() -> None:
    assert retrieve_chunks(overview_chunks(), "量子纠缠严格证明", top_k=3) == []


def test_confidence_gate_rejects_weak_relative_semantic_candidates() -> None:
    question = "量子纠缠严格证明"
    results = retrieve_chunks(
        overview_chunks(),
        question,
        top_k=3,
        semantic_scores={
            "front": 0.14,
            "abstract": 0.19,
            "introduction": 0.16,
            "method": 0.21,
        },
    )

    assessment = assess_retrieval_confidence(results, route_query(question))

    assert results
    assert assessment.level == "low"
    assert "BM25" in assessment.reason


def test_confidence_gate_allows_strong_absolute_lexical_match() -> None:
    question = "论文的学习率是多少？"
    results = retrieve_chunks(sample_chunks(), question, top_k=3)

    assessment = assess_retrieval_confidence(results, route_query(question))

    assert assessment.level == "high"
    assert any(signal.startswith("BM25") for signal in assessment.signals)


def test_confidence_gate_keeps_broad_intent_section_fallback_as_medium() -> None:
    abstract_chunk = overview_chunks()[1]
    assessment = assess_retrieval_confidence(
        [
            RetrievedChunk(
                chunk=abstract_chunk,
                score=0.2,
                matched_terms=(),
                section_relevant=True,
            )
        ],
        QueryRoute(
            intents=("overview",),
            preferred_sections=("abstract",),
            broad_question=True,
        ),
    )

    assert assessment.level == "medium"
    assert "命中意图相关章节" in assessment.signals
