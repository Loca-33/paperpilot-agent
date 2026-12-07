"""Bundled, API-free data used by PaperPilot's public demonstration mode."""

from dataclasses import dataclass
from typing import Any

from .chunking import build_paper_chunks, build_qa_chunks
from .models import Evidence, PaperAnalysis, PaperChunk, ReproductionStep
from .report import analysis_to_markdown


DEMO_FILE_NAME = "paperpilot_sample_paper.pdf"
DEMO_PAGE_COUNT = 4
DEMO_PAPER_TEXT = """[PAGE 1]
Evidence-Grounded Reading for Scientific Papers
PaperPilot Demonstration Team

Abstract
We introduce a compact evidence-grounded reading workflow for scientific papers.
The workflow connects each generated conclusion to a page-labelled source passage.

Introduction
Readers need to inspect the original paper when a generated summary makes a factual claim.

[PAGE 2]
Methods
The system performs section-aware hybrid retrieval before generating an answer.
It verifies source match and claim support as two separate stages.

[PAGE 3]
Experimental Setup
The demonstration uses 24 synthetic paper excerpts. We compare keyword-only retrieval with the hybrid retrieval workflow.
Evidence coverage is measured as supported claims divided by total claims.

Results
The hybrid workflow retrieved source passages for 20 of 24 evaluation questions, while keyword-only retrieval retrieved source passages for 14 questions.

[PAGE 4]
Conclusion
Evidence-grounded reading makes generated paper reports easier to inspect and review.
The demonstration does not execute paper code or download external datasets.
"""


@dataclass(frozen=True)
class DemoPaper:
    """Pre-generated paper analysis and local text indexes for Demo Mode."""

    analysis: PaperAnalysis
    paper_text: str
    analysis_chunks: tuple[PaperChunk, ...]
    qa_chunks: tuple[PaperChunk, ...]
    file_name: str = DEMO_FILE_NAME


def _chunk_id(chunks: tuple[PaperChunk, ...], section: str) -> str:
    return next(
        (chunk.chunk_id for chunk in chunks if chunk.section == section),
        "",
    )


def _demo_analysis(chunks: tuple[PaperChunk, ...]) -> PaperAnalysis:
    abstract_chunk = _chunk_id(chunks, "abstract")
    method_chunk = _chunk_id(chunks, "method")
    setup_chunk = _chunk_id(chunks, "experimental_setup")
    results_chunk = _chunk_id(chunks, "results")
    conclusion_chunk = _chunk_id(chunks, "conclusion")
    return PaperAnalysis(
        title="Evidence-Grounded Reading for Scientific Papers (Sample)",
        authors=["PaperPilot Demonstration Team"],
        one_sentence_summary=(
            "该内置演示论文展示了如何把论文结论与可回溯的页码原文证据关联。"
        ),
        research_problem=(
            "生成式论文阅读结果中的事实主张难以快速回到原文核查。"
        ),
        core_contributions=[
            "提供页面级证据关联的论文阅读工作流。",
            "将来源匹配与结论语义支持拆分为两个核验阶段。",
            "使用支持 Claim 数量占总 Claim 数量的比例衡量证据覆盖度。",
        ],
        method_summary=(
            "系统先进行章节感知的混合检索，再生成回答，并分别核验引用原文是否存在及其是否支持结论。"
        ),
        datasets=["24 段合成论文摘录（内置演示数据）"],
        baselines=["仅关键词检索"],
        metrics=["检索到来源原文的问题数", "Evidence Coverage"],
        experiment_setup=[
            "对比仅关键词检索与混合检索工作流。",
            "共评估 24 个问题。",
        ],
        missing_information=[
            "这是内置产品演示数据，未提供真实训练日志、开源代码或可下载数据集。"
        ],
        reproduction_goal=(
            "用小型本地文本集合复现“检索—引用—证据核验”的最小流程。"
        ),
        reproduction_steps=[
            ReproductionStep(
                order=1,
                task="准备带页码标记的少量论文文本样例",
                estimated_time="20 分钟",
                difficulty="低",
                tools=["Python", "文本编辑器"],
                command="",
                expected_output="page_labelled_papers.txt",
                verification="每段文本均包含可追溯的页码标记。",
            ),
            ReproductionStep(
                order=2,
                task="建立章节分块和混合检索索引",
                estimated_time="40 分钟",
                difficulty="中",
                tools=["Python", "BM25"],
                command="",
                expected_output="可返回页码与分块编号的检索结果",
                verification="针对方法和结果问题能定位到对应段落。",
            ),
            ReproductionStep(
                order=3,
                task="为回答添加来源匹配与 Claim 支持核验",
                estimated_time="1 小时",
                difficulty="中",
                tools=["Python", "结构化输出模型"],
                command="",
                expected_output="带两阶段核验状态的回答 JSON",
                verification="每条 Claim 都能显示关联证据及核验结论。",
            ),
        ],
        risks=[
            "演示中的合成文本不能代表真实论文的排版和术语复杂度。",
            "语义支持核验仍需要人工抽查关键结论。",
        ],
        estimated_difficulty="中",
        estimated_duration="半天",
        hardware_requirements="普通 CPU 电脑；语义检索首次加载时需要下载本地模型。",
        minimum_deliverables=[
            "带页码的样例文本",
            "可解释的 Top-K 检索结果",
            "包含来源匹配和 Claim 支持状态的回答 JSON",
        ],
        evidence=[
            Evidence(
                id="EV-001",
                page=1,
                claim="该工作将生成结论关联到带页码的原文段落。",
                chunk_id=abstract_chunk,
                quote=(
                    "The workflow connects each generated conclusion to a "
                    "page-labelled source passage."
                ),
                source_match_status="exact",
                claim_support_status="supported",
                claim_support_reason="原文直接描述了页面级来源关联。",
            ),
            Evidence(
                id="EV-002",
                page=2,
                claim="系统把来源匹配和结论支持作为两个独立核验阶段。",
                chunk_id=method_chunk,
                quote=(
                    "It verifies source match and claim support as two separate stages."
                ),
                source_match_status="exact",
                claim_support_status="supported",
                claim_support_reason="原文明确说明了两阶段核验设计。",
            ),
            Evidence(
                id="EV-003",
                page=3,
                claim="演示使用 24 段合成论文摘录，并比较仅关键词检索与混合检索。",
                chunk_id=setup_chunk,
                quote=(
                    "The demonstration uses 24 synthetic paper excerpts. "
                    "We compare keyword-only retrieval with the hybrid retrieval workflow."
                ),
                source_match_status="exact",
                claim_support_status="supported",
                claim_support_reason="原文直接给出演示数据规模和对比对象。",
            ),
            Evidence(
                id="EV-004",
                page=3,
                claim="混合检索在 24 个评估问题中为 20 个找到来源段落，关键词检索为 14 个。",
                chunk_id=results_chunk,
                quote=(
                    "The hybrid workflow retrieved source passages for 20 of 24 "
                    "evaluation questions, while keyword-only retrieval retrieved "
                    "source passages for 14 questions."
                ),
                source_match_status="exact",
                claim_support_status="supported",
                claim_support_reason="原文直接报告了两种检索方式的演示结果。",
            ),
            Evidence(
                id="EV-005",
                page=4,
                claim="演示不会执行论文代码或下载外部数据集。",
                chunk_id=conclusion_chunk,
                quote=(
                    "The demonstration does not execute paper code or download external datasets."
                ),
                source_match_status="exact",
                claim_support_status="supported",
                claim_support_reason="原文直接陈述了演示的安全边界。",
            ),
        ],
    )


def get_demo_paper() -> DemoPaper:
    """Build the bundled sample entirely locally, without an API request."""

    analysis_chunks = tuple(build_paper_chunks(DEMO_PAPER_TEXT))
    return DemoPaper(
        analysis=_demo_analysis(analysis_chunks),
        paper_text=DEMO_PAPER_TEXT,
        analysis_chunks=analysis_chunks,
        qa_chunks=tuple(build_qa_chunks(DEMO_PAPER_TEXT)),
    )


def build_demo_session_payload() -> dict[str, Any]:
    """Return only non-secret state consumed by the existing results UI."""

    paper = get_demo_paper()
    return {
        "analysis": paper.analysis.model_dump(),
        "was_trimmed": False,
        "report": analysis_to_markdown(paper.analysis),
        "paper_text": paper.paper_text,
        "paper_chunks": [chunk.model_dump() for chunk in paper.analysis_chunks],
        "paper_qa_chunks": [chunk.model_dump() for chunk in paper.qa_chunks],
        "paper_qa_history": [],
        "extraction_summary": {
            "analyzed_pages": DEMO_PAGE_COUNT,
            "total_pages": DEMO_PAGE_COUNT,
            "character_count": len(paper.paper_text),
            "chunk_count": len(paper.analysis_chunks),
            "file_name": paper.file_name,
        },
        "analysis_mode": "demo",
    }
