"""Pydantic models shared by extraction, verification, planning, and UI."""

from typing import Literal

from pydantic import BaseModel, Field


class PaperChunk(BaseModel):
    chunk_id: str
    page_start: int
    page_end: int
    section: str | None = None
    text: str


class EvidenceDraft(BaseModel):
    """Evidence proposed by the fact extractor before program verification."""

    claim: str = Field(max_length=1000)
    page: int = Field(ge=1)
    chunk_id: str
    quote: str = Field(max_length=600)


class Evidence(BaseModel):
    id: str = ""
    page: int = Field(description="PDF page number, starting from 1")
    claim: str = Field(description="The conclusion supported by this evidence")
    chunk_id: str = ""
    quote: str = Field(description="A short, faithful excerpt from the paper")
    verification_status: Literal[
        "verified_exact", "verified_fuzzy", "unverified"
    ] = "unverified"
    evidence_type: Literal[
        "paper_fact", "agent_inference", "external_source"
    ] = "paper_fact"


class RetrievedChunkReference(BaseModel):
    """Metadata for one chunk selected by the question retriever."""

    chunk_id: str
    page_start: int
    page_end: int
    section: str | None = None
    score: float
    matched_terms: list[str] = Field(default_factory=list)
    lexical_score: float = 0.0
    semantic_score: float | None = None
    retrieval_reasons: list[str] = Field(default_factory=list)
    low_confidence: bool = False


class PaperQuestionAnswerDraft(BaseModel):
    """Model-generated answer before evidence verification."""

    answer: str
    evidence: list[EvidenceDraft] = Field(default_factory=list, max_length=12)
    insufficient_information: bool = False


class PaperQuestionAnswer(BaseModel):
    """Evidence-aware answer returned by the paper Q&A pipeline."""

    answer: str
    evidence: list[Evidence] = Field(default_factory=list)
    support_status: Literal["supported", "needs_review", "insufficient"]
    insufficient_information: bool = False
    retrieved_chunks: list[RetrievedChunkReference] = Field(default_factory=list)
    question_intents: list[str] = Field(default_factory=list)
    retrieval_notice: str = ""


class ReproductionStep(BaseModel):
    order: int = Field(ge=1, description="Step number, starting from 1")
    task: str = Field(description="What the user needs to do")
    estimated_time: str = Field(
        default="未提供", description="Estimated time, for example 30 分钟 or 1 天"
    )
    difficulty: Literal["低", "中", "高"] = Field(
        default="中", description="Difficulty of this individual step"
    )
    tools: list[str] = Field(
        default_factory=list,
        max_length=12,
        description="Software, libraries, or resources needed",
    )
    command: str = Field(
        default="", description="A safe command the user can copy; empty when unnecessary"
    )
    expected_output: str = Field(description="The file or result produced")
    verification: str = Field(description="How to confirm completion")


class PaperFactExtraction(BaseModel):
    """Stage A output: paper facts only, without reproduction advice."""

    title: str = "未找到"
    authors: list[str] = Field(default_factory=list, max_length=30)
    one_sentence_summary: str = ""
    research_problem: str = ""
    core_contributions: list[str] = Field(default_factory=list, max_length=16)
    method_summary: str = ""
    datasets: list[str] = Field(default_factory=list, max_length=30)
    baselines: list[str] = Field(default_factory=list, max_length=30)
    metrics: list[str] = Field(default_factory=list, max_length=30)
    experiment_setup: list[str] = Field(default_factory=list, max_length=30)
    code_url: str | None = None
    dataset_url: str | None = None
    explicit_missing_information: list[str] = Field(default_factory=list, max_length=20)
    evidence: list[EvidenceDraft] = Field(default_factory=list, max_length=48)


class EvidenceRepairResult(BaseModel):
    """Corrected source quotations returned after evidence verification fails."""

    evidence: list[EvidenceDraft] = Field(default_factory=list, max_length=48)


class ReproductionPlan(BaseModel):
    """Stage C output: advice based on extracted and verified facts."""

    reproduction_goal: str
    reproduction_steps: list[ReproductionStep] = Field(min_length=1, max_length=8)
    risks: list[str] = Field(max_length=8)
    estimated_difficulty: Literal["低", "中", "高"]
    estimated_duration: str
    hardware_requirements: str
    minimum_deliverables: list[str] = Field(min_length=1, max_length=8)


class PaperAnalysis(BaseModel):
    title: str = Field(description="Paper title; use 未找到 when unavailable")
    authors: list[str]
    one_sentence_summary: str = Field(
        default="", description="One concise Chinese sentence explaining the paper"
    )
    research_problem: str
    core_contributions: list[str]
    method_summary: str
    datasets: list[str]
    baselines: list[str]
    metrics: list[str]
    experiment_setup: list[str]
    code_url: str | None = None
    dataset_url: str | None = None
    missing_information: list[str]
    reproduction_goal: str = ""
    reproduction_steps: list[ReproductionStep]
    risks: list[str]
    estimated_difficulty: Literal["低", "中", "高"]
    estimated_duration: str = Field(
        default="未提供", description="Estimated duration for the minimum reproduction"
    )
    hardware_requirements: str = Field(
        default="未提供", description="Minimum practical hardware requirement"
    )
    minimum_deliverables: list[str]
    evidence: list[Evidence]

