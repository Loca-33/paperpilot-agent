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

    claim: str
    page: int
    chunk_id: str
    quote: str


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


class ReproductionStep(BaseModel):
    order: int = Field(description="Step number, starting from 1")
    task: str = Field(description="What the user needs to do")
    estimated_time: str = Field(
        default="未提供", description="Estimated time, for example 30 分钟 or 1 天"
    )
    difficulty: Literal["低", "中", "高"] = Field(
        default="中", description="Difficulty of this individual step"
    )
    tools: list[str] = Field(
        default_factory=list, description="Software, libraries, or resources needed"
    )
    command: str = Field(
        default="", description="A safe command the user can copy; empty when unnecessary"
    )
    expected_output: str = Field(description="The file or result produced")
    verification: str = Field(description="How to confirm completion")


class PaperFactExtraction(BaseModel):
    """Stage A output: paper facts only, without reproduction advice."""

    title: str = "未找到"
    authors: list[str] = Field(default_factory=list)
    one_sentence_summary: str = ""
    research_problem: str = ""
    core_contributions: list[str] = Field(default_factory=list)
    method_summary: str = ""
    datasets: list[str] = Field(default_factory=list)
    baselines: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    experiment_setup: list[str] = Field(default_factory=list)
    code_url: str | None = None
    dataset_url: str | None = None
    explicit_missing_information: list[str] = Field(default_factory=list)
    evidence: list[EvidenceDraft] = Field(default_factory=list)


class ReproductionPlan(BaseModel):
    """Stage C output: advice based on extracted and verified facts."""

    reproduction_goal: str
    reproduction_steps: list[ReproductionStep]
    risks: list[str]
    estimated_difficulty: Literal["低", "中", "高"]
    estimated_duration: str
    hardware_requirements: str
    minimum_deliverables: list[str]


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

