"""Pydantic models shared by extraction, verification, planning, and UI."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator


SourceMatchStatus = Literal["exact", "fuzzy", "not_found"]
ClaimSupportStatus = Literal["supported", "partial", "unsupported", "uncertain"]
RetrievalConfidenceLevel = Literal["high", "medium", "low"]
LegacyVerificationStatus = Literal[
    "verified_exact", "verified_fuzzy", "unverified"
]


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
    """Evidence with separate source-grounding and claim-support decisions."""

    id: str = ""
    page: int = Field(description="PDF page number, starting from 1")
    claim: str = Field(description="The conclusion supported by this evidence")
    chunk_id: str = ""
    quote: str = Field(description="A short, faithful excerpt from the paper")
    source_match_status: SourceMatchStatus = "not_found"
    claim_support_status: ClaimSupportStatus = "uncertain"
    claim_support_reason: str = Field(default="", max_length=600)
    # Kept for compatibility with previously exported JSON. New code should use
    # source_match_status and claim_support_status instead.
    verification_status: LegacyVerificationStatus = "unverified"
    evidence_type: Literal[
        "paper_fact", "agent_inference", "external_source"
    ] = "paper_fact"

    @model_validator(mode="after")
    def synchronize_legacy_status(self) -> "Evidence":
        legacy_to_source = {
            "verified_exact": "exact",
            "verified_fuzzy": "fuzzy",
            "unverified": "not_found",
        }
        # Permit older payloads to populate the new source status.
        if (
            self.source_match_status == "not_found"
            and self.verification_status != "unverified"
        ):
            self.source_match_status = legacy_to_source[self.verification_status]
        source_to_legacy = {
            "exact": "verified_exact",
            "fuzzy": "verified_fuzzy",
            "not_found": "unverified",
        }
        self.verification_status = source_to_legacy[self.source_match_status]
        return self


class ClaimSupportDecision(BaseModel):
    """One semantic claim-versus-quote decision from the verifier model."""

    evidence_id: str
    claim_support_status: ClaimSupportStatus
    rationale: str = Field(default="", max_length=600)


class ClaimSupportVerification(BaseModel):
    """Batch semantic verification output for source-grounded evidence."""

    decisions: list[ClaimSupportDecision] = Field(default_factory=list, max_length=48)


class AnswerClaimDraft(BaseModel):
    """One atomic claim from a model-generated paper answer."""

    claim_id: str = Field(default="", max_length=40)
    text: str = Field(max_length=1000)
    # One-based positions in PaperQuestionAnswerDraft.evidence.
    evidence_indices: list[int] = Field(default_factory=list, max_length=12)


class AnswerClaim(BaseModel):
    """Claim-level evidence coverage after both verification stages."""

    claim_id: str
    text: str
    evidence_ids: list[str] = Field(default_factory=list, max_length=12)
    claim_support_status: ClaimSupportStatus = "uncertain"
    claim_support_reason: str = Field(default="", max_length=600)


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
    exact_phrase_match: bool = False
    section_relevant: bool = False


class PaperQuestionAnswerDraft(BaseModel):
    """Model-generated answer before evidence verification."""

    answer: str
    evidence: list[EvidenceDraft] = Field(default_factory=list, max_length=12)
    claims: list[AnswerClaimDraft] = Field(default_factory=list, max_length=12)
    insufficient_information: bool = False


class PaperQuestionAnswer(BaseModel):
    """Evidence-aware answer returned by the paper Q&A pipeline."""

    answer: str
    evidence: list[Evidence] = Field(default_factory=list)
    support_status: Literal[
        "supported",
        "partially_supported",
        "needs_review",
        "insufficient",
    ]
    insufficient_information: bool = False
    claims: list[AnswerClaim] = Field(default_factory=list, max_length=12)
    evidence_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    supported_claims: int = Field(default=0, ge=0)
    total_claims: int = Field(default=0, ge=0)
    retrieved_chunks: list[RetrievedChunkReference] = Field(default_factory=list)
    question_intents: list[str] = Field(default_factory=list)
    retrieval_notice: str = ""
    retrieval_confidence: RetrievalConfidenceLevel = "low"
    retrieval_confidence_reason: str = ""
    retrieval_confidence_signals: list[str] = Field(default_factory=list, max_length=8)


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

