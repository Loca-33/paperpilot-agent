"""HTTP and platform result contracts."""

from typing import Literal
from pydantic import BaseModel, Field
from research.models import ReproductionPlan


SourceMode = Literal["auto", "papers", "general"]
TaskType = Literal["auto", "chat", "qa", "analysis", "analysis_and_plan", "experiment_plan", "compare", "extract_results", "external_search", "save_note"]


class CredentialsInput(BaseModel):
    api_key: str | None = Field(default=None, min_length=10, max_length=512, repr=False)
    model: str | None = Field(default=None, min_length=1, max_length=100)


class NameInput(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class ConversationInput(BaseModel):
    title: str = Field(default="新对话", min_length=1, max_length=100)


class RunInput(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    source_mode: SourceMode = "auto"
    paper_ids: list[str] = Field(default_factory=list, max_length=6)
    collection_id: str | None = None
    library_scope: Literal["personal", "system", "both"] = "both"
    resume_workflow_id: str = Field(default="", max_length=40)
    request_id: str = Field(min_length=8, max_length=100)
    task_type: TaskType = "auto"


class NoteInput(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    content: str = Field(min_length=1, max_length=6000)
    paper_ids: list[str] = Field(default_factory=list, max_length=6)


class ReferenceInput(BaseModel):
    provider: Literal["OpenAlex", "arXiv", "Crossref"]
    external_id: str = Field(min_length=1, max_length=500)
    title: str = Field(min_length=1, max_length=500)
    authors: list[str] = Field(default_factory=list, max_length=20)
    year: int | None = Field(default=None, ge=1000, le=3000)
    citation_count: int | None = Field(default=None, ge=0)
    citation_source: str | None = Field(default=None, max_length=100)
    checked_at: str = Field(default="", max_length=50)
    url: str | None = Field(default=None, max_length=2000)
    doi: str | None = Field(default=None, max_length=1000)
    open_access: bool = False


class ResumeInput(BaseModel):
    request_id: str = Field(min_length=8, max_length=100)


class ReviewDecision(BaseModel):
    reference_id: str
    status: Literal["supported", "partial", "unsupported", "uncertain"]
    reason: str = Field(default="", max_length=400)


class AnswerReview(BaseModel):
    decisions: list[ReviewDecision] = Field(default_factory=list, max_length=24)


class ExperimentPlan(ReproductionPlan):
    hypothesis: str = Field(max_length=1500)
    baselines: list[str] = Field(max_length=8)
    variables: list[str] = Field(max_length=8)
    datasets: list[str] = Field(max_length=8)
    metrics: list[str] = Field(max_length=8)
    split_strategy: str = Field(max_length=1200)

