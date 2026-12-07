"""Small stage-specific contracts keep structured output focused and bounded."""

from typing import Annotated
from pydantic import BaseModel, Field
from research.models import EvidenceDraft

Text = Annotated[str, Field(max_length=1800)]


class StageExtraction(BaseModel):
    evidence: list[EvidenceDraft] = Field(default_factory=list, max_length=8)
    explicit_missing_information: list[Text] = Field(default_factory=list, max_length=8)


class OverviewExtraction(StageExtraction):
    title: str = Field(default="", max_length=350)
    authors: list[str] = Field(default_factory=list, max_length=30)
    one_sentence_summary: Text = ""
    research_problem: Text = ""
    core_contributions: list[Text] = Field(default_factory=list, max_length=8)
    limitations: list[Text] = Field(default_factory=list, max_length=8)


class MethodExtraction(StageExtraction):
    method_summary: str = Field(default="", max_length=5000)
    components: list[Text] = Field(default_factory=list, max_length=12)
    code_url: str | None = Field(default=None, max_length=1000)
    dataset_url: str | None = Field(default=None, max_length=1000)


class ExperimentResultDraft(BaseModel):
    dataset: str = Field(default="未说明", max_length=250)
    split: str = Field(default="未说明", max_length=500)
    method: str = Field(default="未说明", max_length=300)
    metric: str = Field(default="未说明", max_length=200)
    value: str = Field(default="未说明", max_length=120)
    unit: str = Field(default="", max_length=80)
    protocol: str = Field(default="未说明", max_length=1000)
    evidence: EvidenceDraft | None = None


class ExperimentExtraction(StageExtraction):
    datasets: list[Text] = Field(default_factory=list, max_length=12)
    baselines: list[Text] = Field(default_factory=list, max_length=12)
    metrics: list[Text] = Field(default_factory=list, max_length=12)
    experiment_setup: list[Text] = Field(default_factory=list, max_length=12)
    results: list[ExperimentResultDraft] = Field(default_factory=list, max_length=12)


class ComparisonPaper(BaseModel):
    paper_id: str
    method_summary: Text = ""
    datasets: list[Text] = Field(default_factory=list, max_length=6)
    metrics: list[Text] = Field(default_factory=list, max_length=6)
    protocol: Text = ""
    limitations: list[Text] = Field(default_factory=list, max_length=4)
    results: list[ExperimentResultDraft] = Field(default_factory=list, max_length=3)
    evidence: list[EvidenceDraft] = Field(default_factory=list, max_length=4)


class ComparisonExtraction(BaseModel):
    papers: list[ComparisonPaper] = Field(min_length=2, max_length=6)
