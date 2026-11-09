"""LangGraph workflow for paper analysis, recovery, and quality control."""

import uuid
from collections.abc import Callable
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from . import analyzer
from .chunking import build_paper_chunks, format_chunks_for_prompt, group_chunks_for_extraction
from .evidence import verify_claim_support, verify_source_evidence
from .models import (
    Evidence,
    EvidenceRepairResult,
    PaperAnalysis,
    PaperChunk,
    PaperFactExtraction,
    ReproductionPlan,
)
from .prompt_security import guarded_system_prompt, untrusted_document_block


EVIDENCE_RETRY_LIMIT = 1
QUALITY_REPAIR_LIMIT = 1
EVIDENCE_RETRY_CONTEXT_CHARACTERS = 48_000


EVIDENCE_RETRY_SYSTEM_PROMPT = guarded_system_prompt("""
你是论文证据引用修复器。输入包含已经提取的论文事实，以及带页码和分块编号的论文原文。

必须遵守：
1. 只修复论文事实的原文证据，不增加新的分析、建议或外部知识。
2. quote 必须是论文分块中的简短连续原文，不得改写、翻译或拼接不连续句子。
3. page 必须来自对应 [PAGE N]，chunk_id 必须来自对应 [CHUNK ...]。
4. 只为能够由当前论文分块直接支持的关键事实提供证据；无法支持时不要伪造。
5. 避免重复引用，最多返回 24 条最重要证据。
6. 只输出符合 JSON Schema 的 JSON 对象，不要输出 Markdown。
""")


class AnalysisWorkflowState(TypedDict, total=False):
    paper_text: str
    user_goal: str
    supplied_chunks: list[dict]
    chunks: list[dict]
    grouped_chunks: dict[str, list[dict]]
    extraction_results: list[dict]
    facts: dict
    missing_information: list[str]
    evidence: list[dict]
    plan: dict
    analysis: dict
    was_limited: bool
    evidence_retry_count: int
    evidence_needs_retry: bool
    repair_count: int
    quality_issues: list[str]
    workflow_events: list[str]


def _model_list(model_type, payloads: list[dict]) -> list:
    return [model_type.model_validate(item) for item in payloads]


def _select_evidence_retry_chunks(chunks: list[PaperChunk]) -> list[PaperChunk]:
    priorities = {
        "abstract": 0,
        "introduction": 1,
        "method": 2,
        "dataset": 3,
        "experimental_setup": 4,
        "implementation_details": 5,
        "experiments": 6,
        "results": 7,
        "ablation": 8,
        "discussion": 9,
        "conclusion": 10,
        "appendix": 11,
    }
    ordered = sorted(
        (chunk for chunk in chunks if chunk.section != "references"),
        key=lambda chunk: (
            priorities.get(chunk.section or "", 12),
            chunk.page_start,
            chunk.chunk_id,
        ),
    )
    selected: list[PaperChunk] = []
    used = 0
    for chunk in ordered:
        if selected and used + len(chunk.text) > EVIDENCE_RETRY_CONTEXT_CHARACTERS:
            continue
        selected.append(chunk)
        used += len(chunk.text)
    return selected


def _evidence_retry_prompt(
    facts: PaperFactExtraction,
    chunks: list[PaperChunk],
) -> str:
    facts_payload = facts.model_dump(
        exclude={"evidence", "explicit_missing_information"}
    )
    document_data = untrusted_document_block(
        "evidence_repair_context",
        {
            "extracted_paper_facts": facts_payload,
            "paper_chunks": format_chunks_for_prompt(chunks),
        },
    )
    return f"""
需要修复证据的非可信论文数据：
{document_data}

请为上述事实重新定位可逐字核验的关键原文引用。
""".strip()


def _quality_issues(
    facts: PaperFactExtraction,
    plan: ReproductionPlan,
    evidence: list[Evidence],
) -> list[str]:
    issues: list[str] = []
    steps = plan.reproduction_steps
    expected_orders = list(range(1, len(steps) + 1))
    if [step.order for step in steps] != expected_orders:
        issues.append("复现步骤编号不连续")
    if any(not step.task.strip() for step in steps):
        issues.append("存在缺少任务描述的复现步骤")
    if any(not step.expected_output.strip() for step in steps):
        issues.append("存在缺少预期产物的复现步骤")
    if any(not step.verification.strip() for step in steps):
        issues.append("存在缺少验收方式的复现步骤")
    if not plan.minimum_deliverables:
        issues.append("最小交付物为空")

    source_verified_count = sum(
        item.source_match_status in {"exact", "fuzzy"}
        for item in evidence
    )
    claim_supported_count = sum(
        item.claim_support_status in {"supported", "partial"}
        for item in evidence
    )
    if not evidence:
        issues.append("没有生成可核验的论文证据")
    elif source_verified_count == 0:
        issues.append("提取到的论文证据均未通过原文核验")
    elif claim_supported_count == 0:
        issues.append("原文引用存在，但没有证据被判定为直接支持对应结论")
    if not facts.research_problem.strip() and not facts.one_sentence_summary.strip():
        issues.append("研究问题和论文摘要均为空")
    return issues


def _assemble_analysis(
    facts: PaperFactExtraction,
    plan: ReproductionPlan,
    missing_information: list[str],
    evidence: list[Evidence],
) -> PaperAnalysis:
    return PaperAnalysis(
        title=facts.title,
        authors=facts.authors,
        one_sentence_summary=facts.one_sentence_summary or facts.research_problem,
        research_problem=facts.research_problem or "未找到",
        core_contributions=facts.core_contributions,
        method_summary=facts.method_summary or "未找到",
        datasets=facts.datasets,
        baselines=facts.baselines,
        metrics=facts.metrics,
        experiment_setup=facts.experiment_setup,
        code_url=facts.code_url,
        dataset_url=facts.dataset_url,
        missing_information=missing_information,
        reproduction_goal=plan.reproduction_goal,
        reproduction_steps=plan.reproduction_steps,
        risks=plan.risks,
        estimated_difficulty=plan.estimated_difficulty,
        estimated_duration=plan.estimated_duration,
        hardware_requirements=plan.hardware_requirements,
        minimum_deliverables=plan.minimum_deliverables,
        evidence=evidence,
    )


class PaperAnalysisWorkflow:
    """One LangGraph workflow; nodes are tasks, not independent agents."""

    def __init__(
        self,
        client: OpenAI,
        model: str,
        progress_callback: Callable[[str], None] | None = None,
        checkpointer: InMemorySaver | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.progress_callback = progress_callback
        self.checkpointer = checkpointer or InMemorySaver()
        self.graph = self._build_graph()

    def _event(
        self,
        state: AnalysisWorkflowState,
        message: str,
        **updates,
    ) -> AnalysisWorkflowState:
        analyzer._notify(self.progress_callback, message)
        return {
            "workflow_events": [*state.get("workflow_events", []), message],
            **updates,
        }

    def parse_node(self, state: AnalysisWorkflowState) -> AnalysisWorkflowState:
        paper_text = state.get("paper_text", "").strip()
        if not paper_text:
            raise ValueError("论文文本为空。")
        return self._event(state, "工作流 · parse_node：论文文本校验完成。")

    def chunk_node(self, state: AnalysisWorkflowState) -> AnalysisWorkflowState:
        supplied = state.get("supplied_chunks") or []
        chunks = (
            _model_list(PaperChunk, supplied)
            if supplied
            else build_paper_chunks(state["paper_text"])
        )
        if not chunks:
            raise ValueError("论文没有生成可分析的文本分块。")
        grouped, was_limited = group_chunks_for_extraction(chunks)
        if not grouped:
            raise ValueError("论文没有可用于事实提取的文本分块。")
        return self._event(
            state,
            "工作流 · chunk_node：章节分块与内容预算完成。",
            chunks=[chunk.model_dump() for chunk in chunks],
            grouped_chunks={
                name: [chunk.model_dump() for chunk in group]
                for name, group in grouped
            },
            extraction_results=[],
            was_limited=was_limited,
        )

    def _extract_groups(
        self,
        state: AnalysisWorkflowState,
        node_name: str,
        group_names: tuple[str, ...],
    ) -> AnalysisWorkflowState:
        grouped = state.get("grouped_chunks", {})
        results = list(state.get("extraction_results", []))
        available = [name for name in group_names if grouped.get(name)]
        if not available:
            return self._event(
                state,
                f"工作流 · {node_name}：当前论文没有对应内容组，已跳过。",
                extraction_results=results,
            )
        for index, group_name in enumerate(available, start=1):
            analyzer._notify(
                self.progress_callback,
                f"工作流 · {node_name}：正在处理{group_name}（{index}/{len(available)}）……",
            )
            group = _model_list(PaperChunk, grouped[group_name])
            extraction = analyzer._call_json_model(
                client=self.client,
                model=self.model,
                system_prompt=analyzer.FACT_SYSTEM_PROMPT,
                user_prompt=analyzer._fact_prompt(group_name, group),
                output_model=PaperFactExtraction,
                stage_name=f"Stage A · {group_name}",
                recovery_callback=self.progress_callback,
            )
            results.append(extraction.model_dump())
        return self._event(
            state,
            f"工作流 · {node_name}：事实提取完成。",
            extraction_results=results,
        )

    def metadata_node(self, state: AnalysisWorkflowState) -> AnalysisWorkflowState:
        return self._extract_groups(state, "metadata_node", ("论文概览",))

    def method_node(self, state: AnalysisWorkflowState) -> AnalysisWorkflowState:
        return self._extract_groups(state, "method_node", ("方法",))

    def experiment_node(self, state: AnalysisWorkflowState) -> AnalysisWorkflowState:
        return self._extract_groups(
            state,
            "experiment_node",
            ("实验", "补充内容"),
        )

    def merge_node(self, state: AnalysisWorkflowState) -> AnalysisWorkflowState:
        extractions = _model_list(
            PaperFactExtraction,
            state.get("extraction_results", []),
        )
        if not extractions:
            raise ValueError("工作流没有生成可合并的论文事实。")
        facts = analyzer._merge_fact_extractions(extractions)
        missing = analyzer._derive_missing_information(facts)
        return self._event(
            state,
            "工作流 · merge_node：多章节事实合并完成。",
            facts=facts.model_dump(),
            missing_information=missing,
        )

    def evidence_verify_node(
        self,
        state: AnalysisWorkflowState,
    ) -> AnalysisWorkflowState:
        facts = PaperFactExtraction.model_validate(state["facts"])
        chunks = _model_list(PaperChunk, state["chunks"])
        source_evidence = verify_source_evidence(
            facts.evidence,
            state["paper_text"],
            chunks,
        )
        evidence = verify_claim_support(
            source_evidence,
            client=self.client,
            model=self.model,
            progress_callback=self.progress_callback,
        )
        verified_count = sum(
            item.source_match_status in {"exact", "fuzzy"}
            for item in evidence
        )
        needs_retry = verified_count == 0
        return self._event(
            state,
            "工作流 · evidence_verify_node：引用与页码核验完成。",
            evidence=[item.model_dump() for item in evidence],
            evidence_needs_retry=needs_retry,
        )

    @staticmethod
    def route_after_evidence(state: AnalysisWorkflowState) -> str:
        if (
            state.get("evidence_needs_retry", False)
            and state.get("evidence_retry_count", 0) < EVIDENCE_RETRY_LIMIT
        ):
            return "retry_extraction_node"
        return "reproduction_plan_node"

    def retry_extraction_node(
        self,
        state: AnalysisWorkflowState,
    ) -> AnalysisWorkflowState:
        facts = PaperFactExtraction.model_validate(state["facts"])
        chunks = _model_list(PaperChunk, state["chunks"])
        selected = _select_evidence_retry_chunks(chunks)
        retry_count = state.get("evidence_retry_count", 0) + 1
        try:
            repaired = analyzer._call_json_model(
                client=self.client,
                model=self.model,
                system_prompt=EVIDENCE_RETRY_SYSTEM_PROMPT,
                user_prompt=_evidence_retry_prompt(facts, selected),
                output_model=EvidenceRepairResult,
                stage_name="Stage B · 证据修复提取",
                recovery_callback=self.progress_callback,
            )
            if repaired.evidence:
                facts = facts.model_copy(update={"evidence": repaired.evidence})
            message = "工作流 · retry_extraction_node：已重新定位原文证据。"
        except RuntimeError:
            message = "工作流 · retry_extraction_node：证据重试失败，保留原结果继续。"
        return self._event(
            state,
            message,
            facts=facts.model_dump(),
            evidence_retry_count=retry_count,
        )

    def reproduction_plan_node(
        self,
        state: AnalysisWorkflowState,
    ) -> AnalysisWorkflowState:
        facts = PaperFactExtraction.model_validate(state["facts"])
        evidence = _model_list(Evidence, state.get("evidence", []))
        plan = analyzer._call_json_model(
            client=self.client,
            model=self.model,
            system_prompt=analyzer.PLANNING_SYSTEM_PROMPT,
            user_prompt=analyzer._planning_prompt(
                state.get("user_goal", ""),
                facts,
                state.get("missing_information", []),
                evidence,
            ),
            output_model=ReproductionPlan,
            stage_name="Stage C · 复现规划",
            recovery_callback=self.progress_callback,
        )
        return self._event(
            state,
            "工作流 · reproduction_plan_node：最小复现计划生成完成。",
            plan=plan.model_dump(),
        )

    def quality_check_node(
        self,
        state: AnalysisWorkflowState,
    ) -> AnalysisWorkflowState:
        facts = PaperFactExtraction.model_validate(state["facts"])
        plan = ReproductionPlan.model_validate(state["plan"])
        evidence = _model_list(Evidence, state.get("evidence", []))
        issues = _quality_issues(facts, plan, evidence)
        message = (
            "工作流 · quality_check_node：质量检查通过。"
            if not issues
            else f"工作流 · quality_check_node：发现 {len(issues)} 项待修复问题。"
        )
        return self._event(state, message, quality_issues=issues)

    @staticmethod
    def route_after_quality(state: AnalysisWorkflowState) -> str:
        if (
            state.get("quality_issues")
            and state.get("repair_count", 0) < QUALITY_REPAIR_LIMIT
        ):
            return "repair_node"
        return "report_node"

    def repair_node(self, state: AnalysisWorkflowState) -> AnalysisWorkflowState:
        facts = PaperFactExtraction.model_validate(state["facts"])
        plan = ReproductionPlan.model_validate(state["plan"])
        repaired_steps = [
            step.model_copy(
                update={
                    "order": index,
                    "task": step.task.strip() or f"完成第 {index} 项复现任务",
                    "expected_output": step.expected_output.strip() or "生成可检查的实验产物",
                    "verification": step.verification.strip() or "人工检查产物是否符合预期",
                }
            )
            for index, step in enumerate(plan.reproduction_steps, start=1)
        ]
        repaired_plan = plan.model_copy(
            update={
                "reproduction_steps": repaired_steps,
                "risks": analyzer._unique_strings(plan.risks)[:8],
                "minimum_deliverables": analyzer._unique_strings(
                    plan.minimum_deliverables
                )[:8],
            }
        )
        missing = list(state.get("missing_information", []))
        missing.extend(f"自动质量检查：{issue}" for issue in state.get("quality_issues", []))
        repaired_facts = facts.model_copy(
            update={
                "title": facts.title.strip() or "未找到",
                "research_problem": facts.research_problem.strip(),
                "method_summary": facts.method_summary.strip(),
            }
        )
        return self._event(
            state,
            "工作流 · repair_node：已执行确定性结构修复。",
            facts=repaired_facts.model_dump(),
            plan=repaired_plan.model_dump(),
            missing_information=analyzer._unique_strings(missing),
            repair_count=state.get("repair_count", 0) + 1,
        )

    def report_node(self, state: AnalysisWorkflowState) -> AnalysisWorkflowState:
        facts = PaperFactExtraction.model_validate(state["facts"])
        plan = ReproductionPlan.model_validate(state["plan"])
        evidence = _model_list(Evidence, state.get("evidence", []))
        missing = list(state.get("missing_information", []))
        if state.get("quality_issues"):
            missing.extend(
                f"自动质量检查：{issue}"
                for issue in state["quality_issues"]
            )
        analysis = _assemble_analysis(
            facts,
            plan,
            analyzer._unique_strings(missing),
            evidence,
        )
        return self._event(
            state,
            "工作流 · report_node：结构化分析结果组装完成。",
            analysis=analysis.model_dump(),
        )

    def _build_graph(self):
        builder = StateGraph(AnalysisWorkflowState)
        builder.add_node("parse_node", self.parse_node)
        builder.add_node("chunk_node", self.chunk_node)
        builder.add_node("metadata_node", self.metadata_node)
        builder.add_node("method_node", self.method_node)
        builder.add_node("experiment_node", self.experiment_node)
        builder.add_node("merge_node", self.merge_node)
        builder.add_node("evidence_verify_node", self.evidence_verify_node)
        builder.add_node("retry_extraction_node", self.retry_extraction_node)
        builder.add_node("reproduction_plan_node", self.reproduction_plan_node)
        builder.add_node("quality_check_node", self.quality_check_node)
        builder.add_node("repair_node", self.repair_node)
        builder.add_node("report_node", self.report_node)

        builder.add_edge(START, "parse_node")
        builder.add_edge("parse_node", "chunk_node")
        builder.add_edge("chunk_node", "metadata_node")
        builder.add_edge("metadata_node", "method_node")
        builder.add_edge("method_node", "experiment_node")
        builder.add_edge("experiment_node", "merge_node")
        builder.add_edge("merge_node", "evidence_verify_node")
        builder.add_conditional_edges(
            "evidence_verify_node",
            self.route_after_evidence,
            {
                "retry_extraction_node": "retry_extraction_node",
                "reproduction_plan_node": "reproduction_plan_node",
            },
        )
        builder.add_edge("retry_extraction_node", "evidence_verify_node")
        builder.add_edge("reproduction_plan_node", "quality_check_node")
        builder.add_conditional_edges(
            "quality_check_node",
            self.route_after_quality,
            {
                "repair_node": "repair_node",
                "report_node": "report_node",
            },
        )
        builder.add_edge("repair_node", "quality_check_node")
        builder.add_edge("report_node", END)
        return builder.compile(checkpointer=self.checkpointer)

    def run(
        self,
        paper_text: str,
        user_goal: str,
        chunks: list[PaperChunk] | tuple[PaperChunk, ...] | None = None,
        thread_id: str | None = None,
    ) -> tuple[PaperAnalysis, bool]:
        initial_state: AnalysisWorkflowState = {
            "paper_text": paper_text,
            "user_goal": user_goal,
            "supplied_chunks": [chunk.model_dump() for chunk in (chunks or [])],
            "evidence_retry_count": 0,
            "repair_count": 0,
            "workflow_events": [],
        }
        result = self.graph.invoke(
            initial_state,
            config={
                "configurable": {
                    "thread_id": thread_id or uuid.uuid4().hex,
                }
            },
        )
        analysis = PaperAnalysis.model_validate(result["analysis"])
        analyzer._notify(self.progress_callback, "LangGraph 论文分析工作流完成。")
        return analysis, bool(result.get("was_limited", False))


def run_analysis_workflow(
    client: OpenAI,
    model: str,
    paper_text: str,
    user_goal: str,
    chunks: list[PaperChunk] | tuple[PaperChunk, ...] | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> tuple[PaperAnalysis, bool]:
    workflow = PaperAnalysisWorkflow(
        client=client,
        model=model,
        progress_callback=progress_callback,
    )
    return workflow.run(
        paper_text=paper_text,
        user_goal=user_goal,
        chunks=chunks,
    )
