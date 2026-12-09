"""Thin task graph around one miiflow loop and bounded research subworkflows."""

import re
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langsmith import tracing_context

from ..documents import get_profile
from ..report_stream import stream_report
from ..task_router import ARTIFACTS, route_task, goal_outcome


REPORT_TOOLS = {
    "analysis": "analyze_paper",
    "experiment_plan": "plan_experiment",
    "compare": "compare_papers",
    "extract_results": "extract_experiment_results",
}


class ResearchState(TypedDict, total=False):
    task: dict
    profiles: list[dict]
    answer: str
    metadata: dict


class ResearchGraph:
    def __init__(self, store, gateway, tools, question, mode, paper_ids, explicit_ids, requested, emit, agent_runner, conversation_id):
        self.store, self.gateway, self.tools = store, gateway, tools
        self.question, self.mode, self.paper_ids = question, mode, paper_ids
        self.explicit_ids, self.requested, self.emit = explicit_ids, requested, emit
        self.agent_runner, self.conversation_id = agent_runner, conversation_id
        self.task = None

    def step(self, name, title, state="running"):
        self.emit("workflow_step", {"workflow_run_id": "research-task", "node": name, "title": title, "status": state})

    def recent_plan(self):
        selected = [] if self.mode == "general" else self.explicit_ids or (self.paper_ids if len(self.paper_ids) == 1 else [])
        if len(selected) > 1:
            return None
        previous = next((m for m in reversed(self.recent_messages) if m["role"] == "assistant"), None)
        if previous is None:
            return None
        card = next((a for a in previous["metadata"].get("artifacts", []) if a.get("kind") == "plan"), None)
        if card is None:
            return None
        artifact = self.store.artifact(card["id"])
        if artifact and artifact["kind"] == "plan" and artifact["paper_id"] == (selected[0] if selected else None):
            return artifact["payload"]
        return None

    async def classify(self, state):
        self.step("classify_task", "识别研究目标与成果类型")
        self.recent_messages = self.store.messages(self.conversation_id)[-16:]
        previous_plan = self.recent_plan() if self.requested in {"auto", "experiment_plan"} else None
        self.task = route_task(
            self.question, self.mode, self.paper_ids, self.explicit_ids, self.requested,
            after_plan=previous_plan is not None,
        )
        self.tools.task_kind = self.task.kind
        if self.task.kind == "experiment_plan":
            self.tools.previous_plan = previous_plan
        self.emit("task", self.task.payload())
        self.step("classify_task", "识别研究目标", "completed")
        return {"task": self.task.payload()}

    async def prepare(self, state):
        self.step("prepare_task", "确认文档身份、范围与上下文策略")
        profiles = []
        if self.mode != "general":
            for paper_id in self.task.paper_ids:
                profiles.append(get_profile(self.store, paper_id))
        # Preserve explicit hardware constraints in earlier user turns without
        # running full-paper analysis or an extra model summarization.
        constraints = [m["content"] for m in self.recent_messages if m["role"] == "user" and re.search(r"(?i)\b(?:cpu|gpu|\d+\s?gb)\b|显卡|内存|预算|硬件", m["content"])]
        self.tools.user_hardware = "\n".join(constraints)[-1000:]
        self.step("prepare_task", "确认文档范围", "completed")
        return {"profiles": profiles}

    async def execute_report(self, kind, *, prefix="", depth=None):
        args = {"paper_id": self.task.paper_ids[0]} if self.task.paper_ids else {}
        if kind == "experiment_plan":
            args.update(goal=self.question[:4000], hardware=self.tools.user_hardware, depth=depth or self.task.depth)
        elif kind == "compare":
            args = {"paper_ids": self.task.paper_ids, "focus": self.question[:1500], "force_refresh": self.task.force_refresh}
        elif kind == "analysis":
            args.update(focus=self.question[:1500], force_refresh=self.task.force_refresh)
        else:
            args["force_refresh"] = self.task.force_refresh
        result = await self.tools.invoke(REPORT_TOOLS[kind], args)
        card = next((a for a in self.tools.artifacts if a["kind"] == ARTIFACTS[kind]), None)
        artifact = self.store.artifact(card["id"]) if card else None
        error = result.get("message") or result.get("data", {}).get("error")
        text = artifact["markdown"] if artifact else error or "本次未能生成请求的研究成果，请查看工具状态后重试。"
        section = prefix + text
        await stream_report(self.emit, section)
        return section, artifact is not None

    async def execute(self, state):
        if self.task.needs_input:
            return {"answer": self.task.needs_input, "metadata": {"sources": [], "basis": "task", "artifacts": []}}
        kind = self.task.kind
        if kind not in REPORT_TOOLS and kind != "analysis_and_plan":
            answer, metadata = await self.agent_runner()
            return {"answer": answer, "metadata": metadata}

        self.emit("answer_start", {"presentation": "report"})
        if kind == "analysis_and_plan":
            reading, has_analysis = await self.execute_report("analysis", prefix="**论文分析**\n\n")
            plan, has_plan = await self.execute_report(
                "experiment_plan", prefix="\n\n---\n\n**最小复现实验**\n\n",
                depth=self.task.depth if has_analysis else "light",
            )
            answer, has_report = reading + plan, has_analysis or has_plan
        else:
            answer, has_report = await self.execute_report(kind)
        basis = "artifact" if has_report else "task"
        return {"answer": answer, "metadata": {"sources": [], "basis": basis, "artifacts": self.tools.artifacts}}

    async def verify(self, state):
        self.step("verify_goal", "检查请求的成果、证据与工具状态")
        metadata = dict(state["metadata"])
        metadata["artifacts"] = self.tools.artifacts
        outcome, notice = goal_outcome(self.task, metadata, self.tools.runner.results)
        metadata.update(outcome=outcome, outcome_notice=notice, task=self.task.payload(), tool_trace=[{key: r.get(key) for key in ("tool", "tool_call_id", "status", "error_code", "duration_ms", "cached")} for r in self.tools.runner.results])
        self.emit("run_outcome", {"outcome": outcome, "message": notice})
        self.step("verify_goal", "检查任务完成情况", "completed" if outcome == "fulfilled" else "needs_review")
        return {"metadata": metadata}

    async def finalize(self, state):
        self.emit("answer_verified", {"content": state["answer"], "outcome": state["metadata"]["outcome"], "support_status": state["metadata"].get("support_status"), "evidence_coverage": state["metadata"].get("evidence_coverage")})
        return state

    async def run(self):
        graph = StateGraph(ResearchState)
        nodes = [("classify", self.classify), ("prepare", self.prepare), ("execute", self.execute), ("verify", self.verify), ("finalize", self.finalize)]
        for name, function in nodes:
            graph.add_node(name, function)
        path = [START, *[n for n, _ in nodes], END]
        for before, after in zip(path, path[1:]):
            graph.add_edge(before, after)
        with tracing_context(enabled=False):
            state = await graph.compile().ainvoke({})
        return state["answer"], state["metadata"]
