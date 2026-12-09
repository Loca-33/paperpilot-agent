"""Explicit UI tasks and conservative natural-language routing share one contract."""

import re
from dataclasses import dataclass, asdict

ARTIFACTS = {"analysis": "analysis", "experiment_plan": "plan", "compare": "comparison", "extract_results": "experiments"}
ANALYSIS_REQUEST = re.compile(r"(?:分析|精读).{0,12}(?:论文|文档|讲义)|论文分析流程|analy[sz]e.{0,15}paper", re.I)
PLAN_REQUEST = re.compile(
    r"(?:复现|实验).{0,8}(?:计划|方案)|(?:设计|制订|制定|安排).{0,10}(?:实验|复现)|"
    r"(?:给(?:我|出|个)?|提供|推荐|生成).{0,12}复现实验(?!的?(?:结果|数据|数值|设置|配置|表现|过程|指标))|"
    r"(?:给(?:我|出)?|提供|推荐|生成|换)\s*(?:一个|一套|一项|个)?\s*"
    r"(?:(?:更|最)?(?:简单|轻量|小型|可行)的?\s*)?实验(?:吧)?(?=\s*(?:$|[，。！？、,.!?:：]))|"
    r"\b(?:design|plan).{0,25}experiment|\b(?:give|provide|propose).{0,30}reproduc\w*.{0,15}(?:plan|experiment)",
    re.I,
)

PLAN_REVISION = re.compile(
    r"(?:请\s*)?(?:(?:再|更)?(?:简单|精简|轻量)(?:一点|一些|点|些)?|简化(?:一下)?|"
    r"重做(?:一下|一版)?|再给(?:我)?一版|换(?:个|一个|一版))(?:吧|可以吗|行吗)?[。！？.!?\s]*"
)


@dataclass
class TaskSpec:
    kind: str
    paper_ids: list[str]
    output_kind: str | None = None
    needs_input: str = ""
    depth: str = "light"
    force_refresh: bool = False

    def payload(self):
        return asdict(self)


def route_task(question, mode, scoped_ids, explicit_ids=None, requested="auto", *, after_plan=False):
    explicit_ids = list(explicit_ids if explicit_ids is not None else scoped_ids if len(scoped_ids) == 1 else [])
    if mode == "general":
        explicit_ids = []
    if any(p not in scoped_ids for p in explicit_ids):
        raise ValueError("所选论文不在允许范围内。")
    kind = requested
    if kind == "auto":
        wants_analysis = bool(ANALYSIS_REQUEST.search(question))
        wants_plan = bool(PLAN_REQUEST.search(question) or (after_plan and PLAN_REVISION.fullmatch(question.strip())))
        if "TOOL:" in question:
            kind = "chat"  # Diagnostic/expert prompts still exercise the agent.
        elif wants_analysis and wants_plan:
            kind = "analysis_and_plan"
        elif wants_plan:
            kind = "experiment_plan"
        elif re.search(r"比较|对比|\bcompare\b", question, re.I) and explicit_ids:
            kind = "compare"
        elif re.search(r"(?:提取|整理|生成).{0,15}(?:实验结果表|实验数值|结果表)|extract.{0,20}experiment", question, re.I):
            kind = "extract_results"
        elif wants_analysis:
            kind = "analysis"
        elif mode == "papers" or (explicit_ids and not re.fullmatch(r"[你好您好谢谢\s!！。,.]+|(?i:hi|hello|thanks)[! .]*", question.strip())):
            kind = "qa"
        else:
            kind = "chat"
    depth = "deep" if re.search(r"深度|详细复现|完整复现|严格复现|\bdeep\b", question, re.I) else "light"
    force = bool(re.search(r"重新分析|刷新|重新生成|force.?refresh", question, re.I))
    chosen = explicit_ids or (list(scoped_ids) if len(scoped_ids) == 1 else [])
    task = TaskSpec(kind, chosen, ARTIFACTS.get(kind), depth=depth, force_refresh=force)
    if mode == "general":
        task.paper_ids = []
        if kind in {"analysis", "analysis_and_plan", "extract_results", "compare"}:
            task.needs_input = "当前为通用回答模式，请切换到自动融合或仅依据论文并选择资料。"
    elif kind in {"analysis", "analysis_and_plan", "extract_results"} and len(chosen) != 1:
        task.needs_input = "请先选择一篇需要处理的论文或讲义。"
    elif kind == "compare" and not 2 <= len(chosen) <= 6:
        task.needs_input = "请选择 2～6 篇论文进行专项比较。"
    elif kind == "experiment_plan" and not chosen and re.search(r"这篇|该论文|所选|根据论文|基于论文|based on.{0,12}paper", question, re.I):
        task.needs_input = "请选择本次实验计划需要依据的论文；也可以明确要求不依赖论文的通用方案。"
    if kind == "experiment_plan" and len(chosen) > 1:
        task.needs_input = "轻量实验规划需要一篇主要依据，请选择一篇；多篇方法差异可先使用专项比较。"
    return task


def goal_outcome(task, metadata, tool_results):
    if task.needs_input:
        return "needs_input", task.needs_input
    expected = {task.output_kind} if task.output_kind else set()
    if task.kind == "analysis_and_plan":
        expected = {"analysis", "plan"}
    if expected:
        available = {artifact.get("kind") for artifact in metadata.get("artifacts", [])}
        if not expected <= available:
            if task.kind == "analysis_and_plan" and expected & available:
                missing = "复现实验计划" if "analysis" in available else "论文分析"
                return "partial", f"{missing}尚未完成，已生成的部分可以继续阅读和下载。"
            return "partial" if available else "failed", "没有生成请求的成果，普通背景说明不代表任务已完成。"
        if any(r.get("status") in {"failed", "partial"} for r in tool_results):
            return "partial", "成果已保留，部分工具步骤或内容仍需核对。"
        return "fulfilled", "已生成请求的研究成果。"
    if task.kind == "qa":
        if not metadata.get("sources"):
            return "abstained", "没有获得足够可定位的论文证据；背景解释不属于论文结论。"
        if metadata.get("support_status") != "supported":
            return "partial", "回答中存在尚未获得充分支持的结论，请查看逐条核验。"
    required_tool = {"external_search": "search_external_papers", "save_note": "save_research_note"}.get(task.kind)
    if required_tool and not any(r.get("tool") == required_tool and r.get("status") == "ok" for r in tool_results):
        return "failed", "请求的工具操作没有完成，普通文字说明不代表操作成功。"
    if any(r.get("status") == "failed" for r in tool_results):
        return "partial", "部分工具未完成；请结合来源说明使用当前回答。"
    return "fulfilled", "本轮回答已完成。"
