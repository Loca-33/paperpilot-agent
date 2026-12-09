"""Async analysis/experiment services reusing PaperPilot's existing contracts."""

from research.prompt_security import guarded_system_prompt, untrusted_document_block

from .provider import DeepSeekGateway
from .schemas import ExperimentPlan
from .storage import Store


def bullets(items) -> str:
    return "\n".join(f"- {item}" for item in items) or "- 当前资料未明确提供"


def reading_markdown(data: dict) -> str:
    source_names = {"exact": "原文精确匹配", "fuzzy": "原文近似匹配，需核对", "not_found": "未能定位原文"}
    support_names = {"supported": "直接支持", "partial": "部分支持", "unsupported": "不支持该结论", "uncertain": "尚无法确认"}
    lecture = (data.get("document_profile") or {}).get("document_type") == "lecture"
    sections = [f"# {data['title']}", data.get("one_sentence_summary", ""), ("## 讲义主题\n" if lecture else "## 研究问题\n") + data.get("research_problem", ""), ("## 主要教学内容\n" if lecture else "## 核心贡献\n") + bullets(data.get("core_contributions", [])), "## 方法与概念\n" + data.get("method_summary", "")]
    for label, key in [("数据集", "datasets"), ("对比方法", "baselines"), ("评价指标", "metrics"), ("实验设置", "experiment_setup"), ("明确缺失或待核对信息", "explicit_missing_information")]:
        sections.append(f"## {label}\n" + bullets(data.get(key, [])))
    rendered = []
    for evidence in sorted(data.get("evidence", []), key=lambda item: item["page"]):
        quote = evidence["quote"].replace("\n", "\n> ")
        source = source_names.get(evidence["source_match_status"], "待核对")
        support = support_names.get(evidence["claim_support_status"], "尚无法确认")
        location = f"PDF 第 {evidence['page']} 页" if data.get("full_text_status", "full_text") == "full_text" else "公开摘要 / 元数据段落"
        rendered.append(f"### {location}\n{evidence['claim']}\n\n> {quote}\n\n来源：{source}；结论支持：{support}。")
    sections.append("## 原文证据\n" + ("\n\n".join(rendered) or "未提取到可定位的证据，请回到原文核对。"))
    sections.append(f"> 本次读取前 {data['indexed_pages']}/{data['total_pages']} 页；提取内容另受上下文预算约束。未找到不等于整篇论文没有。")
    if data.get("experiment_results"):
        sections.append("## 实验结果表\n" + experiment_table(data["experiment_results"]))
    if data.get("quality_issues"):
        sections.append("## 待核对事项\n" + bullets(data["quality_issues"]))
    sections.append("> " + data.get("scope_notice", "引用存在与结论受支持分别核验。"))
    return "\n\n".join(sections)


async def analyze(store: Store, gateway: DeepSeekGateway, paper_id: str, focus: str, emit, *, force_refresh=False, resume_id="") -> dict:
    from .workflows.analysis_graph import run_analysis
    return await run_analysis(store, gateway, paper_id, focus, emit, force_refresh=force_refresh, resume_id=resume_id)


def plan_markdown(data: dict) -> str:
    content = [f"# {data['reproduction_goal']}", "> 本文是待验证的实验建议。时间、难度、硬件和未见于论文的配置均为估计；没有执行任何代码。", "## 实验假设\n" + data["hypothesis"]]
    for title, key in [("基线与对照", "baselines"), ("实验变量", "variables"), ("数据", "datasets"), ("评价指标", "metrics")]:
        content.append(f"## {title}\n" + bullets(data[key]))
    content.extend(["## 数据划分\n" + data["split_strategy"], f"## 资源与预算\n- 硬件：{data['hardware_requirements']}\n- 预计时间：{data['estimated_duration']}\n- 难度：{data['estimated_difficulty']}"])
    for step in data["reproduction_steps"]:
        content.append(f"## {step['order']}. {step['task']}\n- 工具：{'、'.join(step['tools'])}\n- 预计耗时：{step['estimated_time']}\n- 产物：{step['expected_output']}\n- 验收：{step['verification']}")
    content.extend(["## 风险\n" + bullets(data["risks"]), "## 最小交付物\n" + bullets(data["minimum_deliverables"])])
    return "\n\n".join(content)


async def plan(
    store: Store, gateway: DeepSeekGateway, goal: str, hardware: str,
    paper_id: str | None, sources: list[dict], *, depth="light",
    basis_analysis=None, previous_plan: dict | None = None,
) -> dict:
    from .context import planning_context
    prepared = planning_context(store, paper_id, goal) if paper_id else None
    existing = basis_analysis
    if existing is None and paper_id and depth == "deep":
        existing = store.latest_analysis(paper_id)
    relevant = [s for s in sources if not paper_id or s.get("paper_id") == paper_id]
    reading = None
    if existing:
        data = existing["payload"]
        reading = {key: str(data.get(key, ""))[:2500] for key in ("title", "one_sentence_summary", "method_summary")}
        for key in ("datasets", "baselines", "metrics", "experiment_setup", "quality_issues"):
            reading[key] = [str(item)[:500] for item in data.get(key, [])[:6]]
        reading["verified_evidence"] = [item for item in data.get("evidence", [])
                                        if item.get("source_match_status") == "exact" and item.get("claim_support_status") == "supported"][:8]
    context = {"analysis": reading, "document": prepared, "source_passages": relevant[-10:]}
    if previous_plan:
        context["previous_plan"] = {
            key: previous_plan.get(key, "")[:400]
            for key in ("reproduction_goal", "hypothesis", "hardware_requirements")
        }
        context["previous_plan"]["steps"] = [step["task"][:240] for step in previous_plan.get("reproduction_steps", [])[:6]]
    system = guarded_system_prompt("""
你是谨慎的实验设计与最小复现规划助手。生成完整 JSON。
结合用户目标、硬件与给出的资料，明确假设、基线、变量、数据划分、指标和验收标准。
以提供的原文片段或已经验证的原文引文确认原论文配置。分析报告中的摘要和未核验字段仅作线索，其他参数、耗时、硬件均应写为建议起点或估计。
未指定硬件时提供保守方案并说明需用户确认，不要假称已完成实验。
课程讲义应按其中的概念或应用设计教学验证实验，不要冒充复现原论文实测结果；文档标题冲突时使用文档档案的 display_title。
如果用户要求简化上一版，保留研究目标，优先给出一个对照、一个主要指标和 2～3 个必要步骤，减少非必要依赖。上一版计划仅供修改参考。
不要执行代码，不要下载资源。command 字段全部留空。步骤最多 6 项，严格区分验证与训练数据。
""")
    prompt = f"目标：{goal[:4000]}\n硬件约束：{hardware[:1000] or '未说明，请给保守起点并列出需确认事项'}\n" + untrusted_document_block("experiment_basis", context)
    result = await gateway.structured(ExperimentPlan, system, prompt)
    for step in result.reproduction_steps:
        step.command = ""
    data = {**result.model_dump(), "basis": "document_guided_proposal" if paper_id else "agent_proposal", "basis_analysis_id": existing["id"] if existing else None, "paper_id": paper_id, "planning_depth": depth, "document_profile": prepared["profile"] if prepared else None, "covered_pages": prepared["covered_pages"] if prepared else [], "source_passages": relevant[-10:], "scope_notice": "数据集、参数、硬件与耗时均为待验证建议，除非明确关联原文；未执行任何实验。"}
    markdown = plan_markdown(data)
    if prepared:
        markdown += "\n\n## 文档依据与范围\n" + prepared["profile"]["display_title"] + " · " + prepared["profile"]["type_label"] + "\n\n" + data["scope_notice"]
        for source in relevant[-10:]:
            location = f"PDF 第 {source['page']} 页" if prepared["profile"]["full_text_status"] == "full_text" else "公开摘要 / 元数据段落"
            markdown += f"\n\n### {location}\n> " + source["quote"].replace("\n", "\n> ")
    return store.add_artifact("plan", f"{result.reproduction_goal[:100]} · 实验计划", data, markdown, paper_id)



def experiment_table(rows: list[dict]) -> str:
    def cell(value):
        return str(value or "未说明").replace("|", "\\|").replace("\n", " ")
    lines = ["| 数据集 | 划分 | 方法 | 指标 | 数值 | 协议 | 原文页 | 核验 |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    support = {"supported": "直接支持", "partial": "部分支持", "unsupported": "不支持", "uncertain": "待核对"}
    for row in rows:
        values = [row.get("dataset"), row.get("split"), row.get("method"), row.get("metric"), str(row.get("value", "")) + str(row.get("unit", "")), row.get("protocol"), row.get("page"), support.get(row.get("claim_support_status"), "待核对")]
        lines.append("| " + " | ".join(cell(v) for v in values) + " |")
    return "\n".join(lines)

