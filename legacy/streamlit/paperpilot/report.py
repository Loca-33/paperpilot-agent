"""Render structured analysis as Markdown."""

from .models import PaperAnalysis


def _bullets(items: list[str], empty_text: str = "未找到") -> str:
    return "\n".join(f"- {item}" for item in items) if items else f"- {empty_text}"


def analysis_to_markdown(analysis: PaperAnalysis, was_trimmed: bool = False) -> str:
    authors = "、".join(analysis.authors) if analysis.authors else "未找到"
    limitation = (
        "> 注意：部分章节分块超过本次分析预算；系统优先处理了论文概览、方法和实验相关内容。\n\n"
        if was_trimmed
        else ""
    )

    step_sections = []
    for step in sorted(analysis.reproduction_steps, key=lambda item: item.order):
        tools = "、".join(step.tools) if step.tools else "未指定"
        command = ""
        if step.command:
            indented_command = "\n".join(f"    {line}" for line in step.command.splitlines())
            command = f"\n- 可复制命令：\n\n{indented_command}"
        step_sections.append(
            f"### {step.order}. {step.task}\n\n"
            f"- 预计耗时：{step.estimated_time}\n"
            f"- 难度：{step.difficulty}\n"
            f"- 所需工具：{tools}\n"
            f"- 预期产物：{step.expected_output}\n"
            f"- 验收方式：{step.verification}"
            f"{command}"
        )
    steps = "\n\n".join(step_sections)
    source_status_labels = {
        "exact": "精确匹配",
        "fuzzy": "模糊匹配",
        "not_found": "未找到",
    }
    claim_status_labels = {
        "supported": "支持",
        "partial": "部分支持",
        "unsupported": "不支持",
        "uncertain": "不确定",
    }
    type_labels = {
        "paper_fact": "论文原文事实",
        "agent_inference": "Agent 推断",
        "external_source": "外部来源",
    }
    evidence = "\n".join(
        f"- [{item.id or '无编号'}] 第 {item.page} 页：**{item.claim}**  \n"
        f"  类型：{type_labels[item.evidence_type]}；"
        f"来源匹配：{source_status_labels.get(item.source_match_status, '未知')}；"
        f"结论支持：{claim_status_labels.get(item.claim_support_status, '未知')}；"
        f"分块：{item.chunk_id or '未关联'}  \n"
        f"  原文依据：{item.quote}  \n"
        f"  语义核验说明：{item.claim_support_reason or '未提供'}"
        for item in analysis.evidence
    )

    resources = []
    if analysis.code_url:
        resources.append(f"- 代码地址：{analysis.code_url}")
    if analysis.dataset_url:
        resources.append(f"- 数据集地址：{analysis.dataset_url}")
    resources_text = "\n".join(resources) if resources else "- 未找到"

    return f"""# 论文阅读与最小复现计划

{limitation}## 基本信息

- 论文：{analysis.title}
- 作者：{authors}
- 复现难度（Agent 推断）：{analysis.estimated_difficulty}
- 预计复现时间（Agent 推断）：{analysis.estimated_duration}
- 最低硬件要求（Agent 推断）：{analysis.hardware_requirements}

## 一句话结论

{analysis.one_sentence_summary or analysis.research_problem}

## 研究问题

{analysis.research_problem}

## 核心贡献

{_bullets(analysis.core_contributions)}

## 方法概述

{analysis.method_summary}

## 数据集

{_bullets(analysis.datasets)}

## 对比方法

{_bullets(analysis.baselines)}

## 评价指标

{_bullets(analysis.metrics)}

## 实验设置

{_bullets(analysis.experiment_setup)}

## 论文资源

{resources_text}

## 缺失信息

{_bullets(analysis.missing_information, '没有发现明显缺失信息')}

## 最小复现步骤

> 以下复现目标、时间、难度、硬件、风险和步骤属于 Agent 建议，不是论文原文事实。

### 复现目标

{analysis.reproduction_goal or '未生成复现目标'}

{steps or '未生成复现步骤'}

## 风险与限制

{_bullets(analysis.risks, '暂无')}

## 项目最小交付物

{_bullets(analysis.minimum_deliverables)}

## 论文证据

{evidence or '- 未提取到页码证据'}
"""
