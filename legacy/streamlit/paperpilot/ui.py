"""Reusable Streamlit presentation helpers for PaperPilot."""

from collections import Counter
from html import escape
import re

import streamlit as st


def build_export_filename(
    source_filename: str | None,
    export_name: str,
    extension: str,
) -> str:
    """Build a readable, filesystem-safe export name from the uploaded PDF."""

    source_name = (source_filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    source_stem = re.sub(r"(?i)\.pdf$", "", source_name)
    safe_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", source_stem)
    safe_stem = re.sub(r"\s+", "_", safe_stem)
    safe_stem = re.sub(r"_+", "_", safe_stem).strip(" ._")
    safe_stem = safe_stem[:80].rstrip(" ._") or "paper"
    safe_extension = extension.lstrip(".")
    return f"{safe_stem}_paperpilot_{export_name}.{safe_extension}"


def sort_evidence_by_page(evidence: list[dict]) -> list[dict]:
    """Return evidence in ascending PDF page order, preserving ties."""

    def page_key(item: dict) -> tuple[int, int]:
        try:
            return (0, int(item.get("page")))
        except (TypeError, ValueError):
            return (1, 0)

    return sorted(evidence, key=page_key)


def inject_styles() -> None:
    """Apply the PaperPilot visual system without changing Streamlit behavior."""

    st.markdown(
        """
        <style>
        :root {
            --pp-blue: #2563eb;
            --pp-blue-dark: #1d4ed8;
            --pp-ink: #172033;
            --pp-muted: #667085;
            --pp-border: #e3e8f2;
            --pp-surface: #ffffff;
            --pp-background: #f5f7fb;
        }

        .stApp {
            background: var(--pp-background);
            color: var(--pp-ink);
        }

        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }

        .pp-hero {
            padding: 2rem 2.2rem;
            border-radius: 22px;
            background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 58%, #4f7df3 100%);
            color: #ffffff;
            box-shadow: 0 18px 45px rgba(37, 99, 235, 0.18);
            margin-bottom: 1.4rem;
        }

        .pp-hero h1 {
            color: #ffffff;
            margin: 0 0 0.45rem 0;
            font-size: 2.1rem;
            letter-spacing: -0.03em;
        }

        .pp-hero p {
            margin: 0;
            color: rgba(255, 255, 255, 0.86);
            font-size: 1.02rem;
        }

        .pp-step {
            min-height: 96px;
            padding: 1rem 1.05rem;
            border: 1px solid var(--pp-border);
            border-radius: 16px;
            background: var(--pp-surface);
            box-shadow: 0 7px 22px rgba(31, 41, 55, 0.05);
            margin-bottom: 0.7rem;
        }

        .pp-step-number {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 28px;
            height: 28px;
            border-radius: 9px;
            background: #e8efff;
            color: var(--pp-blue-dark);
            font-weight: 700;
            margin-right: 0.5rem;
        }

        .pp-step-title {
            font-weight: 700;
            color: var(--pp-ink);
        }

        .pp-step-copy {
            display: block;
            margin-top: 0.4rem;
            color: var(--pp-muted);
            font-size: 0.88rem;
        }

        .pp-result-hero {
            padding: 1.35rem 1.5rem;
            border: 1px solid #cbd9ff;
            border-radius: 18px;
            background: linear-gradient(135deg, #f7faff 0%, #eef4ff 100%);
            margin: 0.7rem 0 1rem 0;
        }

        .pp-result-hero h2 {
            margin: 0 0 0.35rem 0;
            color: var(--pp-ink);
            font-size: 1.45rem;
        }

        .pp-result-hero .authors {
            color: var(--pp-muted);
            margin-bottom: 0.8rem;
        }

        .pp-result-hero .summary {
            color: var(--pp-ink);
            font-size: 1.02rem;
            line-height: 1.75;
        }

        .pp-fact-card {
            min-height: 110px;
            padding: 1rem;
            border: 1px solid var(--pp-border);
            border-radius: 15px;
            background: var(--pp-surface);
            box-shadow: 0 6px 18px rgba(31, 41, 55, 0.04);
        }

        .pp-fact-label {
            color: var(--pp-muted);
            font-size: 0.82rem;
            margin-bottom: 0.45rem;
        }

        .pp-fact-value {
            color: var(--pp-ink);
            font-size: 1.05rem;
            font-weight: 700;
            line-height: 1.4;
            overflow-wrap: anywhere;
        }

        .pp-meta-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.35rem 0 0.8rem 0;
        }

        .pp-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.25rem 0.62rem;
            border-radius: 999px;
            background: #edf2ff;
            color: #3157a6;
            font-size: 0.82rem;
            font-weight: 600;
        }

        div[data-testid="stFileUploader"] {
            padding: 0.45rem 0.65rem;
            border: 1px dashed #9db7f3;
            border-radius: 16px;
            background: #fbfcff;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--pp-border);
            border-radius: 16px;
            background: var(--pp-surface);
            box-shadow: 0 5px 18px rgba(31, 41, 55, 0.035);
        }

        div[data-testid="stAlert"] {
            border-radius: 13px;
        }

        div[data-testid="stDownloadButton"] button,
        div[data-testid="stButton"] button {
            border-radius: 11px;
            min-height: 42px;
        }

        div[data-baseweb="tab-list"] {
            gap: 0.35rem;
        }

        div[data-baseweb="tab"] {
            border-radius: 10px 10px 0 0;
            padding-left: 1rem;
            padding-right: 1rem;
        }

        @media (max-width: 700px) {
            .block-container { padding: 1rem 0.8rem 3rem; }
            .pp-hero { padding: 1.4rem; border-radius: 17px; }
            .pp-hero h1 { font-size: 1.65rem; }
            .pp-fact-card { min-height: auto; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <section class="pp-hero">
            <h1>📄 PaperPilot</h1>
            <p>从论文阅读到最小复现计划：上传 PDF，获得可核对、可执行的结构化报告。</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_workflow_steps() -> None:
    steps = [
        ("1", "上传论文", "选择文字可复制的 PDF，建议 5～30 页"),
        ("2", "选择分析目标", "使用预设目标，或填写自己的关注点"),
        ("3", "生成报告", "查看论文解读、复现路线和原文证据"),
    ]
    columns = st.columns(3)
    for column, (number, title, copy) in zip(columns, steps):
        with column:
            st.markdown(
                f"""
                <div class="pp-step">
                    <span class="pp-step-number">{number}</span>
                    <span class="pp-step-title">{escape(title)}</span>
                    <span class="pp-step-copy">{escape(copy)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_result_header(data: dict, analyzed_pages: int, total_pages: int) -> None:
    authors = "、".join(data.get("authors") or []) or "作者未找到"
    summary = data.get("one_sentence_summary") or data.get("research_problem") or "未生成摘要"
    st.markdown(
        f"""
        <section class="pp-result-hero">
            <h2>{escape(data.get('title') or '未找到论文标题')}</h2>
            <div class="authors">{escape(authors)}</div>
            <div class="summary"><strong>一句话结论：</strong>{escape(summary)}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    facts = [
        ("分析范围", f"{analyzed_pages}/{total_pages} 页"),
        ("复现难度 · Agent 推断", data.get("estimated_difficulty") or "未提供"),
        ("预计复现时间 · Agent 推断", data.get("estimated_duration") or "未提供"),
        ("最低硬件要求 · Agent 推断", data.get("hardware_requirements") or "未提供"),
    ]
    columns = st.columns(4)
    for column, (label, value) in zip(columns, facts):
        with column:
            st.markdown(
                f"""
                <div class="pp-fact-card">
                    <div class="pp-fact-label">{escape(str(label))}</div>
                    <div class="pp-fact-value">{escape(str(value))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_step_metadata(step: dict) -> None:
    tools = "、".join(step.get("tools") or []) or "未指定"
    values = [
        f"预计耗时：{step.get('estimated_time') or '未提供'}",
        f"难度：{step.get('difficulty') or '未提供'}",
        f"工具：{tools}",
    ]
    pills = "".join(f'<span class="pp-pill">{escape(value)}</span>' for value in values)
    st.markdown(f'<div class="pp-meta-row">{pills}</div>', unsafe_allow_html=True)


def render_evidence_metadata(item: dict) -> None:
    source_status_labels = {
        "exact": "✓ 来源精确匹配",
        "fuzzy": "≈ 来源模糊匹配",
        "not_found": "! 来源未找到",
    }
    claim_status_labels = {
        "supported": "✓ 结论已支持",
        "partial": "△ 结论部分支持",
        "unsupported": "✕ 结论不支持",
        "uncertain": "? 结论待复核",
    }
    type_labels = {
        "paper_fact": "论文原文事实",
        "agent_inference": "Agent 推断",
        "external_source": "外部来源",
    }
    values = [
        type_labels.get(item.get("evidence_type"), "来源未知"),
        source_status_labels.get(
            item.get("source_match_status"),
            {
                "verified_exact": "✓ 来源精确匹配",
                "verified_fuzzy": "≈ 来源模糊匹配",
                "unverified": "! 来源未找到",
            }.get(item.get("verification_status"), "来源状态未知"),
        ),
        claim_status_labels.get(
            item.get("claim_support_status"),
            "? 结论状态未知",
        ),
    ]
    if item.get("chunk_id"):
        values.append(f"分块：{item['chunk_id']}")
    pills = "".join(f'<span class="pp-pill">{escape(value)}</span>' for value in values)
    st.markdown(f'<div class="pp-meta-row">{pills}</div>', unsafe_allow_html=True)
    if item.get("claim_support_reason"):
        st.caption(f"语义核验说明：{item['claim_support_reason']}")


def render_information_chart(data: dict) -> None:
    records = [
        {"类别": "核心贡献", "数量": len(data.get("core_contributions") or [])},
        {"类别": "数据集", "数量": len(data.get("datasets") or [])},
        {"类别": "对比方法", "数量": len(data.get("baselines") or [])},
        {"类别": "评价指标", "数量": len(data.get("metrics") or [])},
        {"类别": "实验设置", "数量": len(data.get("experiment_setup") or [])},
        {"类别": "原文证据", "数量": len(data.get("evidence") or [])},
    ]
    max_value = max((record["数量"] for record in records), default=0)
    st.vega_lite_chart(
        spec={
            "data": {"values": records},
            "mark": {"type": "bar", "cornerRadiusEnd": 6, "color": "#3b6fe8"},
            "encoding": {
                "x": {
                    "field": "数量",
                    "type": "quantitative",
                    "title": "提取条目数",
                    "scale": {"domain": [0, max(1, max_value)]},
                    "axis": {"tickMinStep": 1},
                },
                "y": {"field": "类别", "type": "nominal", "title": None, "sort": None},
                "tooltip": [
                    {"field": "类别", "type": "nominal"},
                    {"field": "数量", "type": "quantitative"},
                ],
            },
            "height": 245,
            "title": "结构化信息数量",
        },
        width="stretch",
    )
    st.caption("条目数反映模型从论文中提取到的信息数量，不代表论文质量评分。")


def render_evidence_chart(evidence: list[dict]) -> None:
    source_status_labels = {
        "exact": "来源精确匹配",
        "fuzzy": "来源模糊匹配",
        "not_found": "来源未找到",
        # Compatibility with evidence exported before the two-stage change.
        "verified_exact": "来源精确匹配",
        "verified_fuzzy": "来源模糊匹配",
        "unverified": "来源未找到",
    }
    counts = Counter(
        (
            int(item["page"]),
            source_status_labels.get(
                item.get("source_match_status") or item.get("verification_status"),
                "来源未找到",
            ),
        )
        for item in evidence
        if item.get("page") is not None
    )
    if not counts:
        st.info("暂无可绘制的页码证据。")
        return
    records = [
        {"页码": page, "来源匹配状态": status, "证据数": count}
        for (page, status), count in sorted(counts.items())
    ]
    st.vega_lite_chart(
        spec={
            "data": {"values": records},
            "mark": {"type": "bar", "cornerRadiusTopLeft": 4, "cornerRadiusTopRight": 4},
            "encoding": {
                "x": {
                    "field": "页码",
                    "type": "ordinal",
                    "title": "PDF 页码",
                    "sort": "ascending",
                    "axis": {"labelAngle": 0},
                },
                "y": {
                    "field": "证据数",
                    "type": "quantitative",
                    "title": "证据条数",
                    "axis": {"tickMinStep": 1},
                },
                "color": {
                    "field": "来源匹配状态",
                    "type": "nominal",
                    "title": "来源匹配状态",
                    "scale": {
                        "domain": ["来源精确匹配", "来源模糊匹配", "来源未找到"],
                        "range": ["#16a34a", "#f59e0b", "#dc2626"],
                    },
                },
                "tooltip": [
                    {"field": "页码", "type": "ordinal", "title": "第几页"},
                    {"field": "来源匹配状态", "type": "nominal"},
                    {"field": "证据数", "type": "quantitative"},
                ],
            },
            "height": 250,
            "title": "来源匹配页码分布",
        },
        width="stretch",
    )
    st.caption("来源匹配只表示 quote 在对应页面的存在程度，不代表 claim 已被论文支持。")

    claim_status_labels = {
        "supported": "结论已支持",
        "partial": "结论部分支持",
        "unsupported": "结论不支持",
        "uncertain": "结论待复核",
    }
    claim_counts = Counter(
        (
            int(item["page"]),
            claim_status_labels.get(
                item.get("claim_support_status"),
                "结论待复核",
            ),
        )
        for item in evidence
        if item.get("page") is not None
    )
    if claim_counts:
        claim_records = [
            {"页码": page, "结论支持状态": status, "证据数": count}
            for (page, status), count in sorted(claim_counts.items())
        ]
        st.vega_lite_chart(
            spec={
                "data": {"values": claim_records},
                "mark": {
                    "type": "bar",
                    "cornerRadiusTopLeft": 4,
                    "cornerRadiusTopRight": 4,
                },
                "encoding": {
                    "x": {
                        "field": "页码",
                        "type": "ordinal",
                        "title": "PDF 页码",
                        "sort": "ascending",
                        "axis": {"labelAngle": 0},
                    },
                    "y": {
                        "field": "证据数",
                        "type": "quantitative",
                        "title": "证据条数",
                        "axis": {"tickMinStep": 1},
                    },
                    "color": {
                        "field": "结论支持状态",
                        "type": "nominal",
                        "title": "结论支持状态",
                        "scale": {
                            "domain": [
                                "结论已支持",
                                "结论部分支持",
                                "结论不支持",
                                "结论待复核",
                            ],
                            "range": ["#16a34a", "#f59e0b", "#dc2626", "#64748b"],
                        },
                    },
                    "tooltip": [
                        {"field": "页码", "type": "ordinal", "title": "第几页"},
                        {"field": "结论支持状态", "type": "nominal"},
                        {"field": "证据数", "type": "quantitative"},
                    ],
                },
                "height": 250,
                "title": "结论与原文引用的支持关系",
            },
            width="stretch",
        )
        st.caption(
            "结论支持状态由 claim 与 quote 的语义核验得到；部分支持、 不支持和待复核内容不应当当作确定事实。"
        )
