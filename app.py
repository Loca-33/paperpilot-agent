"""Streamlit user interface for PaperPilot MVP."""

import json
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from paperpilot.analyzer import analyze_paper
from paperpilot.pdf_reader import extract_pdf_text
from paperpilot.report import analysis_to_markdown
from paperpilot.ui import (
    build_export_filename,
    inject_styles,
    render_evidence_chart,
    render_evidence_metadata,
    render_hero,
    render_information_chart,
    render_result_header,
    render_step_metadata,
    render_workflow_steps,
    sort_evidence_by_page,
)


ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(ENV_PATH, override=True)

st.set_page_config(
    page_title="PaperPilot｜论文阅读与复现计划",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_styles()


GOAL_PRESETS = {
    "快速读懂论文": (
        "提取论文的研究问题、核心贡献、方法、数据集和主要实验结论，"
        "并用清晰中文生成结构化阅读报告。"
    ),
    "提取实验配置": (
        "重点提取数据集、数据处理、模型结构、训练参数、对比方法、评价指标和硬件配置，"
        "缺失的信息必须明确标注。"
    ),
    "制订最小复现计划": (
        "阅读论文，并设计一个适合个人电脑完成的最小复现实验，"
        "给出分步任务、预计耗时、所需工具、预期产物和验收方式。"
    ),
    "自定义目标": "",
}


render_hero()
render_workflow_steps()

with st.sidebar:
    st.header("分析设置")
    max_pages = st.slider(
        "最多读取页数",
        min_value=5,
        max_value=60,
        value=20,
        step=5,
        help="页数越多，分析时间和 API 消耗通常越高。第一次建议选择 10～20 页。",
    )

    with st.expander("高级设置", expanded=False):
        model = st.text_input(
            "模型名称",
            value=os.getenv("OPENAI_MODEL", "deepseek-flash"),
            help="填写 DeepSeek API 文档提供的准确模型名称。",
        )
        api_base_url = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com").rstrip("/")
        st.caption(f"API 地址：{api_base_url}")

    if os.getenv("OPENAI_API_KEY"):
        st.success("API 已连接到项目配置")
    else:
        st.error("没有读取到 API Key，请检查项目根目录的 .env")

    st.info("PaperPilot 只生成阅读与复现计划，不会自动执行论文代码。")

st.subheader("第 1 步：上传论文")
uploaded_file = st.file_uploader(
    "选择论文 PDF",
    type=["pdf"],
    help="推荐上传 5～30 页且文字可以选中复制的 PDF；扫描版暂不支持。",
)
if uploaded_file is not None:
    file_size_mb = uploaded_file.size / (1024 * 1024)
    st.success(f"已选择：{uploaded_file.name}（{file_size_mb:.2f} MB）")
else:
    st.caption("推荐上传 5～30 页的文本型 PDF；复杂扫描件和加密文件暂不支持。")

st.subheader("第 2 步：选择分析目标")
selected_goal = st.radio(
    "分析目标",
    options=list(GOAL_PRESETS),
    index=2,
    horizontal=True,
    label_visibility="collapsed",
)

if selected_goal == "自定义目标":
    user_goal = st.text_area(
        "你希望复现什么？",
        placeholder="例如：重点分析消融实验，并设计一个只使用 CPU 的最小复现方案。",
        height=110,
    )
else:
    user_goal = GOAL_PRESETS[selected_goal]
    st.info(user_goal)

st.subheader("第 3 步：生成报告")
analyze_clicked = st.button(
    "开始分析论文",
    type="primary",
    width="stretch",
    disabled=uploaded_file is None,
)

if uploaded_file is None:
    st.caption("上传 PDF 后即可开始分析。")

if analyze_clicked:
    try:
        with st.status("正在读取论文……", expanded=True) as status:
            extracted = extract_pdf_text(uploaded_file.getvalue(), max_pages=max_pages)
            st.write(
                f"已读取 {extracted.analyzed_pages}/{extracted.total_pages} 页，"
                f"提取 {extracted.character_count:,} 个字符，"
                f"识别 {len(extracted.chunks)} 个章节分块。"
            )

            def update_pipeline_status(message: str) -> None:
                status.update(label=message)
                st.write(message)

            analysis, was_trimmed = analyze_paper(
                paper_text=extracted.text,
                user_goal=user_goal,
                model=model,
                chunks=extracted.chunks,
                progress_callback=update_pipeline_status,
            )
            for key in list(st.session_state):
                if key.startswith("repro_done_"):
                    del st.session_state[key]
            st.session_state["analysis"] = analysis.model_dump()
            st.session_state["was_trimmed"] = was_trimmed
            st.session_state["report"] = analysis_to_markdown(analysis, was_trimmed)
            st.session_state["extraction_summary"] = {
                "analyzed_pages": extracted.analyzed_pages,
                "total_pages": extracted.total_pages,
                "character_count": extracted.character_count,
                "chunk_count": len(extracted.chunks),
                "file_name": uploaded_file.name,
            }
            status.update(label="分析完成", state="complete", expanded=False)
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))
    except Exception:
        st.error("出现未预期错误，请查看终端日志并确认依赖安装完整。")
        raise

if "analysis" in st.session_state:
    st.divider()
    data = st.session_state["analysis"]
    report = st.session_state["report"]
    extraction = st.session_state.get("extraction_summary", {})
    analyzed_pages = extraction.get("analyzed_pages", 0)
    total_pages = extraction.get("total_pages", analyzed_pages)

    st.header("分析结果")
    render_result_header(data, analyzed_pages, total_pages)

    if st.session_state.get("was_trimmed"):
        st.warning(
            "部分章节分块超过本次分析预算，系统已优先保留论文概览、方法和实验相关内容。"
        )

    tab_summary, tab_experiment, tab_plan, tab_evidence = st.tabs(
        ["论文概览", "实验信息", "复现计划", "论文证据"]
    )

    with tab_summary:
        left, right = st.columns([1.18, 0.82], gap="large")
        with left:
            st.subheader("研究问题")
            st.write(data["research_problem"])
            st.subheader("核心贡献")
            for item in data["core_contributions"]:
                st.markdown(f"- {item}")
            st.subheader("方法概述")
            st.write(data["method_summary"])
        with right:
            render_information_chart(data)

    with tab_experiment:
        col1, col2 = st.columns(2, gap="large")
        with col1:
            with st.container(border=True):
                st.subheader("数据集")
                st.write(data["datasets"] or ["未找到"])
            with st.container(border=True):
                st.subheader("评价指标")
                st.write(data["metrics"] or ["未找到"])
        with col2:
            with st.container(border=True):
                st.subheader("对比方法")
                st.write(data["baselines"] or ["未找到"])
            with st.container(border=True):
                st.subheader("实验设置")
                st.write(data["experiment_setup"] or ["未找到"])
        with st.container(border=True):
            st.subheader("论文中缺失的信息")
            st.write(data["missing_information"] or ["没有发现明显缺失信息"])
        if data.get("code_url") or data.get("dataset_url"):
            with st.container(border=True):
                st.subheader("论文资源")
                if data.get("code_url"):
                    st.write(f"代码地址：{data['code_url']}")
                if data.get("dataset_url"):
                    st.write(f"数据集地址：{data['dataset_url']}")

    with tab_plan:
        st.info(
            "本页的复现目标、时间、难度、硬件、风险和步骤属于 Agent 建议；"
            "论文原文事实请以“论文证据”页中通过核验的内容为准。"
        )
        if data.get("reproduction_goal"):
            st.subheader("复现目标")
            st.write(data["reproduction_goal"])
        steps = sorted(data["reproduction_steps"], key=lambda item: item["order"])
        step_keys = [
            f"repro_done_{index}_{step['order']}" for index, step in enumerate(steps)
        ]
        completed = sum(
            bool(st.session_state.get(step_key, False)) for step_key in step_keys
        )
        total_steps = len(steps)
        progress = completed / total_steps if total_steps else 0.0
        st.progress(progress, text=f"已完成 {completed}/{total_steps} 个复现步骤")

        for step, step_key in zip(steps, step_keys):
            with st.container(border=True):
                st.checkbox(
                    f"第 {step['order']} 步：{step['task']}",
                    key=step_key,
                )
                render_step_metadata(step)
                output_col, verify_col = st.columns(2, gap="large")
                with output_col:
                    st.markdown("**预期产物**")
                    st.write(step["expected_output"])
                with verify_col:
                    st.markdown("**验收方式**")
                    st.write(step["verification"])
                if step.get("command"):
                    st.markdown("**可复制命令**")
                    st.code(step["command"], language="powershell")
                    st.caption("命令由模型根据论文生成，执行前请核对文件路径、依赖和参数。")

        risk_col, deliverable_col = st.columns(2, gap="large")
        with risk_col:
            with st.container(border=True):
                st.subheader("风险")
                st.write(data["risks"] or ["暂无"])
        with deliverable_col:
            with st.container(border=True):
                st.subheader("最小交付物")
                st.write(data["minimum_deliverables"] or ["未生成"])

    with tab_evidence:
        render_evidence_chart(data["evidence"])
        st.subheader("证据详情")
        for item in sort_evidence_by_page(data["evidence"]):
            with st.container(border=True):
                st.markdown(f"**第 {item['page']} 页 · {item['claim']}**")
                render_evidence_metadata(item)
                st.caption(item["quote"])

    st.subheader("导出报告")
    source_filename = extraction.get("file_name")
    download_markdown, download_json = st.columns(2)
    with download_markdown:
        st.download_button(
            "下载 Markdown 报告",
            data=report.encode("utf-8"),
            file_name=build_export_filename(source_filename, "report", "md"),
            mime="text/markdown; charset=utf-8",
            width="stretch",
        )
    with download_json:
        st.download_button(
            "下载 JSON 数据",
            data=json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=build_export_filename(source_filename, "analysis", "json"),
            mime="application/json",
            width="stretch",
        )

    with st.expander("高级信息与开发者数据", expanded=False):
        if extraction:
            st.write(
                f"文件：{extraction.get('file_name', '未知')}｜"
                f"读取：{analyzed_pages}/{total_pages} 页｜"
                f"字符数：{extraction.get('character_count', 0):,}｜"
                f"章节分块：{extraction.get('chunk_count', 0)}"
            )
        st.json(data)
