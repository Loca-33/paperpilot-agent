"""Streamlit user interface for PaperPilot MVP."""

import json
import time

import streamlit as st

from paperpilot.analyzer import DEFAULT_MODEL, analyze_paper
from paperpilot.chunking import build_qa_chunks
from paperpilot.demo import build_demo_session_payload
from paperpilot.models import PaperChunk
from paperpilot.pdf_reader import extract_pdf_text
from paperpilot.qa import answer_paper_question
from paperpilot.report import analysis_to_markdown
from paperpilot.workspace_generator import build_reproduction_workspace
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

SECTION_LABELS = {
    "abstract": "摘要",
    "introduction": "引言",
    "related_work": "相关工作",
    "background": "背景与预备知识",
    "method": "方法",
    "dataset": "数据集",
    "experimental_setup": "实验设置",
    "implementation_details": "实现细节",
    "experiments": "实验",
    "results": "实验结果",
    "ablation": "消融实验",
    "discussion": "讨论与局限",
    "conclusion": "结论",
    "appendix": "附录",
    "references": "参考文献",
}

DEMO_MODE = "demo"
LIVE_MODE = "live"
MAX_LIVE_PAGES = 30
ANALYSIS_COOLDOWN_SECONDS = 20
QA_COOLDOWN_SECONDS = 8
_RESULT_STATE_KEYS = (
    "analysis",
    "analysis_mode",
    "was_trimmed",
    "report",
    "paper_text",
    "paper_chunks",
    "paper_qa_chunks",
    "paper_qa_history",
    "extraction_summary",
    "result_tab",
)
_QA_WIDGET_KEYS = (
    "paper_qa_question",
    "paper_qa_section",
    "paper_qa_top_k",
)


def _clear_analysis_state() -> None:
    """Clear paper-derived state before switching between demo and live data."""

    for key in list(st.session_state):
        if key.startswith("repro_done_"):
            del st.session_state[key]
    for key in (*_RESULT_STATE_KEYS, *_QA_WIDGET_KEYS):
        st.session_state.pop(key, None)


def _load_demo_result() -> None:
    """Load local pre-generated data; this function never calls a model API."""

    _clear_analysis_state()
    st.session_state.update(build_demo_session_payload())
    st.session_state["result_tab"] = "论文概览"


def _store_live_result(
    analysis,
    was_trimmed: bool,
    paper_text: str,
    analysis_chunks: list[PaperChunk] | tuple[PaperChunk, ...],
    qa_chunks: list[PaperChunk],
    extraction_summary: dict[str, int | str],
) -> None:
    """Store only paper-derived output, never the Live Mode API key."""

    _clear_analysis_state()
    st.session_state["result_tab"] = "论文概览"
    st.session_state["analysis"] = analysis.model_dump()
    st.session_state["analysis_mode"] = LIVE_MODE
    st.session_state["was_trimmed"] = was_trimmed
    st.session_state["report"] = analysis_to_markdown(analysis, was_trimmed)
    st.session_state["paper_text"] = paper_text
    st.session_state["paper_chunks"] = [
        chunk.model_dump() for chunk in analysis_chunks
    ]
    st.session_state["paper_qa_chunks"] = [
        chunk.model_dump() for chunk in qa_chunks
    ]
    st.session_state["paper_qa_history"] = []
    st.session_state["extraction_summary"] = extraction_summary


def _remaining_cooldown(state_key: str, seconds: int) -> int:
    last_request = st.session_state.get(state_key)
    if not isinstance(last_request, (int, float)):
        return 0
    return max(0, int(seconds - (time.monotonic() - last_request) + 0.999))


def _clear_live_key() -> None:
    st.session_state.pop("live_api_key", None)


render_hero()
render_workflow_steps()

live_api_key = ""
with st.sidebar:
    st.header("运行模式")
    mode = st.radio(
        "选择运行模式",
        options=[DEMO_MODE, LIVE_MODE],
        format_func=lambda value: (
            "Demo 模式（无需 API Key）"
            if value == DEMO_MODE
            else "Live 模式（使用自己的 API Key）"
        ),
        key="paperpilot_mode",
    )
    previous_mode = st.session_state.get("_previous_paperpilot_mode")
    if previous_mode is not None and previous_mode != mode:
        _clear_analysis_state()
        st.session_state.pop("live_pdf_upload", None)
        st.session_state.pop("live_goal", None)
        st.session_state.pop("live_custom_goal", None)
        st.session_state.pop("live_max_pages", None)
        if mode == DEMO_MODE:
            _clear_live_key()
            st.session_state.pop("live_last_analysis_at", None)
            st.session_state.pop("live_last_qa_at", None)
    st.session_state["_previous_paperpilot_mode"] = mode

    if mode == DEMO_MODE:
        st.success("Demo 使用内置样例和预生成结果，不调用任何模型 API。")
        st.caption("样例论文为产品演示数据，不代表真实发表论文。")
        if st.button("重新加载内置 Sample Paper", width="stretch"):
            _load_demo_result()
    else:
        st.warning("Live 模式只使用你在当前会话提供的 DeepSeek API Key。")
        live_api_key = st.text_input(
            "你的 DeepSeek API Key",
            type="password",
            key="live_api_key",
            help="仅保存在当前 Streamlit 会话内存中；不会写入 .env、报告或下载文件。",
        ).strip()
        st.button(
            "清除此会话的 API Key",
            on_click=_clear_live_key,
            width="stretch",
        )
        max_pages = st.slider(
            "最多读取页数",
            min_value=5,
            max_value=MAX_LIVE_PAGES,
            value=20,
            step=5,
            key="live_max_pages",
            help="公开 Live 模式最多读取 30 页，以控制单次资源消耗。",
        )
        st.caption(f"模型：{DEFAULT_MODEL}｜API：https://api.deepseek.com")

    st.info("PaperPilot 只生成阅读与复现计划，不会自动执行论文代码。")

if mode == DEMO_MODE and "analysis" not in st.session_state:
    _load_demo_result()

if mode == LIVE_MODE:
    live_api_key = st.session_state.get("live_api_key", "").strip()
    st.subheader("第 1 步：上传论文")
    uploaded_file = st.file_uploader(
        "选择论文 PDF",
        type=["pdf"],
        key="live_pdf_upload",
        help="公开 Live 模式最多读取 30 页；扫描版暂不支持。",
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
        key="live_goal",
    )
    if selected_goal == "自定义目标":
        user_goal = st.text_area(
            "你希望复现什么？",
            placeholder="例如：重点分析消融实验，并设计一个只使用 CPU 的最小复现方案。",
            height=110,
            key="live_custom_goal",
        )
    else:
        user_goal = GOAL_PRESETS[selected_goal]
        st.info(user_goal)

    analysis_wait_seconds = _remaining_cooldown(
        "live_last_analysis_at",
        ANALYSIS_COOLDOWN_SECONDS,
    )
    st.subheader("第 3 步：生成报告")
    analyze_clicked = st.button(
        "开始分析论文",
        type="primary",
        width="stretch",
        disabled=(
            uploaded_file is None
            or not live_api_key
            or analysis_wait_seconds > 0
        ),
    )
    if not live_api_key:
        st.caption("输入自己的 DeepSeek API Key 后才可开始 Live 分析。")
    elif analysis_wait_seconds:
        st.caption(f"为保护服务资源，请在 {analysis_wait_seconds} 秒后再次发起分析。")
    elif uploaded_file is None:
        st.caption("上传 PDF 后即可开始分析。")

    if analyze_clicked:
        # Keep the guard in code as well as in the disabled UI state.
        if uploaded_file is None or not live_api_key:
            st.error("Live 模式需要同时提供 PDF 和自己的 API Key。")
        elif _remaining_cooldown(
            "live_last_analysis_at",
            ANALYSIS_COOLDOWN_SECONDS,
        ):
            st.warning("请稍后再试，以保护公共演示资源。")
        else:
            st.session_state["live_last_analysis_at"] = time.monotonic()
            try:
                with st.status("正在读取论文……", expanded=True) as status:
                    extracted = extract_pdf_text(
                        uploaded_file.getvalue(),
                        max_pages=max_pages,
                    )
                    qa_index_chunks = build_qa_chunks(extracted.text)
                    st.write(
                        f"已读取 {extracted.analyzed_pages}/{extracted.total_pages} 页，"
                        f"提取 {extracted.character_count:,} 个字符，"
                        f"识别 {len(extracted.chunks)} 个分析分块和 "
                        f"{len(qa_index_chunks)} 个问答分块。"
                    )

                    def update_pipeline_status(message: str) -> None:
                        status.update(label=message)
                        st.write(message)

                    analysis, was_trimmed = analyze_paper(
                        paper_text=extracted.text,
                        user_goal=user_goal,
                        model=DEFAULT_MODEL,
                        api_key=live_api_key,
                        chunks=extracted.chunks,
                        progress_callback=update_pipeline_status,
                        allow_environment_key=False,
                    )
                    _store_live_result(
                        analysis,
                        was_trimmed,
                        extracted.text,
                        extracted.chunks,
                        qa_index_chunks,
                        {
                            "analyzed_pages": extracted.analyzed_pages,
                            "total_pages": extracted.total_pages,
                            "character_count": extracted.character_count,
                            "chunk_count": len(extracted.chunks),
                            "file_name": uploaded_file.name,
                        },
                    )
                    status.update(label="分析完成", state="complete", expanded=False)
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
            except Exception:
                st.error("出现未预期错误，请查看终端日志并确认依赖安装完整。")
                raise
else:
    st.subheader("Demo 模式：内置 Sample Paper")
    st.info(
        "页面展示的是本地预生成的分析结果、证据和复现计划。"
        "Demo 不接受上传、不会调用模型，也不会消耗部署方 API 额度。"
    )

if "analysis" in st.session_state:
    st.divider()
    data = st.session_state["analysis"]
    report = st.session_state["report"]
    extraction = st.session_state.get("extraction_summary", {})
    source_filename = extraction.get("file_name")
    analyzed_pages = extraction.get("analyzed_pages", 0)
    total_pages = extraction.get("total_pages", analyzed_pages)

    st.header("分析结果")
    if st.session_state.get("analysis_mode") == DEMO_MODE:
        st.caption("当前展示内置 Sample Paper 的预生成结果；未调用 API。")
    render_result_header(data, analyzed_pages, total_pages)

    if st.session_state.get("was_trimmed"):
        st.warning(
            "部分章节分块超过本次分析预算，系统已优先保留论文概览、方法和实验相关内容。"
        )

    tab_summary, tab_experiment, tab_plan, tab_evidence, tab_qa = st.tabs(
        ["论文概览", "实验信息", "复现计划", "论文证据", "论文问答"],
        default="论文概览",
        key="result_tab",
        on_change="rerun",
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

        st.subheader("创建最小复现工程")
        st.caption(
            "根据当前分析结果生成可审查的工程骨架，不调用 API、不安装依赖、"
            "不运行论文代码。模型建议命令只作为 JSON 数据保存。"
        )
        reproduction_workspace = build_reproduction_workspace(
            data,
            source_filename,
        )
        st.download_button(
            "创建并下载最小复现工程（ZIP）",
            data=reproduction_workspace,
            file_name=build_export_filename(
                source_filename,
                "reproduction_workspace",
                "zip",
            ),
            mime="application/zip",
            width="stretch",
        )
        st.warning(
            "下载内容是待完善的源码模板。请先核对配置、依赖、外部链接和所有命令，"
            "补齐数据与模型适配器后再手动运行。"
        )

    with tab_evidence:
        render_evidence_chart(data["evidence"])
        st.subheader("证据详情")
        for item in sort_evidence_by_page(data["evidence"]):
            with st.container(border=True):
                st.markdown(f"**第 {item['page']} 页 · {item['claim']}**")
                render_evidence_metadata(item)
                st.caption(item["quote"])

    with tab_qa:
        if mode == DEMO_MODE:
            st.info(
                "Demo 模式仅展示预生成分析结果，已关闭自由问答，"
                "因此不会调用模型或消耗部署方 API。切换到 Live 模式并提供自己的 API Key 后可提问。"
            )
        else:
            st.info(
                "首次分析使用 LangGraph 多节点工作流；本页单独使用细粒度问答分块、"
                "BM25、多语言语义匹配、问题意图和 Top-K 混合检索。"
                "低置信度检索会在调用模型前被拒答。"
            )
        stored_paper_text = st.session_state.get("paper_text", "")
        stored_chunk_data = st.session_state.get("paper_qa_chunks") or []
        if not stored_chunk_data and stored_paper_text:
            rebuilt_qa_chunks = build_qa_chunks(stored_paper_text)
            stored_chunk_data = [
                chunk.model_dump() for chunk in rebuilt_qa_chunks
            ]
            st.session_state["paper_qa_chunks"] = stored_chunk_data
        if not stored_chunk_data or not stored_paper_text:
            st.warning("当前结果缺少问答索引，请重新分析论文后使用此功能。")
        else:
            qa_chunks = [
                PaperChunk.model_validate(item) for item in stored_chunk_data
            ]
            detected_sections = sorted(
                {chunk.section for chunk in qa_chunks if chunk.section}
            )
            qa_wait_seconds = (
                _remaining_cooldown("live_last_qa_at", QA_COOLDOWN_SECONDS)
                if mode == LIVE_MODE
                else 0
            )
            with st.form("paper_qa_form", clear_on_submit=False):
                qa_question = st.text_input(
                    "向论文提问",
                    placeholder=(
                        "例如：作者为什么选择这个 loss？"
                        "Table 3 说明什么？学习率是多少？"
                    ),
                    key="paper_qa_question",
                    disabled=mode == DEMO_MODE,
                )
                section_column, top_k_column = st.columns([1.4, 0.6])
                with section_column:
                    selected_section = st.selectbox(
                        "检索章节",
                        options=["__all__", *detected_sections],
                        format_func=lambda value: (
                            "自动匹配全部章节"
                            if value == "__all__"
                            else SECTION_LABELS.get(value, value)
                        ),
                        key="paper_qa_section",
                        disabled=mode == DEMO_MODE,
                    )
                with top_k_column:
                    selected_top_k = st.select_slider(
                        "检索分块数",
                        options=[3, 5, 8],
                        value=5,
                        key="paper_qa_top_k",
                        disabled=mode == DEMO_MODE,
                    )
                ask_clicked = st.form_submit_button(
                    "检索并回答",
                    type="primary",
                    width="stretch",
                    disabled=(
                        mode == DEMO_MODE
                        or not live_api_key
                        or qa_wait_seconds > 0
                    ),
                )

            if mode == LIVE_MODE and qa_wait_seconds:
                st.caption(f"为保护服务资源，请在 {qa_wait_seconds} 秒后再次提问。")

            if (
                ask_clicked
                and mode == LIVE_MODE
                and live_api_key
                and _remaining_cooldown("live_last_qa_at", QA_COOLDOWN_SECONDS) == 0
            ):
                st.session_state["live_last_qa_at"] = time.monotonic()
                qa_status = st.status("正在准备论文问答……", expanded=True)
                try:
                    def update_qa_status(message: str) -> None:
                        qa_status.update(label=message)
                        with qa_status:
                            st.write(message)

                    qa_result = answer_paper_question(
                        question=qa_question,
                        paper_text=stored_paper_text,
                        chunks=qa_chunks,
                        model=DEFAULT_MODEL,
                        api_key=live_api_key,
                        section=(
                            None
                            if selected_section == "__all__"
                            else selected_section
                        ),
                        top_k=selected_top_k,
                        analysis_context=data,
                        progress_callback=update_qa_status,
                        allow_environment_key=False,
                    )
                    st.session_state.setdefault("paper_qa_history", []).append(
                        {
                            "question": qa_question.strip(),
                            "result": qa_result.model_dump(),
                        }
                    )
                    qa_status.update(
                        label="回答完成",
                        state="complete",
                        expanded=False,
                    )
                except (ValueError, RuntimeError) as exc:
                    qa_status.update(
                        label="回答失败",
                        state="error",
                        expanded=True,
                    )
                    st.error(str(exc))
                except Exception:
                    qa_status.update(
                        label="回答失败",
                        state="error",
                        expanded=True,
                    )
                    st.error("论文问答出现未预期错误，请查看终端日志。")
                    raise

            qa_history = st.session_state.get("paper_qa_history") or []
            if not qa_history:
                st.caption("尚未提问。回答只依据检索到的论文分块。")
            for history_item in qa_history:
                result = history_item["result"]
                with st.container(border=True):
                    st.markdown(f"**问题：{history_item['question']}**")
                    st.write(result["answer"])
                    retrieval_confidence = result.get("retrieval_confidence")
                    if retrieval_confidence:
                        confidence_labels = {
                            "high": "高",
                            "medium": "中",
                            "low": "低",
                        }
                        st.caption(
                            "检索置信度："
                            f"{confidence_labels.get(retrieval_confidence, '未评估')}｜"
                            f"{result.get('retrieval_confidence_reason') or '未提供判断说明'}"
                        )
                        confidence_signals = result.get(
                            "retrieval_confidence_signals"
                        ) or []
                        if confidence_signals:
                            st.caption(
                                "检索依据：" + "、".join(confidence_signals)
                            )
                    if result.get("retrieval_notice"):
                        st.caption(result["retrieval_notice"])
                    if result.get("question_intents"):
                        st.caption(
                            "识别的问题意图："
                            + "、".join(result["question_intents"])
                        )
                    support_status = result.get("support_status")
                    support_labels = {
                        "supported": "高",
                        "partially_supported": "中",
                        "needs_review": "待复核",
                        "insufficient": "不足",
                    }
                    claims = result.get("claims") or []
                    if claims:
                        evidence_items = result.get("evidence") or []
                        source_counts = {
                            "exact": sum(
                                item.get("source_match_status") == "exact"
                                for item in evidence_items
                            ),
                            "fuzzy": sum(
                                item.get("source_match_status") == "fuzzy"
                                for item in evidence_items
                            ),
                            "not_found": sum(
                                item.get("source_match_status") == "not_found"
                                for item in evidence_items
                            ),
                        }
                        semantic_counts = {
                            status: sum(
                                item.get("claim_support_status") == status
                                for item in evidence_items
                            )
                            for status in (
                                "supported",
                                "partial",
                                "unsupported",
                                "uncertain",
                            )
                        }
                        coverage = float(result.get("evidence_coverage") or 0.0)
                        st.info(
                            f"回答可信度：{support_labels.get(support_status, '待复核')}｜"
                            f"Claim Coverage：{result.get('supported_claims', 0)} / "
                            f"{result.get('total_claims', len(claims))} "
                            f"（{coverage:.0%}）｜"
                            f"Source Match：{source_counts['exact']} exact、"
                            f"{source_counts['fuzzy']} fuzzy、"
                            f"{source_counts['not_found']} not_found｜"
                            f"Semantic Support：{semantic_counts['supported']} supported、"
                            f"{semantic_counts['partial']} partial、"
                            f"{semantic_counts['unsupported']} unsupported、"
                            f"{semantic_counts['uncertain']} uncertain"
                        )
                        evidence_by_id = {
                            item.get("id"): item for item in evidence_items
                        }
                        with st.expander("Claim 级核验", expanded=False):
                            for claim in claims:
                                claim_status_labels = {
                                    "supported": "✓ 支持",
                                    "partial": "△ 部分支持",
                                    "unsupported": "✕ 不支持",
                                    "uncertain": "? 待复核",
                                }
                                st.write(
                                    f"{claim.get('claim_id', 'Claim')}："
                                    f"{claim.get('text', '')}"
                                )
                                st.caption(
                                    f"状态：{claim_status_labels.get(claim.get('claim_support_status'), '未知')}｜"
                                    f"证据：{', '.join(claim.get('evidence_ids') or []) or '无'}"
                                )
                                if claim.get("claim_support_reason"):
                                    st.caption(claim["claim_support_reason"])
                                linked_evidence = [
                                    evidence_by_id[evidence_id]
                                    for evidence_id in claim.get("evidence_ids") or []
                                    if evidence_id in evidence_by_id
                                ]
                                for item in sort_evidence_by_page(linked_evidence):
                                    st.caption(
                                        f"第 {item['page']} 页：{item['quote']}"
                                    )
                    if support_status == "supported":
                        st.success(
                            "引用已在原文中找到，且当前回答所用结论通过语义支持核验。"
                        )
                    elif support_status == "partially_supported":
                        st.warning(
                            "部分 Claim 获得原文支持，但回答仍包含未充分支持的 Claim，"
                            "请按 Claim 级核验结果复核。"
                        )
                    elif support_status == "needs_review":
                        st.warning(
                            "已找到相关论文分块，但来源匹配或结论支持未全部通过，"
                            "请展开证据查看两阶段核验结果。"
                        )
                    else:
                        st.warning("当前检索范围内没有足够证据回答该问题。")

                    retrieved_chunks = result.get("retrieved_chunks") or []
                    with st.expander("检索到的分块", expanded=False):
                        if not retrieved_chunks:
                            st.info("没有检索到候选分块。")
                        for reference in retrieved_chunks:
                            page_range = (
                                str(reference["page_start"])
                                if reference["page_start"] == reference["page_end"]
                                else (
                                    f"{reference['page_start']}-"
                                    f"{reference['page_end']}"
                                )
                            )
                            section_name = SECTION_LABELS.get(
                                reference.get("section"),
                                reference.get("section") or "首页/前置信息",
                            )
                            reasons = "、".join(
                                reference.get("retrieval_reasons") or []
                            )
                            confidence_hint = (
                                "｜低相关度候选"
                                if reference.get("low_confidence")
                                else ""
                            )
                            exact_phrase_hint = (
                                "｜完整短语命中"
                                if reference.get("exact_phrase_match")
                                else ""
                            )
                            section_hint = (
                                "｜意图相关章节"
                                if reference.get("section_relevant")
                                else ""
                            )
                            st.markdown(
                                f"- **{reference['chunk_id']}**｜"
                                f"第 {page_range} 页｜{section_name}｜"
                                f"综合相关度 {reference['score']:.3f}｜"
                                f"{reasons or '候选兜底'}{exact_phrase_hint}"
                                f"{section_hint}{confidence_hint}"
                            )

                    with st.expander("回答证据", expanded=False):
                        answer_evidence = result.get("evidence") or []
                        if not answer_evidence:
                            st.info("模型没有返回可核验的原文引用。")
                        for item in sort_evidence_by_page(answer_evidence):
                            st.markdown(
                                f"**第 {item['page']} 页 · {item['claim']}**"
                            )
                            render_evidence_metadata(item)
                            st.caption(item["quote"])

    st.subheader("导出报告")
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
