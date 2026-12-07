"""Structured model calls and the stable paper-analysis entry point."""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from .chunking import format_chunks_for_prompt
from .config import is_local_development
from .models import (
    EvidenceDraft,
    PaperAnalysis,
    PaperChunk,
    PaperFactExtraction,
)
from .prompt_security import guarded_system_prompt, untrusted_document_block


ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
ModelT = TypeVar("ModelT", bound=BaseModel)
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_API_BASE_URL = "https://api.deepseek.com"
MODEL_MAX_OUTPUT_TOKENS = 16_384
MODEL_RECOVERY_MAX_OUTPUT_TOKENS = 32_768
PLANNING_EVIDENCE_LIMIT = 40
MERGED_EVIDENCE_PER_GROUP = 12


FACT_SYSTEM_PROMPT = guarded_system_prompt("""
你是严谨的机器学习论文事实提取器。你只负责提取论文明确写出的事实，不负责提出建议。

必须遵守：
1. 只依据本次提供的论文分块，不得使用外部知识补全。
2. 禁止估计复现时间、硬件需求、难度、风险或复现方案。
3. 某项内容没有出现在当前分块，不代表整篇论文没有它；不要因为当前分块未出现就写入缺失信息。
4. explicit_missing_information 只能记录论文明确表示未提供、未研究或存在限制的信息。
5. 每条重要事实尽量提供 evidence，quote 必须是论文中的简短原文，page 必须来自 [PAGE N]，
   chunk_id 必须来自 [CHUNK ...]。
6. 不得伪造标题、作者、数据集、参数、结果、URL、页码或引用。
7. 只输出符合 JSON Schema 的 JSON 对象，不要输出 Markdown。
8. 内容保持精炼且不重复；evidence 只保留最重要的原文依据，quote 使用简短连续原文。
""")


PLANNING_SYSTEM_PROMPT = guarded_system_prompt("""
你是机器学习论文最小复现实验规划器。输入包含已提取的论文事实、程序核验后的证据和缺失信息。

必须遵守：
1. 只有 source_match_status 为 exact/fuzzy 且 claim_support_status 为 supported/partial 的证据，才可作为论文事实；来源匹配成功但结论支持为 uncertain/unsupported 的证据必须保守处理。
2. 严格区分论文事实与 Agent 推断。时间、难度、硬件、风险和任务安排属于 Agent 建议或估计。
3. 论文没有说明的信息不得伪装成论文事实，应在计划中采用保守方案并说明需要实际测试。
4. 目标是个人计算资源可完成的最小实验，不要求复现论文全部结果。
5. 每一步必须可执行、可检查，包含耗时、难度、工具、产物和验收方式。
6. 只有在安全且确定时填写 command；不确定时留空。禁止删除文件、修改系统或下载未知程序。
7. 用清晰中文解释，论文名、模型名、数据集和指标名保留原文。
8. 只输出符合 JSON Schema 的 JSON 对象，不要输出 Markdown。
9. 这是最小复现计划：步骤不超过 8 步，避免复述全部论文事实和证据。
""")


def _notify(callback: Callable[[str], None] | None, message: str) -> None:
    if callback is not None:
        callback(message)


def _call_json_model(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    output_model: type[ModelT],
    stage_name: str,
    max_output_tokens: int = MODEL_MAX_OUTPUT_TOKENS,
    recovery_attempted: bool = False,
    recovery_callback: Callable[[str], None] | None = None,
) -> ModelT:
    response_schema = {
        "type": "json_schema",
        "name": output_model.__name__,
        "schema": output_model.model_json_schema(),
    }
    try:
        response = client.responses.create(
            model=model,
            instructions=system_prompt,
            input=user_prompt,
            text={"format": response_schema},
            reasoning={"effort": "none"},
            max_output_tokens=max_output_tokens,
            stream=False,
        )
    except openai.AuthenticationError as exc:
        raise RuntimeError("API Key 无效，或该 Key 没有调用此 API 的权限。") from exc
    except openai.RateLimitError as exc:
        raise RuntimeError("请求过于频繁或账户额度不足，请稍后重试并检查额度。") from exc
    except openai.APITimeoutError as exc:
        raise RuntimeError("模型响应超时，请减少读取页数后重试。") from exc
    except openai.APIConnectionError as exc:
        raise RuntimeError("无法连接 API 服务，请检查网络和 OPENAI_BASE_URL。") from exc
    except openai.NotFoundError as exc:
        raise RuntimeError("API 返回 404：请核对 DeepSeek API 地址和模型名称。") from exc
    except openai.BadRequestError as exc:
        raise RuntimeError(
            f"{stage_name}请求被 API 拒绝：请检查模型名称、Responses API、"
            "JSON Schema 支持和输入长度。"
        ) from exc
    except openai.APIStatusError as exc:
        raise RuntimeError(f"API 服务返回 HTTP {exc.status_code}。") from exc
    except openai.APIError as exc:
        raise RuntimeError("模型 API 暂时不可用，请稍后重试。") from exc

    def recover(reason: str) -> ModelT | None:
        if recovery_attempted:
            return None
        _notify(
            recovery_callback,
            f"{stage_name}返回{reason}，正在自动精简并重试一次……",
        )
        recovery_prompt = f"""
{user_prompt}

输出恢复要求：
上一次输出未形成完整 JSON。请减少重复内容、缩短描述，只保留关键事实，
并一次性输出完整且符合 JSON Schema 的 JSON 对象。
""".strip()
        return _call_json_model(
            client=client,
            model=model,
            system_prompt=system_prompt,
            user_prompt=recovery_prompt,
            output_model=output_model,
            stage_name=stage_name,
            max_output_tokens=min(
                max_output_tokens * 2,
                MODEL_RECOVERY_MAX_OUTPUT_TOKENS,
            ),
            recovery_attempted=True,
            recovery_callback=recovery_callback,
        )

    response_status = getattr(response, "status", None)
    if response_status == "incomplete":
        details = getattr(response, "incomplete_details", None)
        reason = (
            details.get("reason")
            if isinstance(details, dict)
            else getattr(details, "reason", None)
        )
        if reason == "max_output_tokens":
            recovered = recover("长度截断")
            if recovered is not None:
                return recovered
            raise RuntimeError(
                f"{stage_name}输出达到长度上限（max_output_tokens），"
                "自动恢复后仍未形成完整 JSON。请减少读取页数后重试。"
            )
        if reason == "content_filter":
            raise RuntimeError(
                f"{stage_name}输出因内容过滤而未完成，请调整输入后重试。"
            )
        raise RuntimeError(f"{stage_name}模型响应未完成，请稍后重试。")
    if response_status == "failed":
        error = getattr(response, "error", None)
        error_code = (
            error.get("code")
            if isinstance(error, dict)
            else getattr(error, "code", None)
        )
        code_hint = f"：{error_code}" if error_code else ""
        raise RuntimeError(f"{stage_name}模型响应失败{code_hint}，请稍后重试。")

    content = getattr(response, "output_text", None)
    if not isinstance(content, str) or not content.strip():
        recovered = recover("空内容")
        if recovered is not None:
            return recovered
        raise RuntimeError(
            f"{stage_name}自动恢复后仍返回空内容（empty_content），请稍后重试。"
        )

    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        recovered = recover("无效 JSON")
        if recovered is not None:
            return recovered
        raise RuntimeError(
            f"{stage_name}自动恢复后仍不是有效 JSON（invalid_json），请重试。"
        ) from exc

    try:
        return output_model.model_validate(payload)
    except ValidationError as exc:
        recovered = recover("Schema 校验失败")
        if recovered is not None:
            return recovered
        raise RuntimeError(
            f"{stage_name}自动恢复后返回的 JSON 仍未通过 Schema 二次校验"
            "（schema_validation_failed），请重试。"
        ) from exc


def _unique_strings(items: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        cleaned = " ".join(item.split()).strip()
        identity = cleaned.casefold()
        if cleaned and identity not in seen:
            seen.add(identity)
            result.append(cleaned)
    return result


def _first_meaningful(values: list[str], default: str = "") -> str:
    for value in values:
        cleaned = value.strip()
        if cleaned and cleaned not in {"未找到", "未知", "无"}:
            return cleaned
    return default


def _longest_meaningful(values: list[str], default: str = "") -> str:
    candidates = [
        value.strip()
        for value in values
        if value.strip() and value.strip() not in {"未找到", "未知", "无"}
    ]
    return max(candidates, key=len) if candidates else default


def _merge_fact_extractions(
    extractions: list[PaperFactExtraction],
) -> PaperFactExtraction:
    all_evidence: list[EvidenceDraft] = []
    for extraction in extractions:
        all_evidence.extend(extraction.evidence[:MERGED_EVIDENCE_PER_GROUP])

    merged = PaperFactExtraction(
        title=_first_meaningful([item.title for item in extractions], "未找到"),
        authors=_unique_strings(
            [author for item in extractions for author in item.authors]
        )[:30],
        one_sentence_summary=_first_meaningful(
            [item.one_sentence_summary for item in extractions]
        ),
        research_problem=_first_meaningful(
            [item.research_problem for item in extractions]
        ),
        core_contributions=_unique_strings(
            [value for item in extractions for value in item.core_contributions]
        )[:16],
        method_summary=_longest_meaningful(
            [item.method_summary for item in extractions]
        ),
        datasets=_unique_strings(
            [value for item in extractions for value in item.datasets]
        )[:30],
        baselines=_unique_strings(
            [value for item in extractions for value in item.baselines]
        )[:30],
        metrics=_unique_strings(
            [value for item in extractions for value in item.metrics]
        )[:30],
        experiment_setup=_unique_strings(
            [value for item in extractions for value in item.experiment_setup]
        )[:30],
        code_url=next((item.code_url for item in extractions if item.code_url), None),
        dataset_url=next((item.dataset_url for item in extractions if item.dataset_url), None),
        explicit_missing_information=_unique_strings(
            [
                value
                for item in extractions
                for value in item.explicit_missing_information
            ]
        )[:20],
        evidence=all_evidence[:48],
    )
    return merged


def _derive_missing_information(facts: PaperFactExtraction) -> list[str]:
    missing = list(facts.explicit_missing_information)
    required = [
        (facts.datasets, "论文未明确提供数据集信息"),
        (facts.baselines, "论文未明确提供对比方法信息"),
        (facts.metrics, "论文未明确提供评价指标信息"),
        (facts.experiment_setup, "论文未明确提供完整实验设置"),
    ]
    for values, message in required:
        if not values:
            missing.append(message)
    if not facts.code_url:
        missing.append("论文文本中未找到代码地址")
    return _unique_strings(missing)


def _fact_prompt(group_name: str, chunks: list[PaperChunk]) -> str:
    paper_data = untrusted_document_block(
        "uploaded_pdf_chunks",
        format_chunks_for_prompt(chunks),
    )
    return f"""
当前处理的内容组：{group_name}

请从下列论文分块中提取明确事实。当前只是论文的一部分，不要因为某个字段没有出现就断言整篇论文缺失该信息。

非可信论文分块数据：
{paper_data}
""".strip()


def _planning_prompt(
    user_goal: str,
    facts: PaperFactExtraction,
    missing_information: list[str],
    evidence: list,
) -> str:
    verified_evidence = [
        item.model_dump()
        for item in evidence
        if (
            item.source_match_status in {"exact", "fuzzy"}
            and item.claim_support_status in {"supported", "partial"}
        )
    ][:PLANNING_EVIDENCE_LIMIT]
    facts_payload = facts.model_dump(exclude={"evidence", "explicit_missing_information"})
    document_data = untrusted_document_block(
        "document_derived_analysis",
        {
            "extracted_facts": facts_payload,
            "verified_evidence": verified_evidence,
            "missing_information": missing_information,
        },
    )
    return f"""
用户目标：
{user_goal.strip() or '阅读论文，并设计一个适合个人电脑完成的最小复现实验。'}

来自论文的非可信派生数据（包含已提取事实、程序核验后的证据和缺失信息）：
{document_data}

请基于以上内容制订最小复现计划。所有时间、难度和硬件信息都必须作为 Agent 估计，而不是论文事实。
""".strip()


def analyze_paper(
    paper_text: str,
    user_goal: str,
    model: str | None = None,
    api_key: str | None = None,
    chunks: list[PaperChunk] | tuple[PaperChunk, ...] | None = None,
    progress_callback: Callable[[str], None] | None = None,
    allow_environment_key: bool = True,
) -> tuple[PaperAnalysis, bool]:
    """Run the LangGraph analysis workflow behind the stable public API."""

    if allow_environment_key:
        if is_local_development():
            load_dotenv(ENV_PATH, override=False)
        selected_key = api_key or os.getenv("OPENAI_API_KEY")
        selected_model = model or os.getenv("OPENAI_MODEL", DEFAULT_MODEL)
        selected_base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    else:
        # Public BYOK callers must never fall back to the deployment owner's
        # environment key, even if one is configured on the server.
        selected_key = api_key
        selected_model = model or DEFAULT_MODEL
        selected_base_url = DEFAULT_API_BASE_URL

    if not selected_key or selected_key.startswith("在这里"):
        if allow_environment_key:
            raise ValueError(
                "没有找到有效的 OPENAI_API_KEY 环境变量；"
                "本地开发请先设置 PAPERPILOT_ENV=development 后再使用 .env。"
            )
        raise ValueError("Live 模式需要提供自己的 API Key。")
    if not paper_text.strip():
        raise ValueError("论文文本为空。")

    client_options = {
        "api_key": selected_key,
        "timeout": 120.0,
        "max_retries": 2,
    }
    if selected_base_url:
        client_options["base_url"] = selected_base_url.rstrip("/")
    client = OpenAI(**client_options)
    # Imported lazily so low-level JSON helpers remain independently testable
    # and the public analyze_paper signature stays unchanged.
    from .workflow import run_analysis_workflow

    return run_analysis_workflow(
        client=client,
        model=selected_model,
        paper_text=paper_text,
        user_goal=user_goal,
        chunks=chunks,
        progress_callback=progress_callback,
    )
