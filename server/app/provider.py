"""Official DeepSeek transport plus a real miiflow ModelClient adapter.

No environment-key discovery, no provider-native tools, no reasoning output.
The same per-run gateway accounts for chat, analysis, repair and verification.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from contextlib import contextmanager

import httpx
import openai
from miiflow_agent import Message
from miiflow_agent.core.client import ChatResponse, ModelClient
from miiflow_agent.core.metrics import TokenCount
from miiflow_agent.core.streaming import StreamChunk
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from .config import DEEPSEEK_BASE_URL
from .stream_protocol import StreamProtocolError, ToolCallAccumulator


class BudgetExceeded(RuntimeError):
    pass


class OperationBudgetExceeded(BudgetExceeded):
    """A child workflow exhausted its allowance; outer summarization may continue."""


class ModelRequestError(RuntimeError):
    """Only application-authored, redacted messages may enter this exception."""

    def __init__(self, message, code="model_request_failed"):
        super().__init__(message)
        self.code = code


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    reported_calls: int = 0


def public_error(error: Exception) -> str:
    if isinstance(error, ModelRequestError):
        return str(error)
    if isinstance(error, BudgetExceeded):
        return "本次任务已达到调用或内容预算，请缩小问题范围后重试。"
    if isinstance(error, openai.AuthenticationError):
        return "DeepSeek API Key 无效或已失效，请在设置中重新填写。"
    if isinstance(error, openai.RateLimitError):
        return "DeepSeek 请求受限或账户额度不足，请稍后重试并检查账户。"
    if isinstance(error, (openai.APITimeoutError, asyncio.TimeoutError)):
        return "本次任务等待超时，请减少所选论文或缩小分析范围后重试。"
    if isinstance(error, openai.APIConnectionError):
        return "无法连接官方 DeepSeek 服务，请检查网络。"
    if isinstance(error, openai.BadRequestError):
        return "DeepSeek 拒绝了请求，请核对模型 ID 及其工具调用、JSON 和关闭思考能力。"
    if isinstance(error, openai.NotFoundError):
        return "DeepSeek 找不到所选模型，请在设置中填写账户可用的模型 ID。"
    if isinstance(error, ValueError):
        return "模型返回的内容不完整或未通过格式校验，请重试或缩小任务。"
    return "本次任务未完成。请检查网络和模型配置，或缩小问题范围后重试。"


class DeepSeekGateway:
    def __init__(self, api_key: str, model: str):
        if not api_key.strip():
            raise ValueError("必须显式提供本次会话的 API Key。")
        self.model = model
        self.api = AsyncOpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL, max_retries=0, timeout=httpx.Timeout(100, connect=15))
        self.usage = Usage()
        self.failure: Exception | None = None

    def reserve(self, messages: list[dict], tools: list | None = None):
        if self.failure is not None:
            raise self.failure
        if any(self.usage.calls >= end for end in getattr(self, "operation_budgets", [])):
            raise OperationBudgetExceeded()
        if self.usage.calls >= 16 or self.usage.input_tokens + self.usage.output_tokens > 200_000:
            self.failure = BudgetExceeded()
            raise self.failure
        if len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(tools or [])) > 220_000:
            self.failure = BudgetExceeded()
            raise self.failure
        self.usage.calls += 1

    @contextmanager
    def operation_budget(self, calls=8):
        # Keep two requests available for the outer answer and its review.
        limits = getattr(self, "operation_budgets", None)
        if limits is None:
            self.operation_budgets = limits = []
        limits.append(min(self.usage.calls + calls, 14))
        try:
            yield
        finally:
            limits.pop()

    def record_usage(self, value) -> TokenCount:
        if value is None:
            return TokenCount()
        prompt = int(getattr(value, "prompt_tokens", 0) or 0)
        completion = int(getattr(value, "completion_tokens", 0) or 0)
        self.usage.input_tokens += prompt
        self.usage.output_tokens += completion
        self.usage.reported_calls += 1
        return TokenCount(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion)

    def parameters(self, messages: list[dict], max_tokens: int, tools=None, json_mode=False) -> dict:
        params = {
            "model": self.model, "messages": messages,
            "max_tokens": min(max_tokens, 8192 if self.model == "deepseek-chat" else 16384),
            "extra_body": {"thinking": {"type": "disabled"}},
        }
        if tools:
            params["tools"] = tools
        if json_mode:
            params["response_format"] = {"type": "json_object"}
        return params

    async def complete(self, messages: list[dict], max_tokens=8192, tools=None, json_mode=False):
        self.reserve(messages, tools)
        try:
            response = await self.api.chat.completions.create(**self.parameters(messages, max_tokens, tools, json_mode), stream=False)
        except openai.APIError as exc:
            self.failure = ModelRequestError(public_error(exc))
            raise self.failure from None
        self.record_usage(response.usage)
        return response

    async def stream(self, messages: list[dict], max_tokens=8192, tools=None):
        self.reserve(messages, tools)
        try:
            stream = await self.api.chat.completions.create(**self.parameters(messages, max_tokens, tools), stream=True, stream_options={"include_usage": True})
        except openai.APIError as exc:
            self.failure = ModelRequestError(public_error(exc))
            raise self.failure from None
        try:
            async for part in stream:
                if part.usage:
                    self.record_usage(part.usage)
                yield part
        except openai.APIError as exc:
            self.failure = ModelRequestError(public_error(exc))
            raise self.failure from None
        finally:
            await stream.close()

    async def structured(self, output_model: type[BaseModel], system: str, prompt: str, max_tokens=16384):
        messages = [
            {"role": "system", "content": system + "\n只输出完整 JSON 对象。JSON Schema：\n" + json.dumps(output_model.model_json_schema(), ensure_ascii=False)},
            {"role": "user", "content": prompt},
        ]
        for attempt in range(2):
            response = await self.complete(messages, max_tokens=max_tokens, json_mode=True)
            choice = response.choices[0]
            try:
                if choice.finish_reason == "length":
                    raise ValueError("JSON truncated")
                return output_model.model_validate_json(choice.message.content or "")
            except (ValueError, ValidationError):
                if attempt:
                    raise ValueError("structured_output_incomplete") from None
                # Do not resend the invalid/possibly huge JSON into the prompt.
                messages.append({"role": "user", "content": "上次 JSON 未完整通过校验。请减少重复、缩短描述和原文引用，按 Schema 输出完整 JSON；不要添加额外字段。"})
        raise ValueError("structured_output_incomplete")

    async def close(self):
        await self.api.close()


def wire_messages(messages: list[Message]) -> list[dict]:
    result = []
    for message in messages:
        content = message.content
        if not isinstance(content, str):
            content = "\n".join(getattr(block, "text", "") for block in content)
        item = {"role": message.role.value, "content": content}
        if message.tool_call_id:
            item["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            calls = []
            for call in message.tool_calls:
                raw = call if isinstance(call, dict) else call.model_dump(exclude_none=True)
                function = dict(raw.get("function", {}))
                arguments = function.get("arguments", "{}")
                function["arguments"] = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
                calls.append({"id": raw["id"], "type": "function", "function": function})
            item["tool_calls"] = calls
        result.append(item)
    return result


class DeepSeekModelClient(ModelClient):
    """miiflow drives the loop; this class only translates the model protocol."""

    def __init__(self, gateway: DeepSeekGateway):
        super().__init__(model=gateway.model, timeout=100, max_retries=0)
        self.gateway = gateway
        # Select OpenAI function-tool syntax; no OpenAI model catalog is used.
        self.provider_name = "openai"

    def supports_vision(self):
        return False

    def _supports_native_mcp(self):
        return False

    def convert_schema_to_provider_format(self, schema: dict) -> dict:
        return {"type": "function", "function": {key: schema[key] for key in ("name", "description", "parameters")}}

    async def achat(self, messages, temperature=.7, max_tokens=None, tools=None, **kwargs):
        response = await self.gateway.complete(wire_messages(messages), max_tokens or 8192, tools)
        choice = response.choices[0]
        calls = [call.model_dump(exclude_none=True) for call in (choice.message.tool_calls or [])]
        raw_usage = response.usage
        usage = TokenCount(prompt_tokens=raw_usage.prompt_tokens if raw_usage else 0, completion_tokens=raw_usage.completion_tokens if raw_usage else 0, total_tokens=raw_usage.total_tokens if raw_usage else 0)
        return ChatResponse(Message.assistant(choice.message.content or "", tool_calls=calls or None), usage, self.model, "deepseek", finish_reason=choice.finish_reason)

    async def astream_chat(self, messages, temperature=.7, max_tokens=None, tools=None, **kwargs) -> AsyncIterator[StreamChunk]:
        if self.gateway.failure is not None:
            raise self.gateway.failure
        accumulated = ""
        self.gateway.last_stream_text = ""
        calls = ToolCallAccumulator()
        ended = False
        announced = set()
        upstream = self.gateway.stream(wire_messages(messages), max_tokens or 8192, tools)
        try:
            async for part in upstream:
                usage = None
                if part.usage:
                    usage = TokenCount(prompt_tokens=part.usage.prompt_tokens, completion_tokens=part.usage.completion_tokens, total_tokens=part.usage.total_tokens)
                if not part.choices:
                    if usage:
                        yield StreamChunk(content=accumulated, delta="", usage=usage)
                    continue
                choice = part.choices[0]
                if ended:
                    raise StreamProtocolError("incomplete_stream", "生成结束后收到额外内容，本轮结果需要核对。")
                if choice.finish_reason == "length":
                    raise StreamProtocolError("output_truncated", "回答达到输出上限，尚未完整生成。请缩小问题范围或分步提问。")
                snapshots = calls.accept(choice.delta.tool_calls or [])
                for call in snapshots:
                    name = call["function"]["name"]
                    if name and call["index"] not in announced:
                        announced.add(call["index"])
                        callback = getattr(self.gateway, "protocol_event", None)
                        if callback:
                            callback("tool_preparing", {"name": name, "tool_call_id": call["id"], "title": "正在准备工具参数"})
                if choice.finish_reason:
                    if choice.finish_reason not in {"stop", "tool_calls"}:
                        raise StreamProtocolError("incomplete_stream", "模型没有正常结束本次生成。")
                    ended = True
                    if calls.calls:
                        snapshots = calls.finalize()
                        self.gateway.pending_calls = snapshots.copy()
                        validate = getattr(self.gateway, 'validate_tool_call', None)
                        if validate:
                            for call in snapshots:
                                validate(call)
                text = choice.delta.content or ""
                accumulated += text
                self.gateway.last_stream_text = accumulated[-60000:]
                yield StreamChunk(content=accumulated, delta=text, finish_reason=choice.finish_reason, tool_calls=snapshots or None, usage=usage)
            if not ended:
                raise StreamProtocolError("incomplete_stream", "模型连接在生成完成前中断，已保留未完成草稿。")
        except StreamProtocolError as exc:
            self.gateway.failure = ModelRequestError(str(exc), code=exc.code)
            callback = getattr(self.gateway, "protocol_event", None)
            if callback:
                callback("tool_failed", {"error_code": exc.code, "message": str(exc), "retryable": exc.code == "incomplete_stream"})
            raise self.gateway.failure from None
        finally:
            await upstream.aclose()

