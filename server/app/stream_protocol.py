"""Translate OpenAI argument deltas to the cumulative snapshots miiflow expects."""

from copy import deepcopy
import json


class StreamProtocolError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class ToolCallAccumulator:
    def __init__(self):
        self.calls: dict[int, dict] = {}

    def accept(self, deltas) -> list[dict]:
        changed = []
        for delta in deltas:
            raw = delta if isinstance(delta, dict) else delta.model_dump(exclude_none=True)
            index = raw.get("index")
            if not isinstance(index, int) or index < 0:
                matching = [key for key, call in self.calls.items() if raw.get("id") and call["id"] == raw["id"]]
                if matching:
                    index = matching[0]
                elif len(self.calls) <= 1:
                    index = next(iter(self.calls), 0)
                else:
                    raise StreamProtocolError("invalid_tool_arguments", "并行工具参数缺少可定位的调用编号。")
            if index >= 16:
                raise StreamProtocolError("invalid_tool_arguments", "单轮工具调用数量超过上限。")
            slot = self.calls.setdefault(index, {"index": index, "id": None, "type": "function", "function": {"name": "", "arguments": ""}})
            if raw.get("id"):
                if slot["id"] and slot["id"] != raw["id"]:
                    raise StreamProtocolError("invalid_tool_arguments", "流式工具调用编号发生冲突。")
                slot["id"] = raw["id"]
            function = raw.get("function") or {}
            name = function.get("name")
            if name:
                previous = slot["function"]["name"]
                slot["function"]["name"] = name if not previous or name.startswith(previous) else previous if name == previous else previous + name
            fragment = function.get("arguments")
            if fragment is not None:
                if not isinstance(fragment, str):
                    raise StreamProtocolError("invalid_tool_arguments", "工具参数分片格式无效。")
                slot["function"]["arguments"] += fragment
                if len(slot["function"]["arguments"]) > 64000:
                    raise StreamProtocolError("invalid_tool_arguments", "工具参数超过长度上限。")
            changed.append(deepcopy(slot))
        return changed

    def finalize(self) -> list[dict]:
        for slot in self.calls.values():
            if not slot["id"] or not slot["function"]["name"]:
                raise StreamProtocolError("invalid_tool_arguments", "工具调用缺少名称或调用编号。")
            arguments = slot["function"]["arguments"] or "{}"
            try:
                value = json.loads(arguments)
            except (ValueError, TypeError):
                raise StreamProtocolError("invalid_tool_arguments", "工具参数未形成合法 JSON；没有执行该工具。") from None
            if not isinstance(value, dict):
                raise StreamProtocolError("invalid_tool_arguments", "工具参数必须是 JSON 对象。")
            slot["function"]["arguments"] = arguments
        return deepcopy(list(self.calls.values()))
