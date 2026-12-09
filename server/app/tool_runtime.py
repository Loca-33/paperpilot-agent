"""Bounded, typed tool outcomes and a per-run idempotent execution ledger."""

import asyncio
import hashlib
import json
import time

from research.prompt_security import untrusted_document_block
from .provider import BudgetExceeded, ModelRequestError, public_error
from .storage import encode, now, uid


class ToolRunner:
    WRITES = {"analyze_paper", "plan_experiment", "extract_experiment_results", "compare_papers", "save_research_note", "save_external_reference"}

    def __init__(self, store, gateway, emit, run_id=""):
        self.store, self.gateway, self.emit, self.run_id = store, gateway, emit, run_id
        self.results: list[dict] = []
        self.memo: dict[str, dict] = {}
        self.calls = 0
        self.write_lock = asyncio.Lock()

    async def run(self, name, title, action, arguments):
        # miiflow may issue a parallel batch. Child LLM budgets and writes must
        # stay serial so duplicate plans cannot race or consume each other's cap.
        if name in self.WRITES:
            async with self.write_lock:
                return await self._run(name, title, action, arguments)
        return await self._run(name, title, action, arguments)

    async def _run(self, name, title, action, arguments):
        operation_key = hashlib.sha256(encode([name, arguments]).encode()).hexdigest()
        if self.calls >= 12:
            return self.reject(name, "工具调用次数已达到上限，请总结已取得的资料。", "tool_budget_exceeded")
        self.calls += 1
        call_id = uid()
        pending = getattr(self.gateway, "pending_calls", [])
        for item in list(pending):
            if item["function"]["name"] == name:
                raw_args = json.loads(item["function"]["arguments"])
                if all(arguments.get(k) == v for k, v in raw_args.items()):
                    call_id = item["id"]; pending.remove(item); break
        started = time.monotonic()
        event = {"tool_call_id": call_id, "name": name, "title": title, "attempt": 1}
        self.emit("tool_start", event)
        if self.run_id:
            self.store.execute("INSERT OR IGNORE INTO tool_invocations VALUES (?,?,?,?,?,?,?,?,?)", (call_id, self.run_id, name, operation_key, "running", None, None, now(), None))
        result = None
        try:
            cached = self.memo.get(operation_key) if name in self.WRITES else None
            async with asyncio.timeout(260 if name in self.WRITES else 40):
                data = cached["data"] if cached else await action()
            empty = any(key in data and not data[key] for key in ("sources", "papers", "notes")) and not any(data.get(key) for key in ("sources", "papers", "notes", "artifact", "sections", "text"))
            status = "failed" if data.get("error") else "no_match" if empty else "partial" if data.get("quality_status") == "needs_review" or data.get("summary", {}).get("quality_status") == "needs_review" else "ok"
            result = {"status": status, "tool": name, "tool_call_id": call_id, "data": data, "error_code": "external_service_unavailable" if data.get("error") else None, "retryable": bool(data.get("error")), "cached": bool(cached)}
        except asyncio.CancelledError:
            result = {"status": "failed", "tool": name, "tool_call_id": call_id, "data": {}, "error_code": "cancelled", "message": "工具已停止。", "retryable": False}
            raise
        except (ModelRequestError, BudgetExceeded) as exc:
            result = {"status": "failed", "tool": name, "tool_call_id": call_id, "data": {}, "error_code": getattr(exc, "code", "model_request_failed"), "message": public_error(exc), "retryable": False}
            raise
        except (ValueError, TypeError, KeyError) as exc:
            # Application validation errors are deliberately short; do not echo
            # rejected raw arguments, which may contain document instructions.
            result = {"status": "failed", "tool": name, "tool_call_id": call_id, "data": {}, "error_code": "invalid_tool_arguments", "message": "工具参数或所选资料不符合要求，请核对工具说明、论文范围与字段。", "retryable": True}
        except TimeoutError:
            result = {"status": "failed", "tool": name, "tool_call_id": call_id, "data": {}, "error_code": "tool_timeout", "message": "工具等待超时，已完成的成果仍保留。", "retryable": name not in self.WRITES}
        except Exception:
            result = {"status": "failed", "tool": name, "tool_call_id": call_id, "data": {}, "error_code": "tool_execution_failed", "message": "工具未能完成，请查看任务记录或稍后重试。", "retryable": False}
        finally:
            if result:
                result["duration_ms"] = round((time.monotonic() - started) * 1000)
                self.results.append(result)
                state = "failed" if result["status"] == "failed" else "succeeded"
                self.emit("tool_" + state, {**event, "status": result["status"], "duration_ms": result["duration_ms"], "error_code": result.get("error_code"), "message": result.get("message", "")})
                self.emit("tool_end", {**event, "status": result["status"]})
                if self.run_id:
                    self.store.execute("UPDATE tool_invocations SET status=?,result=?,error_code=?,finished_at=? WHERE run_id=? AND id=?", (result["status"], encode(result), result.get("error_code"), now(), self.run_id, call_id))
        if name in self.WRITES and result["status"] in {"ok", "partial"}:
            self.memo[operation_key] = result
        return untrusted_document_block(name, result)

    def reject(self, name, message, code="invalid_tool_arguments", *, call_id=None):
        result = {"status": "failed", "tool": name, "tool_call_id": call_id or uid(), "data": {}, "message": message, "error_code": code, "retryable": False}
        self.results.append(result)
        if self.run_id:
            self.store.execute("INSERT OR IGNORE INTO tool_invocations VALUES (?,?,?,?,?,?,?,?,?)", (result["tool_call_id"], self.run_id, name, "rejected", "failed", encode(result), code, now(), now()))
        self.emit("tool_failed", {"name": name, "tool_call_id": result["tool_call_id"], "message": message, "error_code": code})
        return untrusted_document_block(name, result)
