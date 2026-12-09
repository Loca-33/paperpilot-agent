"""Offline integration tests: real miiflow loop, mocked DeepSeek wire protocol."""

import asyncio
import json
import re
import time
from io import BytesIO
from zipfile import ZipFile

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from server.app import library
from server.app.config import COOKIE_NAME, SAVED_CREDENTIAL_COOKIE_SECONDS
from server.app.main import create_app
from server.app.provider import DeepSeekGateway, Usage


HEADERS = {"X-PaperPilot-Client": "web"}


def pdf_bytes(title="A Study of Retrieval", dataset="Dataset A"):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((60, 70), f"{title}\n1. Introduction\nThis paper studies retrieval and evidence.\n2. Experiments\nThe training dataset is {dataset}.\nThe evaluation metric is Accuracy.\nThe baseline is keyword retrieval.\nWe train for ten epochs with a fixed random seed.")
    document.set_metadata({"title": title})
    value = document.tobytes()
    document.close()
    return value


def data_payload(message: str):
    match = re.search(r'<untrusted_document_data encoding="json">\n(.*?)\n</untrusted_document_data>', message, re.S)
    return json.loads(match.group(1))["data"] if match else None


class ModelFixture:
    def __init__(self):
        self.requests = []
        self.delay = False
        self.failure_status = None
        self.support = "supported"
        self.finish_reason = "stop"
        self.keys = []
        self.transport = httpx.MockTransport(self.handle)

    def gateway(self, key, model):
        value = DeepSeekGateway.__new__(DeepSeekGateway)
        value.model, value.usage = model, Usage()
        value.failure = None
        value.api = AsyncOpenAI(api_key=key, base_url="https://api.deepseek.com", max_retries=0,
                                http_client=httpx.AsyncClient(transport=self.transport))
        return value

    async def handle(self, request):
        self.keys.append(request.headers.get("authorization"))
        body = json.loads(request.content)
        self.requests.append(body)
        if self.failure_status:
            return httpx.Response(self.failure_status, json={"error": {"message": "untrusted upstream error sk-offline-only-test", "type": "invalid_request_error"}})
        assert body["extra_body"] if "extra_body" in body else body["thinking"] == {"type": "disabled"}
        if self.delay:
            await asyncio.sleep(30)
        usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
        if body.get("response_format"):
            system = body["messages"][0]["content"]
            if '"title": "AnswerReview"' in system:
                pending = data_payload(body["messages"][-1]["content"])
                payload = {"decisions": [{"reference_id": item["reference_id"], "status": self.support, "reason": "根据原文核对。"} for item in pending]}
            elif '"title": "ClaimSupportVerification"' in system:
                pending = data_payload(body["messages"][-1]["content"])
                payload = {"decisions": [{"evidence_id": item["evidence_id"], "claim_support_status": "supported", "rationale": "The quote states the dataset."} for item in pending]}
            elif '"title": "ExperimentPlan"' in system:
                payload = {
                    "reproduction_goal": "验证检索策略", "hypothesis": "混合检索改善召回", "baselines": ["BM25"],
                    "variables": ["检索策略"], "datasets": ["用户准备的数据"], "metrics": ["Recall@5"],
                    "split_strategy": "固定开发集与测试集，避免用测试集调参",
                    "reproduction_steps": [{"order": 1, "task": "准备数据与基线", "estimated_time": "半天（估计）", "difficulty": "低", "tools": ["Python"], "command": "", "expected_output": "固定数据划分", "verification": "检查样本不重叠"}],
                    "risks": ["需要用户验证资源"], "estimated_difficulty": "低", "estimated_duration": "一天（估计）",
                    "hardware_requirements": "CPU 起点，需实测", "minimum_deliverables": ["评估表"],
                }
            else:
                payload = {"title": "A Study of Retrieval", "authors": [], "one_sentence_summary": "研究检索方法", "research_problem": "证据检索", "core_contributions": ["一个实验"], "method_summary": "关键词检索", "datasets": ["Dataset A"], "baselines": ["keyword retrieval"], "metrics": ["Accuracy"], "experiment_setup": ["ten epochs"], "code_url": None, "dataset_url": None, "explicit_missing_information": [], "evidence": [{"claim": "The training dataset is Dataset A.", "page": 1, "chunk_id": "chunk-001", "quote": "The training dataset is Dataset A."}]}
            return httpx.Response(200, json={"id": "json", "object": "chat.completion", "created": 1, "model": body["model"], "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(payload)}, "finish_reason": "stop"}], "usage": usage})
        if not body.get("stream"):
            return httpx.Response(200, json={"id": "summary", "object": "chat.completion", "created": 1, "model": body["model"], "choices": [{"index": 0, "message": {"role": "assistant", "content": "用户目标：研究 RAG。硬件：8GB 显卡。"}, "finish_reason": "stop"}], "usage": usage})
        names = [item["function"]["name"] for item in body.get("tools", [])]
        assert set(names) <= {"search_papers", "search_evidence", "read_paper_content", "get_saved_analysis", "analyze_paper", "plan_experiment", "get_paper_outline", "read_paper_section", "extract_experiment_results", "compare_papers", "save_research_note", "search_research_notes", "search_external_papers", "get_document_profile", "locate_evidence_quote", "save_external_reference"}
        last_user = next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
        used = [m for m in body["messages"] if m["role"] == "tool"]
        delta = {"content": "这是一个普通概念解释，可以在没有论文时讨论。\n\n示例公式：$R@k=\\frac{n_{hit}}{n_{relevant}}$。"}
        reason = self.finish_reason
        if names and "search_evidence" in names and "dataset" in last_user.lower():
            if not used:
                delta = {"tool_calls": [{"index": 0, "id": "call-search", "type": "function", "function": {"name": "search_evidence", "arguments": json.dumps({"query": "training dataset"})}}]}
                reason = "tool_calls"
            else:
                delta = {"content": "训练数据是 Dataset A。[S1]"}
        if "请分析" in last_user and not used:
            system_payload = data_payload(body["messages"][0]["content"])
            paper_id = system_payload["papers"][0]["id"]
            delta = {"tool_calls": [{"index": 0, "id": "call-analyze", "type": "function", "function": {"name": "analyze_paper", "arguments": json.dumps({"paper_id": paper_id})}}]}
            reason = "tool_calls"
        if "设计实验" in last_user and not used:
            arguments = {"goal": "验证检索", "hardware": "8GB GPU"}
            if "根据论文" in last_user:
                arguments["paper_id"] = data_payload(body["messages"][0]["content"])["papers"][0]["id"]
            delta = {"tool_calls": [{"index": 0, "id": "call-plan", "type": "function", "function": {"name": "plan_experiment", "arguments": json.dumps(arguments)}}]}
            reason = "tool_calls"
        part = {"id": "stream", "object": "chat.completion.chunk", "created": 1, "model": body["model"], "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        final = {**part, "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}
        meter = {**part, "choices": [], "usage": usage}
        stream = "".join("data: " + json.dumps(item) + "\n\n" for item in [part, final, meter]) + "data: [DONE]\n\n"
        return httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})


@pytest.fixture
def workspace(tmp_path):
    fixture = ModelFixture()
    app = create_app(tmp_path, fixture.gateway, seed_system=False)
    with TestClient(app) as client:
        assert client.get("/api/v1/session").status_code == 200
        yield client, fixture, app


def configured(client):
    response = client.put("/api/v1/session/credentials", headers=HEADERS, json={"api_key": "sk-offline-only-test", "model": "deepseek-flash"})
    assert response.status_code == 200
    assert "sk-offline" not in response.text


def conversation(client):
    return client.post("/api/v1/conversations", headers=HEADERS, json={"title": "研究记录"}).json()["id"]


def wait_run(client, run_id):
    for _ in range(150):
        response = client.get(f"/api/v1/runs/{run_id}")
        value = response.json()
        if value["status"] not in {"pending", "running"}:
            return value
        time.sleep(.02)
    pytest.fail("Offline run did not terminate")


def start(client, conversation_id, message, **kwargs):
    return client.post(f"/api/v1/conversations/{conversation_id}/runs", headers=HEADERS, json={"message": message, "source_mode": "auto", "request_id": "offline-request-001", **kwargs})


def read_run_events(client, run_id, *, after=0):
    response = client.get(f"/api/v1/runs/{run_id}/events", headers={"Last-Event-ID": str(after)})
    assert response.status_code == 200
    events = []
    for frame in response.text.split("\n\n"):
        if frame.startswith("id: "):
            seq, event, data = frame.splitlines()
            events.append((int(seq[4:]), event[7:], json.loads(data[6:])))
    return events


def test_no_key_no_environment_fallback_and_no_key_echo(workspace, monkeypatch):
    client, fixture, _ = workspace
    monkeypatch.setenv("OPENAI_API_KEY", "sk-server-must-never-be-used")
    cid = conversation(client)
    assert start(client, cid, "你好").status_code == 400
    bad = client.put("/api/v1/session/credentials", headers=HEADERS, json={"api_key": "SECRET", "model": "m"})
    assert bad.status_code == 422 and "SECRET" not in bad.text
    assert not fixture.requests
    assert client.post("/api/v1/conversations", json={"title": "bad origin"}).status_code == 403
    assert client.post("/api/v1/conversations", headers={**HEADERS, "Origin": "https://untrusted.example"}, json={"title": "bad origin"}).status_code == 403


def test_saved_credentials_survive_reload_expiry_and_restart(tmp_path):
    fixture = ModelFixture()
    app = create_app(tmp_path, fixture.gateway, seed_system=False)
    secret = "sk-local-persistence-test"
    model = "deepseek-v4-pro"
    with TestClient(app) as client:
        assert client.get("/api/v1/session").json()["configured"] is False
        assert client.put("/api/v1/session/credentials", headers=HEADERS, json={"model": model}).status_code == 422
        response = client.put("/api/v1/session/credentials", headers=HEADERS, json={"api_key": secret, "model": model})
        assert response.status_code == 200
        cookie_header = response.headers["set-cookie"].lower()
        assert "httponly" in cookie_header and "samesite=strict" in cookie_header
        assert f"max-age={SAVED_CREDENTIAL_COOKIE_SECONDS}" in cookie_header
        token = client.cookies.get(COOKIE_NAME)
        assert token and secret not in cookie_header
        assert secret not in response.text

        saved_file, = (tmp_path / ".credentials").glob("*.fernet")
        assert secret.encode() not in saved_file.read_bytes()
        assert client.get("/api/v1/session").json() == response.json()
        cid = conversation(client)
        app.state.sessions.values[token].expires_at = 0
        run = start(client, cid, "Explain retrieval", source_mode="general").json()
        assert wait_run(client, run["id"])["status"] == "completed"
        assert fixture.keys[-1] == f"Bearer {secret}"

    restarted = create_app(tmp_path, fixture.gateway, seed_system=False)
    with TestClient(restarted) as client:
        assert client.get("/api/v1/session").json()["configured"] is False
        assert client.get(f"/api/v1/runs/{run['id']}").status_code == 404

        client.cookies.clear()
        client.cookies.set(COOKIE_NAME, token)
        restored = client.get("/api/v1/session")
        assert restored.status_code == 200 and restored.json() == response.json()
        assert secret not in restored.text
        assert client.get(f"/api/v1/runs/{run['id']}").status_code == 200

        model_only = client.put("/api/v1/session/credentials", headers=HEADERS, json={"model": "deepseek-flash"})
        assert model_only.status_code == 200 and model_only.json()["configured"] is True
        restarted.state.sessions.values[token].expires_at = 0
        second = start(client, cid, "Explain ranking", source_mode="general", request_id="offline-request-002").json()
        assert wait_run(client, second["id"])["status"] == "completed"
        assert fixture.keys[-1] == f"Bearer {secret}"
        assert fixture.requests[-1]["model"] == "deepseek-flash"

        replacement = "sk-replacement-persistence-test"
        changed = client.put("/api/v1/session/credentials", headers=HEADERS, json={"api_key": replacement})
        assert changed.status_code == 200 and changed.json()["model"] == "deepseek-flash"
        restarted.state.sessions.values[token].expires_at = 0
        third = start(client, cid, "Explain evaluation", source_mode="general", request_id="offline-request-003").json()
        assert wait_run(client, third["id"])["status"] == "completed"
        assert fixture.keys[-1] == f"Bearer {replacement}"
        assert fixture.requests[-1]["model"] == "deepseek-flash"

        cleared = client.delete("/api/v1/session/credentials", headers=HEADERS)
        assert cleared.status_code == 200 and cleared.json()["configured"] is False
        assert not saved_file.exists()
        restarted.state.sessions.values[token].expires_at = 0
        assert client.get("/api/v1/session").json()["configured"] is False
        assert start(client, cid, "Explain the results", request_id="offline-request-004").status_code == 400


def test_initial_retrieval_failure_does_not_abort_answer(workspace, monkeypatch):
    client, fixture, app = workspace
    configured(client)
    paper = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("study.pdf", pdf_bytes(), "application/pdf")}).json()
    cid = conversation(client)

    def invalid_retrieval(*args):
        raise ValueError("internal retrieval details")

    monkeypatch.setattr(library, "search", invalid_retrieval)
    run = start(client, cid, "请解释该论文的主要概念", paper_ids=[paper["id"]]).json()
    assert wait_run(client, run["id"])["status"] == "completed"
    events = read_run_events(client, run["id"])
    assert any(name == "tool_failed" and data["error_code"] == "initial_retrieval_failed" for _, name, data in events)
    assert any(name == "token" for _, name, _ in events)
    assert events[-1][1] == "complete"
    assert "internal retrieval details" not in str(events)
    answer = app.state.store.messages(cid)[-1]
    assert answer["content"] and answer["metadata"]["sources"] == []
    assert len(fixture.requests) == 1


def test_general_chat_without_upload_and_multiturn_history(workspace):
    client, fixture, _ = workspace
    configured(client)
    cid = conversation(client)
    run = start(client, cid, "解释 RAG", source_mode="general").json()
    assert wait_run(client, run["id"])["status"] == "completed"
    second = start(client, cid, "它适合什么场景？", source_mode="general", request_id="offline-request-002").json()
    assert wait_run(client, second["id"])["status"] == "completed"
    detail = client.get(f"/api/v1/conversations/{cid}").json()
    assert len(detail["messages"]) == 4
    assert detail["messages"][-1]["metadata"]["basis"] == "model"
    assert any(m["content"] == "解释 RAG" for m in fixture.requests[-1]["messages"])
    assert all(key == "Bearer sk-offline-only-test" for key in fixture.keys)
    events = client.get(f"/api/v1/runs/{run['id']}/events").text
    assert "event: complete" in events and "sk-offline" not in events


def test_upload_dedup_real_agent_tool_loop_and_citations(workspace):
    client, fixture, app = workspace
    configured(client)
    uploaded = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("study.pdf", pdf_bytes(), "application/pdf")})
    assert uploaded.status_code == 201, uploaded.text
    paper = uploaded.json()
    duplicate = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("same.pdf", pdf_bytes(), "application/pdf")})
    # PDF generation may vary its file ID. Re-upload exact stored bytes.
    original = client.get(f"/api/v1/papers/{paper['id']}/file").content
    duplicate = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("same.pdf", original, "application/pdf")})
    assert duplicate.json()["duplicate"] is True
    cid = conversation(client)
    run = start(client, cid, "What is the training dataset?", source_mode="papers", paper_ids=[paper["id"]]).json()
    result = wait_run(client, run["id"])
    assert result["status"] == "completed", result
    messages = client.get(f"/api/v1/conversations/{cid}").json()["messages"]
    answer = messages[-1]
    assert "Dataset A" in answer["content"]
    assert answer["metadata"]["sources"][0]["source_match_status"] == "exact"
    assert answer["metadata"]["sources"][0]["claim_support_status"] == "supported"
    assert any(any(m["role"] == "tool" for m in request["messages"]) for request in fixture.requests)
    assert app.state.store.rows("SELECT id FROM chunks WHERE paper_id=?", (paper["id"],))
    # API never accepts a local path as a substitute for an uploaded document.
    assert client.get('/api/v1/papers/not-a-paper/file').status_code == 404


def test_analysis_and_experiment_are_persistent_artifacts(workspace):
    client, _, _ = workspace
    configured(client)
    paper = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("study.pdf", pdf_bytes(), "application/pdf")}).json()
    cid = conversation(client)
    run = start(client, cid, "请分析这篇论文", paper_ids=[paper["id"]]).json()
    result = wait_run(client, run["id"])
    assert result["status"] == "completed", result
    artifacts = client.get(f"/api/v1/papers/{paper['id']}/artifacts").json()
    assert artifacts and artifacts[0]["kind"] == "analysis"
    downloaded = client.get(f"/api/v1/artifacts/{artifacts[0]['id']}/download?format=md")
    assert downloaded.status_code == 200
    assert "study_analysis_" in downloaded.headers["content-disposition"]
    assert "原文精确匹配" in downloaded.text and "直接支持" in downloaded.text
    plan = start(client, cid, "设计实验", paper_ids=[paper["id"]], request_id="offline-request-002").json()
    assert wait_run(client, plan["id"])["status"] == "completed"
    messages = client.get(f"/api/v1/conversations/{cid}").json()["messages"]
    assert messages[-1]["metadata"]["artifacts"][0]["kind"] == "plan"
    for task, message in ((run, messages[-3]), (plan, messages[-1])):
        card = message["metadata"]["artifacts"][0]
        report = client.get(f"/api/v1/artifacts/{card['id']}").json()
        events = read_run_events(client, task["id"])
        chunks = [data["text"] for _, name, data in events if name == "token"]
        assert len(chunks) > 1
        assert "".join(chunks) == message["content"] == report["markdown"]
        assert events[-1][1] == "complete"


def test_run_idempotency_and_stop(workspace):
    client, fixture, _ = workspace
    configured(client)
    fixture.delay = True
    cid = conversation(client)
    first = start(client, cid, "解释检索").json()
    second = start(client, cid, "解释检索").json()
    assert first["id"] == second["id"]
    stopped = client.post(f"/api/v1/runs/{first['id']}/cancel", headers=HEADERS)
    assert stopped.status_code == 200
    assert wait_run(client, first["id"])["status"] == "cancelled"
    assert len(client.get(f"/api/v1/conversations/{cid}").json()["messages"]) == 1


def test_papers_only_with_empty_library_does_not_invent_evidence(workspace):
    client, fixture, _ = workspace
    configured(client)
    cid = conversation(client)
    run = start(client, cid, "论文的学习率是多少", source_mode="papers").json()
    assert wait_run(client, run["id"])["status"] == "completed"
    assert not fixture.requests
    message = client.get(f"/api/v1/conversations/{cid}").json()["messages"][-1]
    assert not message["metadata"]["sources"]


@pytest.mark.parametrize("status,expected", [(401, "API Key"), (429, "额度"), (500, "未完成")])
def test_upstream_failure_is_not_published_as_a_successful_answer(workspace, status, expected):
    client, fixture, app = workspace
    configured(client)
    fixture.failure_status = status
    cid = conversation(client)
    run = start(client, cid, "解释 RAG", source_mode="general").json()
    result = wait_run(client, run["id"])
    assert result["status"] == "failed", result
    assert expected in result["error"]
    assert len(fixture.requests) == 1
    assert len(app.state.store.messages(cid)) == 1
    trace = client.get(f"/api/v1/runs/{run['id']}/events").text
    assert "sk-offline" not in trace and "upstream error" not in trace
    assert b"sk-offline" not in app.state.store.path.read_bytes()


def test_cached_analysis_and_paper_linked_plan_export(workspace):
    client, fixture, app = workspace
    configured(client)
    paper = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("study.pdf", pdf_bytes(), "application/pdf")}).json()
    cid = conversation(client)
    first = start(client, cid, "请分析论文", paper_ids=[paper["id"]]).json()
    assert wait_run(client, first["id"])["status"] == "completed"
    first_artifact = app.state.store.messages(cid)[-1]["metadata"]["artifacts"][0]
    before = len(fixture.requests)
    second = start(client, cid, "请分析论文", paper_ids=[paper["id"]], request_id="offline-request-002").json()
    assert wait_run(client, second["id"])["status"] == "completed"
    assert app.state.store.messages(cid)[-1]["metadata"]["artifacts"][0]["id"] == first_artifact["id"]
    assert not any(r.get("response_format") for r in fixture.requests[before:])
    planned = start(client, cid, "根据论文设计实验", paper_ids=[paper["id"]], request_id="offline-request-003").json()
    assert wait_run(client, planned["id"])["status"] == "completed"
    plan = app.state.store.messages(cid)[-1]["metadata"]["artifacts"][-1]
    exported = client.get(f"/api/v1/artifacts/{plan['id']}/download?format=zip")
    assert exported.status_code == 200, exported.text[:100] if exported.status_code != 200 else ""
    with ZipFile(BytesIO(exported.content)) as archive:
        assert any(name.endswith("reproduction_plan.json") for name in archive.namelist())
        assert any(name.endswith("src/train.py") for name in archive.namelist())


def test_unsupported_quote_does_not_become_a_supported_paper_answer(workspace):
    client, fixture, app = workspace
    configured(client)
    fixture.support = "unsupported"
    paper = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("study.pdf", pdf_bytes(), "application/pdf")}).json()
    cid = conversation(client)
    run = start(client, cid, "What is the training dataset?", source_mode="papers", paper_ids=[paper["id"]]).json()
    assert wait_run(client, run["id"])["status"] == "completed"
    answer = app.state.store.messages(cid)[-1]
    assert "未通过核验" in answer["content"]
    assert answer["metadata"]["sources"][0]["claim_support_status"] == "unsupported"


def test_run_session_isolation_and_upload_length_guard(workspace):
    client, fixture, _ = workspace
    configured(client)
    fixture.delay = True
    cid = conversation(client)
    run = start(client, cid, "解释 RAG").json()
    old_token = client.cookies.get("paperpilot_session")
    client.cookies.clear()
    client.get("/api/v1/session")
    assert client.get(f"/api/v1/runs/{run['id']}").status_code == 404
    assert client.post(f"/api/v1/runs/{run['id']}/cancel", headers=HEADERS).status_code == 404
    assert client.get("/api/v1/session").json()["configured"] is False
    client.cookies.clear()
    client.cookies.set("paperpilot_session", old_token)
    assert client.delete("/api/v1/session/credentials", headers=HEADERS).status_code == 200
    assert wait_run(client, run["id"])["status"] == "cancelled"
    oversized = client.post("/api/v1/papers", headers={**HEADERS, "Content-Length": str(22 * 1024 * 1024)}, content=b"oversized")
    assert oversized.status_code == 413


def test_long_chat_compacts_history_and_persists_memory(workspace):
    client, fixture, app = workspace
    configured(client)
    cid = conversation(client)
    for i in range(16):
        app.state.store.add_message(cid, "user" if i % 2 == 0 else "assistant", f"research note {i}:" + "研究约束、硬件条件和检索方法。" * 150)
    run = start(client, cid, "继续整理研究方案", source_mode="general").json()
    assert wait_run(client, run["id"])["status"] == "completed"
    memory = app.state.store.one("SELECT * FROM conversation_memory WHERE conversation_id=?", (cid,))
    assert memory and "8GB" in memory["summary"]
    assert len(app.state.store.messages(cid)) == 18
    assert any("较早对话的摘要" in m["content"] for m in fixture.requests[-1]["messages"])


def test_truncated_stream_is_not_published_as_a_complete_answer(workspace):
    client, fixture, app = workspace
    configured(client)
    fixture.finish_reason = "length"
    cid = conversation(client)
    run = start(client, cid, "解释 RAG", source_mode="general").json()
    result = wait_run(client, run["id"])
    assert result["status"] == "failed" and "输出上限" in result["error"]
    messages = app.state.store.messages(cid)
    assert len(messages) == 2
    assert messages[-1]['metadata']['unverified'] is True
    assert messages[-1]['metadata']['outcome'] == 'partial'
    assert '普通概念解释' in messages[-1]['content']


def test_pdf_history_and_artifacts_survive_restart_but_keys_do_not(workspace):
    client, fixture, app = workspace
    configured(client)
    paper = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("study.pdf", pdf_bytes(), "application/pdf")}).json()
    cid = conversation(client)
    run = start(client, cid, "请分析论文", paper_ids=[paper["id"]]).json()
    assert wait_run(client, run["id"])["status"] == "completed"
    restored_app = create_app(app.state.store.root, fixture.gateway, seed_system=False)
    with TestClient(restored_app) as restored:
        assert restored.get("/api/v1/session").json()["configured"] is False
        assert restored.get(f"/api/v1/papers/{paper['id']}/file").content
        assert len(restored.get(f"/api/v1/conversations/{cid}").json()["messages"]) == 2
        assert restored.get(f"/api/v1/papers/{paper['id']}/artifacts").json()


def test_retrieval_covers_selected_papers_without_leaking_other_scopes(workspace):
    from server.app.library import search
    client, _, app = workspace
    first = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("first.pdf", pdf_bytes(), "application/pdf")}).json()
    second = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("second.pdf", pdf_bytes("Another Retrieval Study", "Dataset B"), "application/pdf")}).json()
    hits, confidence = search(app.state.store, [first["id"], second["id"]], "training dataset")
    assert confidence["level"] != "low"
    assert {hit["paper_id"] for hit in hits} == {first["id"], second["id"]}
    scoped_hits, _ = search(app.state.store, [first["id"]], "training dataset")
    assert {hit["paper_id"] for hit in scoped_hits} == {first["id"]}
