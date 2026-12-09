"""Real miiflow + LangGraph execution with offline model protocol fixtures."""

import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from server.app.main import create_app
from server.app.storage import Store
from server.app.analysis import analyze
from tests.test_platform import ModelFixture, HEADERS, configured, conversation, start, wait_run, data_payload, pdf_bytes, read_run_events


def experiment_pdf(title="Retrieval Experiment", dataset="Dataset A", split="test split"):
    doc = pymupdf.open(); page = doc.new_page()
    page.insert_text((50, 65), f"{title}\n1. Introduction\nWe study evidence retrieval.\n2. Method\nOur method is keyword retrieval.\n3. Experiments\nThe training dataset is {dataset}.\nThe accuracy is 90.0% on the {split}.\nThe evaluation metric is Accuracy.\nThe baseline is keyword retrieval.")
    doc.set_metadata({"title": title}); doc.set_toc([[1, "Introduction", 1], [1, "Method", 1], [1, "Experiments", 1]])
    result = doc.tobytes(); doc.close(); return result


class ResearchFixture(ModelFixture):
    def __init__(self):
        super().__init__()
        self.claim_status = "supported"
        self.pause_schema = ""
        self.paused = threading.Event()
        self.truncate_schema = ""

    async def handle(self, request):
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        if body.get("response_format") and self.pause_schema and f'"title": "{self.pause_schema}"' in system:
            self.paused.set(); await asyncio.sleep(30)
        response = await super().handle(request)
        if body.get("response_format"):
            data = response.json()
            if self.truncate_schema and f'"title": "{self.truncate_schema}"' in system:
                data["choices"][0]["finish_reason"] = "length"
                return httpx.Response(200, json=data)
            payload = json.loads(data["choices"][0]["message"]["content"])
            if '"title": "ClaimSupportVerification"' in system:
                for decision in payload["decisions"]:
                    decision["claim_support_status"] = self.claim_status
            if '"title": "ExperimentExtraction"' in system:
                prompt = body["messages"][-1]["content"]
                dataset = "Dataset B" if "Dataset B" in prompt else "Dataset A"
                split = "validation split" if "validation split" in prompt else "test split"
                quote = f"The accuracy is 90.0% on the {split}."
                payload["results"] = [{"dataset": dataset, "split": split, "method": "keyword retrieval", "metric": "Accuracy", "value": "90.0", "unit": "%", "protocol": split, "evidence": {"claim": quote, "page": 1, "chunk_id": "chunk-001", "quote": quote}}]
            if '"title": "ComparisonExtraction"' in system:
                contexts = data_payload(body["messages"][-1]["content"])
                payload = {"papers": []}
                for p in contexts:
                    dataset = "Dataset B" if "Dataset B" in p["chunks"] else "Dataset A"
                    split = "validation split" if "validation split" in p["chunks"] else "test split"
                    quote = f"The accuracy is 90.0% on the {split}."
                    payload["papers"].append({"paper_id": p["paper_id"], "method_summary": "keyword retrieval", "datasets": [dataset], "metrics": ["Accuracy"], "protocol": split, "limitations": [], "results": [{"dataset": dataset, "split": split, "method": "keyword retrieval", "metric": "Accuracy", "value": "90.0", "unit": "%", "protocol": split, "evidence": {"claim": quote, "page": 1, "chunk_id": "chunk-001", "quote": quote}}], "evidence": []})
            data["choices"][0]["message"]["content"] = json.dumps(payload)
            return httpx.Response(200, json=data)
        if body.get("stream") and not any(m["role"] == "tool" for m in body["messages"]):
            user = next(m["content"] for m in reversed(body["messages"]) if m["role"] == "user")
            tools = {t["function"]["name"] for t in body.get("tools", [])}
            chosen = next((t for t in tools if "TOOL:" + t in user), None)
            if chosen:
                papers = data_payload(system)["papers"]
                arguments = {"paper_id": papers[0]["id"]} if papers else {}
                if chosen == "read_paper_section": arguments["section_id"] = "section-001"
                if chosen == "compare_papers": arguments = {"paper_ids": [p["id"] for p in papers], "focus": "Compare evaluation protocols"}
                if chosen == "save_research_note": arguments = {"title": "RAG research", "content": "Goal: compare RAG retrievers on an 8GB GPU."}
                if chosen == "search_research_notes": arguments = {"query": "RAG"}
                if chosen == "search_external_papers": arguments = {"query": "ReAct"}
                part = {"id": "tool-stream", "object": "chat.completion.chunk", "created": 1, "model": body["model"], "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "tool-extra", "type": "function", "function": {"name": chosen, "arguments": json.dumps(arguments)}}]}, "finish_reason": None}]}
                final = {**part, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
                return httpx.Response(200, text="".join("data: " + json.dumps(p) + "\n\n" for p in [part, final]) + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"})
        return response


@pytest.fixture
def research_workspace(tmp_path):
    fixture = ResearchFixture(); app = create_app(tmp_path, fixture.gateway, seed_system=False)
    with TestClient(app) as client:
        client.get("/api/v1/session"); configured(client)
        paper = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("experiment.pdf", experiment_pdf(), "application/pdf")}).json()
        yield client, fixture, app, paper


@pytest.mark.parametrize("tool_name,kind", [("get_paper_outline", None), ("read_paper_section", None), ("extract_experiment_results", "experiments")])
def test_new_document_tools_execute_in_real_agent_loop(research_workspace, tool_name, kind):
    client, fixture, app, paper = research_workspace
    cid = conversation(client)
    run = start(client, cid, "TOOL:" + tool_name, paper_ids=[paper["id"]]).json()
    result = wait_run(client, run["id"])
    assert result["status"] == "completed", result
    outputs = [m["content"] for r in fixture.requests for m in r["messages"] if m["role"] == "tool"]
    assert outputs
    if kind:
        artifact = next(a for a in app.state.store.messages(cid)[-1]["metadata"]["artifacts"] if a["kind"] == kind)
        payload = app.state.store.artifact(artifact["id"])["payload"]
        assert payload["experiment_results"][0]["value"] == "90.0"
        assert payload["experiment_results"][0]["claim_support_status"] == "supported"
    else:
        assert any("section-001" in text for text in outputs)


def test_langgraph_nodes_checkpoints_and_no_automatic_plan(research_workspace):
    client, fixture, app, paper = research_workspace
    cid = conversation(client)
    run = start(client, cid, "请分析这篇论文", paper_ids=[paper["id"]]).json()
    assert wait_run(client, run["id"])["status"] == "completed"
    workflow = app.state.store.one("SELECT * FROM workflow_runs WHERE paper_id=?", (paper["id"],))
    assert workflow["status"] == "completed"
    events = app.state.store.events(run["id"], 0)
    nodes = {e["data"].get("node") for e in events if e["event"] == "workflow_step"}
    assert {"validate_input", "overview", "method", "experiments", "verify_sources", "verify_claim_support", "quality_gate", "finalize_report"} <= nodes
    assert not any('"title": "ExperimentPlan"' in r["messages"][0]["content"] for r in fixture.requests)
    assert not app.state.store.rows("SELECT id FROM artifacts WHERE kind='plan'")
    checkpoint = app.state.store.root / "workflow-checkpoints.sqlite3"
    assert checkpoint.is_file() and b"sk-offline" not in checkpoint.read_bytes()


@pytest.mark.parametrize("fail_plan", [False, True])
def test_combined_request_streams_analysis_while_waiting_for_the_plan(tmp_path, fail_plan):
    class WaitingPlan(ResearchFixture):
        def __init__(self):
            super().__init__()
            self.plan_started = threading.Event()
            self.release_plan = threading.Event()

        async def handle(self, request):
            body = json.loads(request.content)
            if body.get("response_format") and '"title": "ExperimentPlan"' in body["messages"][0]["content"]:
                self.plan_started.set()
                async with asyncio.timeout(10):
                    while not self.release_plan.is_set():
                        await asyncio.sleep(.02)
                if fail_plan:
                    return httpx.Response(503, json={"error": {"message": "Offline planner unavailable"}})
            return await super().handle(request)

    fixture = WaitingPlan()
    app = create_app(tmp_path, fixture.gateway, seed_system=False)
    with TestClient(app) as client:
        client.get("/api/v1/session")
        configured(client)
        paper = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("paper.pdf", experiment_pdf(), "application/pdf")}).json()
        cid = conversation(client)
        run_id = start(client, cid, "分析论文，给我简单复现实验", paper_ids=[paper["id"]]).json()["id"]
        try:
            assert fixture.plan_started.wait(10)
            assert client.get(f"/api/v1/runs/{run_id}").json()["status"] == "running"
            events = app.state.store.events(run_id, 0)
            streamed = [event for event in events if event["event"] == "token"]
            reading = app.state.store.latest_analysis(paper["id"])
            assert len(streamed) > 1
            assert "".join(event["data"]["text"] for event in streamed) == "**论文分析**\n\n" + reading["markdown"]
            assert "## 原文证据" in reading["markdown"]
        finally:
            fixture.release_plan.set()

        result = wait_run(client, run_id)
        answer = client.get(f"/api/v1/conversations/{cid}").json()["messages"][-1]
        cards = answer["metadata"]["artifacts"]
        assert cards[0]["id"] == reading["id"] and reading["markdown"] in answer["content"]
        if fail_plan:
            assert result["status"] == "failed" and result["outcome"] == "partial"
            assert len(cards) == 1
            return

        assert result["status"] == "completed" and result["task_type"] == "analysis_and_plan"
        assert [card["kind"] for card in cards] == ["analysis", "plan"]
        plan = client.get(f"/api/v1/artifacts/{cards[1]['id']}").json()
        assert plan["payload"]["basis_analysis_id"] == reading["id"]
        assert plan["markdown"] in answer["content"] and "## 实验假设" in plan["markdown"]
        remaining = read_run_events(client, run_id, after=streamed[-1]["seq"])
        assert plan["markdown"] in "".join(data["text"] for _, name, data in remaining if name == "token")
        assert remaining[-1][1] == "complete"
        downloaded = client.get(f"/api/v1/artifacts/{cards[1]['id']}/download?format=md")
        assert downloaded.text == plan["markdown"] and downloaded.headers["content-disposition"].startswith("attachment;")


def test_semantic_failure_is_bounded_and_keeps_reviewable_report(research_workspace):
    client, fixture, app, paper = research_workspace
    fixture.claim_status = "unsupported"
    cid = conversation(client)
    run = start(client, cid, "请分析这篇论文", paper_ids=[paper["id"]]).json()
    assert wait_run(client, run["id"])["status"] == "completed"
    data = app.state.store.latest_analysis(paper["id"])["payload"]
    assert data["quality_status"] == "needs_review" and data["repair_count"] == 1
    assert data["one_sentence_summary"] and data["evidence"]
    assert all(e["claim_support_status"] == "unsupported" for e in data["evidence"])
    assert len(fixture.requests) <= 12


def test_truncated_stage_produces_partial_report_without_hiding_valid_results(research_workspace):
    client, fixture, app, paper = research_workspace
    fixture.truncate_schema = "MethodExtraction"
    cid = conversation(client)
    run = start(client, cid, "请分析这篇论文", paper_ids=[paper["id"]]).json()
    assert wait_run(client, run["id"])["status"] == "completed"
    data = app.state.store.latest_analysis(paper["id"])["payload"]
    assert data["quality_status"] == "needs_review"
    assert data["experiment_results"][0]["value"] == "90.0"
    assert data["method_summary"] == "" and data["quality_issues"]


def test_stop_and_explicit_resume_skip_completed_nodes(research_workspace):
    client, fixture, app, paper = research_workspace
    fixture.pause_schema = "MethodExtraction"
    cid = conversation(client)
    run = start(client, cid, "请分析这篇论文", paper_ids=[paper["id"]]).json()
    assert fixture.paused.wait(4)
    assert client.post(f"/api/v1/runs/{run['id']}/cancel", headers=HEADERS).status_code == 200
    assert wait_run(client, run["id"])["status"] == "cancelled"
    workflow = app.state.store.one("SELECT * FROM workflow_runs WHERE paper_id=?", (paper["id"],))
    assert workflow["status"] == "cancelled"
    before = sum('"title": "OverviewExtraction"' in r["messages"][0]["content"] for r in fixture.requests)
    fixture.pause_schema = ""
    response = client.post(f"/api/v1/workflows/{workflow['id']}/resume", headers=HEADERS, json={"request_id": "explicit-resume-001"})
    assert response.status_code == 202, response.text
    resumed = wait_run(client, response.json()["id"])
    assert resumed["status"] == "completed", resumed
    assert sum('"title": "OverviewExtraction"' in r["messages"][0]["content"] for r in fixture.requests) == before
    assert app.state.store.latest_analysis(paper["id"])


def test_focus_and_force_refresh_have_distinct_versioned_cache(research_workspace):
    _, fixture, app, paper = research_workspace
    async def execute():
        gateway = fixture.gateway("sk-offline-only-test", "deepseek-flash")
        try:
            first = await analyze(app.state.store, gateway, paper["id"], "method", lambda *args: None)
            count = len(fixture.requests)
            reused = await analyze(app.state.store, gateway, paper["id"], "method", lambda *args: None)
            assert reused["id"] == first["id"] and len(fixture.requests) == count
            # Independent user requests each have their own bounded gateway.
        finally:
            await gateway.close()
        gateway = fixture.gateway("sk-offline-only-test", "deepseek-flash")
        try:
            focused = await analyze(app.state.store, gateway, paper["id"], "experiments", lambda *args: None)
            assert focused["id"] != first["id"]
        finally:
            await gateway.close()
        gateway = fixture.gateway("sk-offline-only-test", "deepseek-flash")
        try:
            refreshed = await analyze(app.state.store, gateway, paper["id"], "method", lambda *args: None, force_refresh=True)
            assert refreshed["id"] != first["id"]
        finally:
            await gateway.close()
    asyncio.run(execute())


def test_comparison_covers_every_paper_and_detects_protocol_difference(research_workspace):
    client, _, app, first = research_workspace
    second = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("other.pdf", experiment_pdf("Other Experiment", "Dataset B", "validation split"), "application/pdf")}).json()
    cid = conversation(client)
    run = start(client, cid, "TOOL:compare_papers", paper_ids=[first["id"], second["id"]]).json()
    result = wait_run(client, run["id"])
    assert result["status"] == "completed", result
    card = next(a for a in app.state.store.messages(cid)[-1]["metadata"]["artifacts"] if a["kind"] == "comparison")
    data = app.state.store.artifact(card["id"])["payload"]
    assert {p["paper_id"] for p in data["papers"]} == {first["id"], second["id"]}
    assert len(data["evidence"]) == 2 and data["numeric_ranking_allowed"] is False
    assert any("实验协议" in d and "差异" in d for d in data["protocol_differences"])


def test_notes_persist_across_conversations_and_external_search_is_a_real_tool(research_workspace, monkeypatch):
    client, fixture, app, _ = research_workspace
    cid = conversation(client)
    run = start(client, cid, "TOOL:save_research_note", source_mode="general").json()
    assert wait_run(client, run["id"])["status"] == "completed"
    assert client.get('/api/v1/notes?query=RAG').json()[0]["title"] == "RAG research"
    cid = conversation(client)
    run = start(client, cid, "TOOL:search_research_notes", source_mode="general").json()
    assert wait_run(client, run["id"])["status"] == "completed"
    assert any("8GB GPU" in m["content"] for r in fixture.requests for m in r["messages"] if m["role"] == "tool")
    calls = []
    async def external(query, limit=5, sort="relevance"):
        calls.append(query)
        return {"papers": [{"title": "ReAct", "citation_source": "OpenAlex"}], "notice": "metadata only"}
    monkeypatch.setattr("server.app.discovery.search_external", external)
    cid = conversation(client)
    run = start(client, cid, "TOOL:search_external_papers", source_mode="general").json()
    assert wait_run(client, run["id"])["status"] == "completed" and calls == ["ReAct"]
    assert app.state.store.messages(cid)[-1]["metadata"]["basis"] == "external_metadata"


def test_system_library_is_separate_and_immutable(tmp_path):
    app = create_app(tmp_path, seed_system=True)
    with TestClient(app) as client:
        client.get('/api/v1/session')
        assert client.get('/api/v1/papers').json() == []
        papers = client.get('/api/v1/papers?library_scope=system').json()
        assert len(papers) == 24 and all(p["read_only"] for p in papers)
        assert [p["metadata"]["citation_count"] for p in papers] == sorted((p["metadata"]["citation_count"] for p in papers), reverse=True)
        system_id = papers[0]["id"]
        assert client.delete(f'/api/v1/papers/{system_id}', headers=HEADERS).status_code == 403
        assert client.post('/api/v1/papers', headers=HEADERS, data={'collection_id': 'system-ai'}, files={'file': ('bad.pdf', pdf_bytes(), 'application/pdf')}).status_code == 403
        with pytest.raises(sqlite3.IntegrityError):
            app.state.store.execute("DELETE FROM papers WHERE id=?", (system_id,))
        with pytest.raises(sqlite3.IntegrityError):
            app.state.store.execute("UPDATE collections SET scope='personal' WHERE id='system-ai'")
        assert app.state.store.paper(system_id)
        own = client.post('/api/v1/papers', headers=HEADERS, files={'file': ('own.pdf', pdf_bytes(), 'application/pdf')})
        assert own.status_code == 201 and not own.json()["read_only"]
        assert len(client.get('/api/v1/papers').json()) == 1


def test_original_database_migrates_without_losing_documents(tmp_path):
    root = tmp_path / "original"; (root / "papers").mkdir(parents=True)
    import hashlib
    content = pdf_bytes(); digest = hashlib.sha256(content).hexdigest()
    with sqlite3.connect(root / "paperpilot.sqlite3") as db:
        db.executescript("""CREATE TABLE collections(id TEXT PRIMARY KEY,name TEXT,created_at TEXT);
            CREATE TABLE papers(id TEXT PRIMARY KEY,collection_id TEXT REFERENCES collections(id),title TEXT,filename TEXT,sha256 TEXT UNIQUE,text TEXT,total_pages INTEGER,indexed_pages INTEGER,character_count INTEGER,created_at TEXT);
            CREATE TABLE chunks(id TEXT PRIMARY KEY,paper_id TEXT REFERENCES papers(id) ON DELETE CASCADE,page_start INTEGER,page_end INTEGER,section TEXT,text TEXT);
            INSERT INTO collections VALUES('library','Original','2026-01-01');""")
        db.execute("INSERT INTO papers VALUES (?,?,?,?,?,?,?,?,?,?)", ('original-paper', 'library', 'Original', 'original.pdf', digest, '[PAGE 1]\nOriginal paper text', 1, 1, 19, '2026-01-01'))
        db.execute("INSERT INTO chunks VALUES ('original-chunk','original-paper',1,1,'method','[PAGE 1]\nOriginal paper text')")
    (root / 'papers' / 'original-paper.pdf').write_bytes(content)
    store = Store(root)
    assert store.paper('original-paper')["library_scope"] == 'personal'
    assert store.chunks(['original-paper'])[0]["id"] == 'original-chunk'
    assert store.rows('PRAGMA foreign_key_check') == []
    store.execute("INSERT INTO collections(id,name,created_at,scope,owner_id) VALUES ('second','Second','2026-01-01','personal','local')")
    from server.app.library import ingest
    duplicated = ingest(store, content, 'copy.pdf', 'second')
    assert duplicated['id'] != 'original-paper' and not duplicated['duplicate']
