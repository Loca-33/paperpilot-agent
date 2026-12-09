"""Task, profile, citation coverage and persistent-vector regressions."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from server.app import library, semantic_index
from server.app.answer_review import audit_answer
from server.app.main import create_app
from server.app.schemas import AnswerReview, ReviewDecision
from server.app.storage import Store
from server.app.task_router import route_task, goal_outcome
from server.app.tool_runtime import ToolRunner
from server.app.tools import ResearchTools
from tests.test_platform import (
    ModelFixture, HEADERS, configured, conversation, data_payload, pdf_bytes,
    read_run_events, start, wait_run,
)


def lecture_pdf():
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((50, 65), 'CSC380: Principles of Data Science\nIntroduction to Machine Learning\nLecture notes\nSupervised learning: MNIST image classification.\nTraining uses a training split, cross entropy loss and SGD.\nEvaluation uses held-out test accuracy.')
    doc.set_metadata({"title": "CSC535: Probabilistic Graphical Models"})
    doc.set_toc([[1, "Introduction to Machine Learning", 1]])
    result = doc.tobytes(); doc.close(); return result


def test_lecture_profile_light_plan_and_title_override_preserve_pdf(tmp_path):
    fixture = ModelFixture(); app = create_app(tmp_path, fixture.gateway, seed_system=False)
    with TestClient(app) as client:
        client.get('/api/v1/session'); configured(client)
        original = lecture_pdf()
        paper = client.post('/api/v1/papers', headers=HEADERS, files={"file": ('lecture.pdf', original, 'application/pdf')}).json()
        assert paper['title'] == 'Introduction to Machine Learning'
        profile = client.get(f"/api/v1/papers/{paper['id']}/profile").json()
        assert profile['document_type'] == 'lecture' and profile['title_conflict']
        cid = conversation(client)
        run = start(client, cid, '设计简单复现实验', paper_ids=[paper['id']]).json()
        outcome = wait_run(client, run['id'])
        assert outcome['status'] == 'completed' and outcome['task_type'] == 'experiment_plan'
        artifacts = client.get(f"/api/v1/papers/{paper['id']}/artifacts").json()
        assert {a['kind'] for a in artifacts} == {'plan'}  # No full analysis first.
        assert len(fixture.requests) == 1
        assert 'Lecture notes' in str(fixture.requests[0])
        archive = client.get(f"/api/v1/artifacts/{artifacts[0]['id']}/download?format=zip")
        assert archive.status_code == 200 and archive.content.startswith(b'PK')
        assert len(fixture.requests) == 1
        renamed = client.patch(f"/api/v1/papers/{paper['id']}", headers=HEADERS, json={"name": '机器学习课程讲义'}).json()
        assert renamed['title'] == '机器学习课程讲义'
        assert client.get(f"/api/v1/papers/{paper['id']}/file").content == original


def test_plan_followups_reuse_the_previous_plan_and_stream_a_new_report(tmp_path):
    fixture = ModelFixture()
    app = create_app(tmp_path, fixture.gateway, seed_system=False)
    with TestClient(app) as client:
        client.get("/api/v1/session")
        configured(client)
        paper = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("study.pdf", pdf_bytes(), "application/pdf")}).json()
        cid = conversation(client)

        first = start(client, cid, "请为这篇论文设计一个实验", paper_ids=[paper["id"]]).json()
        assert wait_run(client, first["id"])["task_type"] == "experiment_plan"
        previous = app.state.store.messages(cid)[-1]["metadata"]["artifacts"][0]

        for index, question in enumerate(("重新给我实验，更简单", "更简单一点"), 2):
            revision = start(client, cid, question, paper_ids=[paper["id"]], request_id=f"offline-revision-{index:03}").json()
            result = wait_run(client, revision["id"])
            assert result["status"] == "completed" and result["task_type"] == "experiment_plan"
            answer = app.state.store.messages(cid)[-1]
            new_card, = answer["metadata"]["artifacts"]
            assert new_card["kind"] == "plan" and new_card["id"] != previous["id"]
            assert new_card["paper_id"] == paper["id"]
            prompt = data_payload(fixture.requests[-1]["messages"][-1]["content"])
            assert prompt["previous_plan"]["reproduction_goal"] == app.state.store.artifact(previous["id"])["payload"]["reproduction_goal"]
            chunks = [data["text"] for _, name, data in read_run_events(client, revision["id"]) if name == "token"]
            assert len(chunks) > 1 and "".join(chunks) == answer["content"]
            report = client.get(f"/api/v1/artifacts/{new_card['id']}/download?format=md")
            assert report.status_code == 200 and report.text == answer["content"]
            previous = new_card

        assert len(fixture.requests) == 3


def test_quote_cut_at_a_pdf_line_hyphen_is_still_exact():
    document = {
        "text": "[PAGE 1]\nThe method uses open-\nsource tools.\n",
        "metadata": {}, "library_scope": "personal", "has_pdf": True, "full_text_status": "full_text",
    }
    store = SimpleNamespace(paper=lambda paper_id, **kwargs: document)
    tools = ResearchTools(store, SimpleNamespace(), ["paper"], lambda *_: None)
    candidate = {"paper_id": "paper", "page": 1, "quote": "The method uses open-"}

    assert tools.remember(candidate)["source_match_status"] == "exact"
    with pytest.raises(ValueError, match="引用未能"):
        tools.remember({**candidate, "quote": "The method uses closed-source software."})


def test_claim_cannot_borrow_another_claims_evidence():
    async def structured(*args, **kwargs):
        return AnswerReview(decisions=[ReviewDecision(reference_id='C001', status='supported', reason='原文支持')])
    tools = SimpleNamespace(gateway=SimpleNamespace(structured=structured), sources={'S1': {'id': 'S1', 'quote': 'The training dataset is Dataset A.', 'source_match_status': 'exact'}})
    _, metadata = asyncio.run(audit_answer('训练数据是 Dataset A。[S1]\n学习率为 0.01。', tools, 'papers', lambda *_: None))
    assert metadata['supported_claims'] == 1 and metadata['total_claims'] == 2
    assert metadata['evidence_coverage'] == .5
    assert metadata['support_status'] == 'partially_supported'
    assert metadata['claims'][1]['claim_support_status'] == 'unsupported'


def test_parallel_duplicate_writes_are_executed_once(tmp_path):
    runner = ToolRunner(Store(tmp_path), SimpleNamespace(), lambda *_: None)
    count = 0
    async def action():
        nonlocal count
        count += 1
        await asyncio.sleep(.01)
        return {'note': {'id': 'n'}}
    async def check():
        await asyncio.gather(*(runner.run('save_research_note', '保存', action, {'title': 'same'}) for _ in range(2)))
    asyncio.run(check())
    assert count == 1
    assert [r['cached'] for r in runner.results] == [False, True]
    assert len({r['tool_call_id'] for r in runner.results}) == 2


def test_reference_metadata_save_dedup_and_remove(tmp_path):
    with TestClient(create_app(tmp_path, seed_system=False)) as client:
        client.get('/api/v1/session')
        record = {'provider': 'arXiv', 'external_id': '1234.5678', 'title': 'A real search result fixture', 'url': 'javascript:alert(1)'}
        first = client.post('/api/v1/references', headers=HEADERS, json=record)
        assert first.status_code == 201 and first.json()['url'] is None
        second = client.post('/api/v1/references', headers=HEADERS, json=record)
        assert first.json()['id'] == second.json()['id']
        assert len(client.get('/api/v1/references').json()) == 1
        assert client.get('/api/v1/papers').json() == []
        assert client.delete('/api/v1/references/' + first.json()['id'], headers=HEADERS).status_code == 204
        assert client.get('/api/v1/references').json() == []


def test_reference_tool_rejects_invented_record(tmp_path):
    tools = ResearchTools(Store(tmp_path), SimpleNamespace(), [], lambda *_: None)
    tools.register('general')
    result = asyncio.run(tools.invoke('save_external_reference', {'provider': 'arXiv', 'external_id': 'invented'}))
    assert result['status'] == 'failed'
    assert not tools.store.rows('SELECT * FROM external_references')


def test_goal_requires_the_requested_artifact_or_operation():
    task = route_task('设计一个实验', 'general', [], requested='experiment_plan')
    assert goal_outcome(task, {}, [])[0] == 'failed'
    assert goal_outcome(task, {'artifacts': [{'kind': 'plan'}]}, [])[0] == 'fulfilled'
    task = route_task('找论文', 'auto', [], requested='external_search')
    assert goal_outcome(task, {}, [])[0] == 'failed'
    assert route_task('比较所选论文', 'papers', ['p'], ['p']).needs_input
    assert not route_task('比较 RAG 与微调', 'general', []).needs_input
    assert route_task('给我论文中的复现实验结果', 'papers', ['p'], ['p']).kind == 'qa'
    assert route_task('给我实验结果', 'papers', ['p'], ['p'], after_plan=True).kind == 'qa'
    assert route_task('更简单一点', 'papers', ['p'], ['p']).kind == 'qa'
    assert route_task('更简单一点', 'papers', ['p'], ['p'], requested='qa', after_plan=True).kind == 'qa'


def test_vectors_are_persistent_and_search_scope_is_enforced(tmp_path, monkeypatch):
    store = Store(tmp_path)
    a = library.ingest(store, pdf_bytes(), 'a.pdf', 'library')
    b = library.ingest(store, pdf_bytes('Other Paper'), 'b.pdf', 'library')
    class Encoder:
        calls = 0
        def encode(self, texts):
            self.calls += 1
            result = np.zeros((len(texts), 384), dtype=np.float32); result[:, 0] = 1
            return result
    encoder = Encoder()
    semantic_index.index_pending(store, encoder=encoder)
    calls = encoder.calls
    semantic_index.index_pending(store, encoder=encoder)
    assert encoder.calls == calls
    monkeypatch.setattr(semantic_index.semantic, 'available', lambda: True)
    monkeypatch.setattr(semantic_index.semantic, 'query_vector', lambda *args: encoder.encode(['q'])[0])
    rows = store.chunks([a['id']])
    scores, info = semantic_index.semantic_scores(Store(tmp_path), rows, '训练数据')
    assert info['available'] and set(scores) == {r['id'] for r in rows}
    assert not (set(scores) & {r['id'] for r in store.chunks([b['id']])})


def test_weak_semantic_only_candidates_cannot_bypass_confidence_gate(tmp_path, monkeypatch):
    store = Store(tmp_path); paper = library.ingest(store, pdf_bytes(), 'a.pdf', 'library')
    monkeypatch.setattr(semantic_index, 'semantic_scores', lambda store, rows, query: ({r['id']: .74 for r in rows}, {'available': True}))
    hits, confidence = library.search(store, [paper['id']], '拜占庭帝国的海军和农业')
    assert not hits and confidence['level'] == 'low'


def test_long_section_cursor_does_not_skip_the_rest_of_its_page(tmp_path):
    store = Store(tmp_path); paper = library.ingest(store, pdf_bytes(), 'a.pdf', 'library')
    store.execute('UPDATE papers SET text=? WHERE id=?', ('[PAGE 1]\n' + 'Long text. ' * 2000, paper['id']))
    tools = ResearchTools(store, SimpleNamespace(), [paper['id']], lambda *_: None)
    tools.register()
    result = asyncio.run(tools.invoke('read_paper_section', {'paper_id': paper['id'], 'section_id': 'section-001'}))
    assert result['status'] == 'ok'
    assert result['data']['truncated']
    assert result['data']['next_cursor'] == {'page_start': 1, 'char_start': 18000}


def test_platform_metrics_separate_fulfillment_from_process_completion():
    from evals.platform_metrics import summarize_runs
    assert summarize_runs([])['tool_success_rate'] is None
    result = summarize_runs([
        {'status': 'completed', 'outcome': 'failed', 'expected_artifact_kind': 'plan', 'tools': [{'status':'no_match'}]},
        {'status': 'completed', 'outcome': 'fulfilled', 'expected_artifact_kind': 'plan', 'artifacts': [{'kind':'plan'}], 'tools': [{'status':'ok'}], 'latency_seconds': 3},
    ])
    assert result['run_fulfillment_rate'] == result['expected_artifact_rate'] == .5
    assert result['tool_no_match_rate'] == .5 and result['recorded_latency_cases'] == 1
