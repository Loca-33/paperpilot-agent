"""Task, profile, citation coverage and persistent-vector regressions."""

import asyncio
from types import SimpleNamespace

import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient

from research import semantic
from research.models import PaperChunk
from research.retrieval_evidence import EvidenceQuery, rank_excerpts
from server.app import library, semantic_index
from server.app.answer_review import audit_answer
from server.app.main import create_app
from server.app.retrieval_query import retrieval_query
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

    old_version = "multilingual-e5-small-q8-761b726-v1"
    old_chunk = store.chunks([a["id"]])[0]
    store.execute(
        "INSERT INTO semantic_vectors VALUES (?,?,?,?)",
        (old_chunk["id"], old_version, "old-index", bytes(semantic.VECTOR_DIMENSION * 4)),
    )

    class Encoder:
        calls = 0

        def encode_chunks(self, texts):
            self.calls += 1
            vectors = np.zeros((2, semantic.VECTOR_DIMENSION), dtype=np.float32)
            vectors[0, 0] = vectors[1, 1] = 1
            return [vectors.copy() for _ in texts]

    encoder = Encoder()
    semantic_index.index_pending(store, encoder=encoder)
    calls = encoder.calls
    semantic_index.index_pending(store, encoder=encoder)
    assert encoder.calls == calls
    monkeypatch.setattr(semantic_index.semantic, 'available', lambda: True)
    target = np.eye(1, semantic.VECTOR_DIMENSION, k=1, dtype=np.float32)[0]
    monkeypatch.setattr(semantic_index.semantic, 'query_vector', lambda *args: target)
    rows = store.chunks([a['id']])
    scores, info = semantic_index.semantic_scores(Store(tmp_path), rows, '训练数据')
    assert info['available'] and set(scores) == {r['id'] for r in rows}
    assert set(scores.values()) == {1.0}
    assert not (set(scores) & {r['id'] for r in store.chunks([b['id']])})
    assert store.one("SELECT text_hash FROM semantic_vectors WHERE chunk_id=? AND model_version=?", (old_chunk["id"], old_version)) == {"text_hash": "old-index"}


def test_semantic_token_windows_cover_the_whole_long_chunk(monkeypatch):
    encoder = semantic.Encoder.__new__(semantic.Encoder)
    encoder.passage_prefix_length = 3
    prefix, suffix = [0, 46692, 12], [2]
    body = list(range(1000, 1880))
    captured = []

    def tokenize_passage(texts):
        assert texts == ["passage: Body"]
        return [SimpleNamespace(ids=prefix + body + suffix)]

    def capture(sequences):
        captured.extend(sequences)
        return np.zeros((len(sequences), semantic.VECTOR_DIMENSION), dtype=np.float32)

    encoder.tokenizer = SimpleNamespace(encode_batch=tokenize_passage)
    monkeypatch.setattr(encoder, "_encode_token_batches", capture)
    groups = encoder.encode_chunks(["[PAGE 15]\nBody"])
    assert len(groups) == 1 and len(groups[0]) > 1
    assert set().union(*(set(ids[3:-1]) for ids in captured)) == set(body)
    assert all(len(ids) <= semantic.MAX_INPUT_TOKENS and ids[:3] == prefix and ids[-1:] == suffix for ids in captured)
    assert all(set(a[3:-1]) & set(b[3:-1]) for a, b in zip(captured, captured[1:]))


def test_excerpt_selection_keeps_long_tail_and_score_table_header():
    body = "Neutral background information. " * 34 + "The majority-class baseline has a macro-F1 of 0.17."
    chunk = PaperChunk(chunk_id="r", page_start=3, page_end=3, section="results", text="[PAGE 3]\n" + body)
    question = EvidenceQuery.from_text("多数类基线的宏平均 F1 分数是多少？")
    ranked = rank_excerpts(chunk, question, semantic=False, section_relevant=True)
    assert "0.17" in ranked[0].quote and ranked[0].quote in body

    table = "Method          Macro-F1          Accuracy\n\nTF-IDF          0.87          0.88\n\nMajority-class baseline          0.17          0.33"
    ranked = rank_excerpts(chunk.model_copy(update={"text": "[PAGE 3]\n" + table}), question, semantic=False, section_relevant=True)
    assert ranked[0].quote == table
    wrong_method = chunk.model_copy(update={"text": "[PAGE 3]\nThe TF-IDF model scores 0.87 in macro-F1."})
    assert all(item.level == "medium" for item in rank_excerpts(wrong_method, question, semantic=False, section_relevant=True))


def test_retrieval_gate_ignores_page_markers_and_distinguishes_hardware_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(semantic_index, "semantic_scores", lambda store, rows, query: ({}, {"available": False}))
    store = Store(tmp_path)
    pdf = pymupdf.open()
    for text in (
        "Document introduction about an experimental benchmark. This text describes the research design.",
        "GPU model, peak GPU memory, and wall-clock timing are not reported.",
        "The test set contains 24 tickets. All experiments can run on a CPU.",
    ):
        pdf.new_page().insert_text((40, 60), text)
    paper = library.ingest(store, pdf.tobytes(), "benchmark.pdf", "library")
    pdf.close()
    hits, summary = library.search(store, [paper["id"]], "GPU 3")
    assert summary["level"] != "high"
    assert all(hit["page"] != 3 for hit in hits)
    hardware = PaperChunk(chunk_id="device", page_start=1, page_end=1, text="[PAGE 1]\nThe GPU 3090 was used for training.")
    partial_number = EvidenceQuery.from_text("GPU 3?")
    assert all(hit.level == "medium" for hit in rank_excerpts(hardware, partial_number, semantic=False, section_relevant=True))

    hits, summary = library.search(store, [paper["id"]], "论文报告了哪个 GPU 型号和峰值显存？")
    assert summary["level"] == "medium"
    assert summary["fields"] == {"GPU 型号": "not_reported", "峰值显存": "not_reported"}
    assert hits and all(hit["page"] == 2 and "not reported" in hit["quote"] for hit in hits)
    source = hits[0]
    assert source["char_start"] == 0 and source["char_end"] == len(source["quote"])

    hits, summary = library.search(store, [paper["id"]], "这篇文章真的使用了 RTX 4090 吗？")
    assert summary["level"] == "low" and not hits

    body = "Experiments ran on an NVIDIA A100 GPU. Peak GPU memory usage was 18 GB."
    chunk = PaperChunk(chunk_id="hardware", page_start=1, page_end=1, text="[PAGE 1]\n" + body)
    question = EvidenceQuery.from_text("What GPU model and peak GPU memory did the experiments use?")
    ranked = rank_excerpts(chunk, question, semantic=False, section_relevant=True)
    assert ranked[0].fields == {"GPU 型号": "found", "峰值显存": "found"}
    assert not EvidenceQuery.from_text("论文如何降低峰值显存？").fields
    assert [field.name for field in EvidenceQuery.from_text("What GPU memory was used?").fields] == ["显存"]
    generic = chunk.model_copy(update={"text": "[PAGE 1]\nWe used a GPU for the benchmark."})
    assert not rank_excerpts(generic, question, semantic=False, section_relevant=True)


def test_short_paper_followups_reuse_only_same_scope_and_the_missing_subject():
    def turn(text, paper, *, mode="papers"):
        return {"role": "user", "content": text, "metadata": {"retrieval_scope": {"source_mode": mode, "paper_ids": [paper]}}}

    history = [turn("TF-IDF 模型的 macro-F1 是多少？", "paper-a")]
    assert retrieval_query("那基线呢？", history, ["paper-a"]) == "那基线呢 macro-F1"
    assert retrieval_query("And the baseline?", history, ["paper-a"]) == "And the baseline macro-F1"
    assert retrieval_query("它的准确率呢？", history, ["paper-a"]) == "它的准确率呢 TF-IDF"
    assert retrieval_query("那基线呢？", history, ["paper-b"]) == "那基线呢？"
    assert retrieval_query("用的哪种划分？", history, ["paper-a"]) == "用的哪种划分？"
    unrelated = history + [turn("论文讨论了哪些局限？", "paper-a")]
    assert retrieval_query("那基线呢？", unrelated, ["paper-a"]) == "那基线呢？"
    legacy = [
        {"role": "user", "content": "模型的 accuracy 怎么样？", "metadata": {}},
        {"role": "assistant", "content": "", "metadata": {"task": {"paper_ids": ["paper-a"]}}},
    ]
    assert retrieval_query("那基线呢？", legacy, ["paper-a"]) == "那基线呢 accuracy"


def test_paper_run_records_scope_and_uses_followup_query(tmp_path, monkeypatch):
    fixture = ModelFixture()
    app = create_app(tmp_path, fixture.gateway, seed_system=False)
    calls = []
    real_search = library.search

    def record(store, paper_ids, query, limit):
        calls.append((paper_ids, query))
        return real_search(store, paper_ids, query, limit)

    monkeypatch.setattr(library, "search", record)
    with TestClient(app) as client:
        client.get("/api/v1/session")
        configured(client)
        originals = [
            library.ingest(app.state.store, pdf_bytes(title), f"{title}.pdf", "library")["id"]
            for title in ("First study", "Second study")
        ]
        cid = conversation(client)
        for i, (paper_id, question) in enumerate((
            (originals[0], "模型的 macro-F1 是多少？"),
            (originals[0], "那基线呢？"),
            (originals[1], "那基线呢？"),
        )):
            run = start(client, cid, question, source_mode="papers", paper_ids=[paper_id], request_id=f"retrieval-followup-{i}").json()
            assert wait_run(client, run["id"])["status"] == "completed"
        assert calls[0] == ([originals[0]], "模型的 macro-F1 是多少？")
        assert ([originals[0]], "那基线呢 macro-F1") in calls
        assert [query for ids, query in calls if ids == [originals[1]]] == ["那基线呢？"]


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
