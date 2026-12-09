"""Offline regressions for real fragmented tool streams and task reliability."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from miiflow_agent import Message
from openai.types.chat import ChatCompletionChunk

from server.app.provider import DeepSeekModelClient, ModelRequestError
from server.app.stream_protocol import ToolCallAccumulator, StreamProtocolError
from tests.test_platform import (ModelFixture, HEADERS, configured, conversation,
                                 start, wait_run, pdf_bytes)
from server.app.main import create_app
from fastapi.testclient import TestClient


def delta(arguments, *, index=0, call_id=None, name=None):
    return {"index": index, **({"id": call_id} if call_id else {}),
            "function": {**({"name": name} if name else {}), "arguments": arguments}}


def test_arguments_at_every_split_and_interleaved_calls():
    raw = json.dumps({"query": '中文、换行\n与引号 "test" 和 \\ 路径'}, ensure_ascii=False)
    for split in range(len(raw) + 1):
        calls = ToolCallAccumulator()
        snapshot = calls.accept([delta(raw[:split], call_id="a", name="search_evidence")])
        calls.accept([delta('{"paper_id":', index=1, call_id="b", name="get_paper_outline")])
        calls.accept([delta(raw[split:])])
        calls.accept([delta('"p"}', index=1)])
        finished = calls.finalize()
        assert json.loads(finished[0]["function"]["arguments"])["query"].startswith("中文")
        assert finished[1]["id"] == "b"
        assert snapshot[0]["function"]["arguments"] == raw[:split]


@pytest.mark.parametrize("raw", ['{"query":', '[]', 'null'])
def test_invalid_arguments_are_never_executed(raw):
    calls = ToolCallAccumulator()
    calls.accept([delta(raw, call_id="a", name="search_evidence")])
    with pytest.raises(StreamProtocolError) as caught:
        calls.finalize()
    assert caught.value.code == "invalid_tool_arguments"


class StreamGateway:
    model = "deepseek-flash"
    failure = None

    def __init__(self, parts):
        self.parts, self.closed = parts, False

    async def stream(self, *args):
        try:
            for item in self.parts:
                yield ChatCompletionChunk.model_validate({"id": "s", "object": "chat.completion.chunk", "created": 1, "model": self.model, **item})
        finally:
            self.closed = True


def choice(content=None, calls=None, finish=None):
    return {"choices": [{"index": 0, "delta": {"content": content, "tool_calls": calls}, "finish_reason": finish}]}


def test_adapter_preserves_text_usage_and_closes_on_cancel():
    async def check():
        gateway = StreamGateway([choice("先输出"), choice(calls=[delta('{"q":', call_id="c", name="search")]), choice(calls=[delta('"你好"}')]), choice(finish="tool_calls"), {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}])
        stream = DeepSeekModelClient(gateway).astream_chat([Message.user("test")])
        assert (await anext(stream)).delta == "先输出"
        chunks = [item async for item in stream]
        assert json.loads(gateway.pending_calls[0]["function"]["arguments"]) == {"q": "你好"}
        assert chunks[-1].usage.total_tokens == 15 and gateway.closed
        gateway = StreamGateway([choice("草稿"), choice("下一段"), choice(finish="stop")])
        stream = DeepSeekModelClient(gateway).astream_chat([Message.user("test")])
        await anext(stream)
        await stream.aclose()
        assert gateway.closed
    asyncio.run(check())


@pytest.mark.parametrize("parts,code", [
    ([choice("draft"), choice(finish="length")], "output_truncated"),
    ([choice("draft")], "incomplete_stream"),
    ([choice(calls=[delta('{', call_id="c", name="search")]), choice(finish="tool_calls")], "invalid_tool_arguments"),
])
def test_adapter_distinguishes_failure_causes(parts, code):
    async def check():
        gateway = StreamGateway(parts)
        with pytest.raises(ModelRequestError) as caught:
            _ = [item async for item in DeepSeekModelClient(gateway).astream_chat([Message.user("test")])]
        assert caught.value.code == code and gateway.closed
    asyncio.run(check())


class FragmentFixture(ModelFixture):
    parallel = False

    async def handle(self, request):
        response = await super().handle(request)
        if not json.loads(request.content).get("stream") or response.status_code != 200:
            return response
        events = []
        for line in response.text.splitlines():
            if not line.startswith("data: {"):
                continue
            item = json.loads(line[6:])
            calls = item.get("choices", [{}])[0].get("delta", {}).get("tool_calls") if item.get("choices") else None
            if calls:
                call = calls[0]
                raw = call["function"]["arguments"]
                if self.parallel:
                    from tests.test_platform import data_payload
                    body = json.loads(request.content)
                    paper_id = data_payload(body['messages'][0]['content'])['papers'][0]['id']
                    other = json.dumps({'paper_id': paper_id})
                for offset in range(0, len(raw), 3):
                    fragment = delta(raw[offset:offset + 3], call_id=call["id"] if offset == 0 else None, name=call["function"]["name"] if offset == 0 else None)
                    events.append({**item, "choices": [{"index": 0, "delta": {"tool_calls": [fragment]}, "finish_reason": None}]})
                    if self.parallel:
                        midpoint = len(other) // 2
                        if offset == 0:
                            events.append({**item, 'choices': [{'index': 0, 'delta': {'tool_calls': [delta(other[:midpoint], index=1, call_id='call-outline', name='get_paper_outline')]}, 'finish_reason': None}]})
                        elif offset == 3:
                            events.append({**item, 'choices': [{'index': 0, 'delta': {'tool_calls': [delta(other[midpoint:], index=1)]}, 'finish_reason': None}]})
            else:
                events.append(item)
        return httpx.Response(200, text="".join("data: " + json.dumps(item) + "\n\n" for item in events) + "data: [DONE]\n\n", headers={"content-type": "text/event-stream"})


@pytest.mark.parametrize('parallel', [False, True])
def test_real_miiflow_executes_fragmented_tool_and_retains_wire_id(tmp_path, parallel):
    fixture = FragmentFixture()
    fixture.parallel = parallel
    app = create_app(tmp_path, fixture.gateway, seed_system=False)
    with TestClient(app) as client:
        client.get("/api/v1/session"); configured(client)
        paper = client.post("/api/v1/papers", headers=HEADERS, files={"file": ("paper.pdf", pdf_bytes(), "application/pdf")}).json()
        cid = conversation(client)
        run = start(client, cid, "What is the training dataset?", source_mode="papers", paper_ids=[paper["id"]]).json()
        result = wait_run(client, run["id"])
        assert result["status"] == "completed", result
        invocations = app.state.store.rows("SELECT * FROM tool_invocations WHERE run_id=?", (run["id"],))
        assert any(i["id"] == "call-search" and i["status"] == "ok" for i in invocations)
        if parallel:
            assert any(i['id'] == 'call-outline' and i['status'] == 'ok' for i in invocations)
        answer = client.get(f"/api/v1/conversations/{cid}").json()["messages"][-1]
        assert answer["metadata"]["evidence_coverage"] == 1
        events = client.get(f"/api/v1/runs/{run['id']}/events").text
        assert "event: token" in events and "event: tool_succeeded" in events


def test_sdk_required_argument_failure_is_visible_and_not_fulfilled(tmp_path):
    class InvalidFixture(FragmentFixture):
        async def handle(self, request):
            response = await super().handle(request)
            if json.loads(request.content).get('stream') and '"tool_calls"' in response.text:
                # Preserve valid wire JSON but omit the required query field.
                text = response.text
                chunks = []
                for line in text.splitlines():
                    if line.startswith('data: {'):
                        chunk = json.loads(line[6:])
                        calls = chunk.get('choices', [{}])[0].get('delta', {}).get('tool_calls') if chunk.get('choices') else None
                        if calls:
                            if calls[0].get('id'):
                                calls[0]['function']['arguments'] = '{}'
                            else:
                                continue
                        chunks.append(chunk)
                return httpx.Response(200, text=''.join('data: '+json.dumps(c)+'\n\n' for c in chunks)+'data: [DONE]\n\n', headers={'content-type':'text/event-stream'})
            return response
    fixture = InvalidFixture(); app = create_app(tmp_path, fixture.gateway, seed_system=False)
    with TestClient(app) as client:
        client.get('/api/v1/session'); configured(client)
        paper = client.post('/api/v1/papers', headers=HEADERS, files={'file': ('paper.pdf', pdf_bytes(), 'application/pdf')}).json()
        cid = conversation(client)
        run = start(client, cid, 'What is the training dataset?', source_mode='papers', paper_ids=[paper['id']]).json()
        result = wait_run(client, run['id'])
        assert result['outcome'] != 'fulfilled'
        assert any(t['error_code'] == 'tool_validation_failed' for t in result['tools'])


def test_saved_artifact_survives_later_model_failure(tmp_path):
    class FailingFixture(ModelFixture):
        async def handle(self, request):
            body = json.loads(request.content)
            if body.get('stream') and any(m['role'] == 'tool' for m in body['messages']):
                return httpx.Response(503, json={'error': {'message': 'upstream failed'}})
            return await super().handle(request)
    fixture = FailingFixture(); app = create_app(tmp_path, fixture.gateway, seed_system=False)
    with TestClient(app) as client:
        client.get('/api/v1/session'); configured(client)
        cid = conversation(client)
        run = start(client, cid, 'TOOL: 设计实验', source_mode='general').json()
        result = wait_run(client, run['id'])
        assert result['status'] == 'failed' and result['outcome'] == 'partial'
        answer = client.get(f'/api/v1/conversations/{cid}').json()['messages'][-1]
        assert answer['metadata']['unverified']
        artifact = answer['metadata']['artifacts'][0]
        assert artifact['kind'] == 'plan'
        assert client.get('/api/v1/artifacts/'+artifact['id']).status_code == 200
