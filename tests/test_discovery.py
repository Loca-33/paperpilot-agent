"""External discovery uses real provider protocols and never invents fallback data."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from server.app import discovery
from server.app.runtime import review_answer


@pytest.fixture
def external_transport(monkeypatch):
    client_type = httpx.AsyncClient
    discovery._cache.clear()
    monkeypatch.setattr(discovery, "_openalex_retry_at", 0.0)
    monkeypatch.setattr(discovery, "_slots", asyncio.Semaphore(2))

    def install(handler):
        monkeypatch.setattr(discovery.httpx, "AsyncClient", lambda **kwargs: client_type(transport=httpx.MockTransport(handler), **kwargs))
    return install


def test_openalex_preserves_zero_citations_and_caches(external_transport):
    calls = []
    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"results": [{"id": "https://openalex.org/W1", "display_name": "Real record", "publication_year": 2024, "cited_by_count": 0, "authorships": [], "primary_location": {"landing_page_url": "javascript:alert(1)"}}]})
    external_transport(handle)
    async def execute():
        first = await discovery.search_external("ReAct")
        second = await discovery.search_external("react")
        assert first["provider"] == "OpenAlex"
        assert first["papers"][0]["citation_count"] == 0
        assert first["papers"][0]["url"] == "https://openalex.org/W1"
        assert second["cached"] and len(calls) == 1
    asyncio.run(execute())


def test_rate_limit_uses_arxiv_and_cools_down_primary(external_transport):
    hosts = []
    def handle(request):
        hosts.append(request.url.host)
        if request.url.host == "api.openalex.org":
            return httpx.Response(429)
        assert request.url.host == "export.arxiv.org"
        return httpx.Response(200, text='<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2210.03629v3</id><title>ReAct: Synergizing Reasoning and Acting</title><published>2022-10-06T00:00:00Z</published><author><name>Shunyu Yao</name></author></entry></feed>')
    external_transport(handle)
    async def execute():
        result = await discovery.search_external("ReAct reasoning")
        assert result["provider"] == "arXiv" and "备用来源" in result["notice"]
        paper = result["papers"][0]
        assert paper["citation_count"] is None and paper["citation_source"] is None
        assert paper["url"] == "https://arxiv.org/abs/2210.03629v3"
        assert paper["year"] == 2022
        await discovery.search_external("different query")
        assert hosts.count("api.openalex.org") == 1
    asyncio.run(execute())


@pytest.mark.parametrize("sort", ["relevance", "citations"])
def test_crossref_fallback_retains_its_own_citation_source(external_transport, sort):
    hosts = []
    def handle(request):
        hosts.append(request.url.host)
        if request.url.host != "api.crossref.org":
            return httpx.Response(503)
        if sort == "citations":
            assert request.url.params["sort"] == "is-referenced-by-count"
        return httpx.Response(200, json={"message": {"items": [{"DOI": "10.123/example", "title": ["A real metadata record"], "published": {"date-parts": [[2020]]}, "is-referenced-by-count": 37, "author": [{"given": "Ada", "family": "Researcher"}]}]}})
    external_transport(handle)
    result = asyncio.run(discovery.search_external("retrieval", sort=sort))
    assert result["provider"] == "Crossref" and result["sort_applied"] == sort
    assert result["papers"][0]["citation_source"] == "Crossref"
    assert result["papers"][0]["citation_count"] == 37
    assert result["papers"][0]["doi"] == "https://doi.org/10.123/example"
    if sort == "citations":
        assert hosts == ["api.openalex.org", "api.crossref.org"]


def test_all_sources_unavailable_returns_no_fabricated_papers(external_transport):
    external_transport(lambda request: httpx.Response(503))
    result = asyncio.run(discovery.search_external("nothing available"))
    assert result["papers"] == [] and result["provider"] is None and result["error"]


def test_malformed_and_oversized_source_responses_fail_closed(external_transport, monkeypatch):
    monkeypatch.setattr(discovery, "_MAX_RESPONSE_BYTES", 100)
    external_transport(lambda request: httpx.Response(200, content=b"x" * 101))
    result = asyncio.run(discovery.search_external("bounded search"))
    assert result["papers"] == [] and result["error"]


def test_papers_only_generated_artifact_is_accessible_without_free_text_citation():
    markdown = "# 论文分析\n\n## 原文证据\n> Keyword retrieval is the baseline."
    store = SimpleNamespace(artifact=lambda artifact_id: {"markdown": markdown} if artifact_id == "report-001" else None)
    tools = SimpleNamespace(sources={}, external_papers=[], artifacts=[{"id": "report-001", "kind": "analysis"}], store=store)
    events = []
    answer, metadata = asyncio.run(review_answer("Uncited model prose must not become a paper fact.", tools, "papers", lambda name, data: events.append((name, data))))
    assert metadata["basis"] == "artifact"
    assert answer == markdown
    assert "".join(data["text"] for name, data in events if name == "token") == markdown
