"""Bounded public scholarly search; never fetch arbitrary URLs or download papers."""

import asyncio
from collections import OrderedDict
from copy import deepcopy
from datetime import datetime, timezone
import json
import re
import time
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import httpx

_slots = asyncio.Semaphore(2)
_cache: OrderedDict[tuple, tuple[float, dict]] = OrderedDict()
_openalex_retry_at = 0.0
_CACHE_SECONDS = 600
_MAX_RESPONSE_BYTES = 2_000_000


def safe_link(value):
    if not isinstance(value, str):
        return None
    parsed = urlsplit(value)
    if parsed.scheme == "http" and parsed.hostname in {"arxiv.org", "export.arxiv.org"}:
        value = "https://" + value[7:]
        parsed = urlsplit(value)
    return value if parsed.scheme == "https" and parsed.hostname and not parsed.username and not parsed.password else None


def count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


async def fetch(client, url, params):
    # Streaming enforces the size limit before allocating an unbounded response.
    async with client.stream("GET", url, params=params) as response:
        response.raise_for_status()
        content = bytearray()
        async for chunk in response.aiter_bytes():
            content.extend(chunk)
            if len(content) > _MAX_RESPONSE_BYTES:
                raise ValueError("academic_response_too_large")
        return bytes(content)


async def openalex(client, query, limit, sort):
    global _openalex_retry_at
    if time.monotonic() < _openalex_retry_at:
        raise ValueError("openalex_cooldown")
    parameters = {"search": query, "per-page": limit}
    if sort == "citations":
        parameters["sort"] = "cited_by_count:desc"
    try:
        body = json.loads(await fetch(client, "https://api.openalex.org/works", parameters))
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            _openalex_retry_at = time.monotonic() + 900
        raise
    papers = []
    for work in body.get("results", [])[:limit]:
        if not isinstance(work, dict) or not work.get("display_name"):
            continue
        location = work.get("primary_location") or {}
        papers.append({"external_id": str(work.get("id", "")), "title": str(work["display_name"])[:500], "year": work.get("publication_year"), "authors": [str(a.get("author", {}).get("display_name", ""))[:200] for a in work.get("authorships", [])[:8]], "citation_count": count(work.get("cited_by_count")), "citation_source": "OpenAlex", "doi": safe_link(work.get("doi")), "url": safe_link(location.get("landing_page_url")) or safe_link(work.get("id")), "open_access": bool((work.get("open_access") or {}).get("is_oa"))})
    return papers, sort


async def arxiv(client, query, limit, sort):
    # Construct search grammar from words, rather than accepting API query syntax.
    words = re.findall(r"[^\W_]+", query, re.UNICODE)[:16]
    if not words:
        return [], "relevance"
    parameters = {"search_query": " AND ".join(f'all:"{word}"' for word in words), "start": 0, "max_results": limit, "sortBy": "relevance", "sortOrder": "descending"}
    root = ET.fromstring(await fetch(client, "https://export.arxiv.org/api/query", parameters))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    papers = []
    for entry in root.findall("a:entry", ns)[:limit]:
        identity = entry.findtext("a:id", "", ns)
        title = " ".join(entry.findtext("a:title", "", ns).split())
        if not title or not safe_link(identity) or "/abs/" not in identity:
            continue
        published = entry.findtext("a:published", "", ns)
        papers.append({"external_id": identity, "title": title[:500], "year": int(published[:4]) if published[:4].isdigit() else None, "authors": [a.findtext("a:name", "", ns)[:200] for a in entry.findall("a:author", ns)[:8]], "citation_count": None, "citation_source": None, "doi": None, "url": safe_link(identity), "open_access": True})
    return papers, "relevance"


async def crossref(client, query, limit, sort):
    parameters = {"query.bibliographic": query, "rows": limit}
    if sort == "citations":
        parameters.update({"sort": "is-referenced-by-count", "order": "desc"})
    body = json.loads(await fetch(client, "https://api.crossref.org/works", parameters))
    papers = []
    for work in (body.get("message") or {}).get("items", [])[:limit]:
        titles = work.get("title") or []
        if not titles:
            continue
        dates = (work.get("published") or {}).get("date-parts") or [[]]
        doi = safe_link("https://doi.org/" + work["DOI"]) if work.get("DOI") else None
        papers.append({"external_id": str(work.get("DOI", "")), "title": str(titles[0])[:500], "year": dates[0][0] if dates[0] else None, "authors": [" ".join(str(a.get(k, "")) for k in ("given", "family")).strip()[:200] or str(a.get("name", ""))[:200] for a in work.get("author", [])[:8]], "citation_count": count(work.get("is-referenced-by-count")), "citation_source": "Crossref", "doi": doi, "url": doi or safe_link(work.get("URL")), "open_access": False})
    return papers, sort


async def search_external(query: str, limit: int = 5, sort: str = "relevance") -> dict:
    query = query.strip()
    if not query or len(query) > 300 or sort not in {"relevance", "citations"}:
        raise ValueError("请输入 1～300 字的论文检索词。")
    limit = max(1, min(limit, 10))
    cache_key = (query.casefold(), limit, sort)
    cached = _cache.get(cache_key)
    if cached and time.monotonic() - cached[0] < _CACHE_SECONDS:
        _cache.move_to_end(cache_key)
        return {**deepcopy(cached[1]), "cached": True}
    providers = [("OpenAlex", openalex)]
    providers += [("Crossref", crossref), ("arXiv", arxiv)] if sort == "citations" else [("arXiv", arxiv), ("Crossref", crossref)]
    async with _slots, httpx.AsyncClient(timeout=httpx.Timeout(10, connect=5), follow_redirects=False, headers={"User-Agent": "PaperPilot/3.0 scholarly-metadata-search"}) as client:
        for index, (provider, search) in enumerate(providers):
            try:
                papers, applied_sort = await search(client, query, limit, sort)
                if not papers:
                    continue
            except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError, ET.ParseError):
                continue
            checked = datetime.now(timezone.utc).isoformat()
            for paper in papers:
                paper.update({"provider": provider, "checked_at": checked})
            notice = "外部发现仅提供真实元数据与原始链接，未下载、未入库、未阅读全文。"
            if index:
                notice += f" 主检索来源受限或未返回结果，已使用备用来源 {provider}。"
            if provider == "arXiv":
                notice += " arXiv 不提供引用次数；当前按相关度排序。"
            else:
                notice += f" 引用次数采用 {provider} 的记录，与谷歌学术口径不同。"
            result = {"papers": papers, "provider": provider, "checked_at": checked, "sort_applied": applied_sort, "notice": notice, "cached": False}
            _cache[cache_key] = (time.monotonic(), deepcopy(result))
            _cache.move_to_end(cache_key)
            while len(_cache) > 64:
                _cache.popitem(last=False)
            return result
    return {"papers": [], "provider": None, "error": "学术检索来源暂时不可用或没有匹配结果。请稍后重试，或使用英文标题/关键词。", "notice": "没有使用模型编造检索结果。"}
