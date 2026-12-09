"""Bounded, objective-aware page reading and deterministically located quotations."""

import re
from research.chunking import split_page_texts
from research.retrieval import tokenize
from .documents import get_profile
from .outlines import get_outline


def excerpts(text, query="", limit=2, max_chars=900):
    terms = set(tokenize(query))
    candidates = []
    # Sliding windows cover paragraph middles as well as first-page prefixes.
    for start in range(0, len(text), 650):
        raw = text[start:start + max_chars]
        quote = raw.strip()
        if quote:
            score = len(set(tokenize(quote)) & terms)
            candidates.append((score, start + len(raw) - len(raw.lstrip()), quote))
    return [(start, quote) for _, start, quote in sorted(candidates, key=lambda x: (-x[0], x[1]))[:limit]]


def planning_context(store, paper_id, goal):
    paper = store.paper(paper_id, include_text=True)
    if not paper:
        raise ValueError("论文不存在。")
    profile = get_profile(store, paper_id)
    outline = get_outline(store, paper_id)
    terms = set(tokenize(goal + " method algorithm application task evaluation classification regression training"))
    ranked = sorted(outline["sections"], key=lambda s: (-len(set(tokenize(s["title"])) & terms), s["page_start"]))
    selected = {1}
    for section in ranked[:4]:
        selected.update(range(section["page_start"], min(section["page_end"], section["page_start"] + 1) + 1))
    pages = split_page_texts(paper["text"])
    sources, used = [], 0
    for page in sorted(selected):
        for offset, quote in excerpts(pages.get(page, ""), goal, 2):
            if used + len(quote) > 12000:
                break
            sources.append({"paper_id": paper_id, "title": profile["display_title"], "page": page, "quote": quote, "char_start": offset, "char_end": offset + len(quote), "chunk_id": f"{paper_id}:page:{page}", "claim_support_status": "uncertain"})
            used += len(quote)
        if len(sources) >= 10:
            break
    return {"profile": profile, "sources": sources[:10], "covered_pages": sorted({s["page"] for s in sources}), "notice": "仅阅读目标相关片段；讲义按概念验证设计实验，未明确提供的配置均应作为建议。"}


def locate_quote(store, paper_id, quote, page_hint=0):
    if not quote.strip() or len(quote) > 2500:
        raise ValueError("待定位引文应为 1～2500 字。")
    paper = store.paper(paper_id, include_text=True)
    if not paper:
        raise ValueError("论文不存在。")
    pages = split_page_texts(paper["text"])
    order = ([page_hint] if page_hint in pages else []) + [p for p in pages if p != page_hint]
    # Whitespace-tolerant matching still returns a contiguous original substring.
    pattern = r"\s*".join(re.escape(part) for part in re.split(r"\s+", quote.strip()))
    for page in order:
        text = pages[page]
        offset = text.find(quote.strip())
        match = re.search(pattern, text) if offset < 0 else None
        if offset >= 0 or match:
            start, end = (offset, offset + len(quote.strip())) if offset >= 0 else match.span()
            return {"paper_id": paper_id, "title": paper["title"], "page": page, "quote": text[start:end], "char_start": start, "char_end": end, "chunk_id": f"{paper_id}:page:{page}", "claim_support_status": "uncertain"}
    return None
