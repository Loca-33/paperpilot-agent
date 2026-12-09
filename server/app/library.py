"""Persistent PDF ingestion and bounded retrieval over a local workspace."""

import hashlib
import re
from pathlib import PureWindowsPath

import pymupdf

from research.chunking import build_qa_chunks, split_page_texts
from research.models import PaperChunk
from research.pdf_reader import extract_pdf_text
from research.retrieval import assess_retrieval_confidence, retrieve_chunks, route_query, tokenize

from .config import MAX_INDEX_PAGES
from .storage import LOCAL_OWNER, Store, encode, now, uid


def ingest(store: Store, content: bytes, filename: str, collection_id: str) -> dict:
    collection = store.one("SELECT * FROM collections WHERE id=? AND owner_id=? AND scope='personal'", (collection_id, LOCAL_OWNER))
    if not collection:
        raise ValueError("只能上传到自己的论文库；系统论文库为只读。")
    digest = hashlib.sha256(content).hexdigest()
    existing = store.one("SELECT id FROM papers WHERE collection_id=? AND sha256=?", (collection_id, digest))
    if existing:
        return {**store.paper(existing["id"]), "duplicate": True}
    extracted = extract_pdf_text(content, max_pages=MAX_INDEX_PAGES)
    if extracted.character_count > 1_000_000:
        raise ValueError("论文文字超过当前版本的处理上限，请拆分后上传。")
    safe_name = PureWindowsPath(filename.replace("/", "\\")).name
    safe_name = re.sub(r"[\x00-\x1f]", "", safe_name)[:180] or "paper.pdf"
    with pymupdf.open(stream=content, filetype="pdf") as document:
        title = str((document.metadata or {}).get("title") or "").strip()
        outline = [{"level": level, "title": heading[:250], "page": page} for level, heading, page in document.get_toc() if 1 <= page <= extracted.analyzed_pages][:100]
    title = title[:250] if title and not title.lower().endswith((".doc", ".docx")) else safe_name.rsplit(".", 1)[0]
    chunks = build_qa_chunks(extracted.text)
    if len(chunks) > 1200:
        raise ValueError("论文分块超过当前版本的处理上限。")
    paper_id = uid()
    path = store.pdf_dir / f"{paper_id}.pdf"
    temporary = store.pdf_dir / f"{paper_id}.upload"
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
        with store.connect() as db:
            db.execute("INSERT INTO papers(id,collection_id,title,filename,sha256,text,total_pages,indexed_pages,character_count,created_at,metadata) VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
                paper_id, collection_id, title, safe_name, digest, extracted.text,
                extracted.total_pages, extracted.analyzed_pages, extracted.character_count, now(), encode({"outline": outline, "full_text_status": "full_text", "embedded_title": title}),
            ))
            db.executemany("INSERT INTO chunks VALUES (?,?,?,?,?,?)", [
                (f"{paper_id}:qa:{i:04d}", paper_id, chunk.page_start, chunk.page_end, chunk.section, chunk.text)
                for i, chunk in enumerate(chunks, 1)
            ])
    except BaseException:
        temporary.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        raise
    from .documents import get_profile
    get_profile(store, paper_id)
    return {**store.paper(paper_id), "duplicate": False}


def choose_scope(store: Store, paper_ids: list[str], collection_id: str | None, library_scope: str = "both") -> list[str]:
    papers = store.papers(collection_id, library_scope)
    if paper_ids:
        # Explicit paper selection takes precedence over collection selection.
        visible = {paper["id"] for paper in store.papers(library_scope=library_scope)}
        if any(paper_id not in visible for paper_id in paper_ids):
            raise ValueError("部分所选论文已不存在，请重新选择。")
        return list(dict.fromkeys(paper_ids))
    if len(papers) > 60:
        raise ValueError("当前基础版一次最多检索 60 篇论文，请选择较小的论文库或具体论文。")
    return [paper["id"] for paper in papers]


def _best_excerpt(chunk: PaperChunk, query: str, *, semantic=False) -> tuple[int, str]:
    terms = set(tokenize(query))
    candidates: list[tuple[float, int, str]] = []
    pages = split_page_texts(chunk.text)
    for page, text in pages.items():
        paragraphs = re.split(r"\n\s*\n", text)
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            # Keep substrings of the original text, including PDF line breaks.
            starts = list(range(0, max(1, len(paragraph) - 500), 350))
            for start in starts:
                quote = paragraph[start : start + 550].strip()
                score = len(set(tokenize(quote)) & terms) / max(1, len(terms))
                candidates.append((score, page, quote))
    if not candidates:
        return chunk.page_start, ""
    if semantic and len(candidates) > 1:
        try:
            from research.semantic import get_encoder, model_directory, query_vector
            encoder = get_encoder(str(model_directory()))
            if encoder:
                selected = sorted(candidates, key=lambda item: item[0], reverse=True)[:16]
                vectors = encoder.encode([item[2] for item in selected])
                scores = vectors @ query_vector(query, str(model_directory()))
                index = max(range(len(selected)), key=lambda i: float(scores[i]) + min(selected[i][0], .2))
                return selected[index][1], selected[index][2]
        except Exception:
            pass  # Lexical excerpts remain available if local inference fails.
    _, page, quote = max(candidates, key=lambda item: item[0])
    return page, quote


def search(store: Store, paper_ids: list[str], query: str, limit: int = 6) -> tuple[list[dict], dict]:
    rows = store.chunks(paper_ids)
    if len(rows) > 8000:
        raise ValueError("当前检索范围过大，请缩小到具体论文或较小论文库。")
    chunks = [PaperChunk(chunk_id=row["id"], page_start=row["page_start"], page_end=row["page_end"], section=row["section"], text=row["text"]) for row in rows]
    from .semantic_index import semantic_scores
    semantics, semantic_info = semantic_scores(store, rows, query)
    ranked = retrieve_chunks(chunks, query, top_k=max(12, limit), semantic_scores=semantics)
    confidence = assess_retrieval_confidence(ranked, route_query(query))
    # E5 cosine similarities have a higher baseline than normalized BM25.
    # A semantic-only candidate needs a conservative absolute floor; never
    # promote a relatively best but unrelated passage merely because it ranks first.
    semantic_only = semantics and ranked and not any(r.lexical_score > 0 or r.exact_phrase_match for r in ranked[:3])
    if semantic_only and max(semantics.values()) < 0.78:
        from dataclasses import replace
        confidence = replace(confidence, level="low", reason="语义候选未达到最低可靠性要求，请指定概念、章节或改写问题。")
    summary = {"level": confidence.level, "reason": confidence.reason, "engine": "BM25 + 本地多语言向量 + 章节意图" if semantics else "BM25 + 章节意图", "scope_papers": len(paper_ids), "semantic": semantic_info, "semantic_raw_max": max(semantics.values()) if semantics else None}
    if confidence.level == "low":
        return [], summary
    by_chunk = {row["id"]: row for row in rows}
    by_paper = {paper["id"]: paper for paper in store.papers()}
    # Keep coverage across selected documents instead of filling every slot
    # with passages from a single paper.
    ordered = []
    seen_papers = set()
    for result in ranked:
        paper_id = by_chunk[result.chunk.chunk_id]["paper_id"]
        if paper_id not in seen_papers and (result.lexical_score > 0 or (result.semantic_score or 0) >= 0.78):
            seen_papers.add(paper_id)
            ordered.append(result)
    ordered_ids = {item.chunk.chunk_id for item in ordered}
    ordered.extend(item for item in ranked if item.chunk.chunk_id not in ordered_ids)
    found = []
    for result in ordered:
        if result.lexical_score <= 0 and not result.section_relevant and (result.semantic_score or 0) < 0.78:
            continue
        paper_id = by_chunk[result.chunk.chunk_id]["paper_id"]
        page, quote = _best_excerpt(result.chunk, query, semantic=(result.semantic_score or 0) >= .78)
        full_paper = store.paper(paper_id, include_text=True)
        page_text = split_page_texts(full_paper["text"]).get(page, "")
        if not quote or quote not in page_text:
            continue
        found.append({"paper_id": paper_id, "title": by_paper[paper_id]["title"], "page": page, "quote": quote, "chunk_id": result.chunk.chunk_id, "source_match_status": "exact", "claim_support_status": "uncertain", "library_scope": by_paper[paper_id]["library_scope"], "source_kind": "pdf" if by_paper[paper_id]["full_text_status"] == "full_text" else "abstract", "has_pdf": by_paper[paper_id]["has_pdf"]})
        if len(found) >= limit:
            break
    return found, summary

