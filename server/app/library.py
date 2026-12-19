"""Persistent PDF ingestion and bounded retrieval over a local workspace."""

import hashlib
import re
from pathlib import PureWindowsPath

import pymupdf

from research.chunking import build_qa_chunks, split_page_texts
from research.models import PaperChunk
from research.pdf_reader import extract_pdf_text
from research.retrieval import retrieve_chunks, tokenize
from research.retrieval_evidence import EvidenceQuery, SEMANTIC_FLOOR, rank_excerpts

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


def _retrieval_summary(found, question):
    if not found:
        return "low", "当前检索范围内没有找到可定位且能用于回答的原文。", {
            field.name: "unconfirmed" for field in question.fields
        }
    fields = {}
    for field in question.fields:
        states = {excerpt.fields.get(field.name) for _, excerpt in found}
        fields[field.name] = (
            "found" if "found" in states else "not_reported" if "not_reported" in states else "unconfirmed"
        )
    if fields and any(status != "found" for status in fields.values()):
        return "medium", "部分所问字段缺少明确取值，或原文直接说明未报告。请依据所列引文逐项回答。", fields
    if any(excerpt.level == "high" for _, excerpt in found):
        return "high", "实际引文命中问题关键内容，请逐条核验结论与原文的支持关系。", fields
    return "medium", "找到了相关原文，请结合引文判断问题的每一项是否有依据。", fields


def search(store: Store, paper_ids: list[str], query: str, limit: int = 6) -> tuple[list[dict], dict]:
    rows = store.chunks(paper_ids)
    if len(rows) > 8000:
        raise ValueError("当前检索范围过大，请缩小到具体论文或较小论文库。")
    chunks = [PaperChunk(chunk_id=row["id"], page_start=row["page_start"], page_end=row["page_end"], section=row["section"], text=row["text"]) for row in rows]
    from .semantic_index import semantic_scores
    semantics, semantic_info = semantic_scores(store, rows, query)
    ranked = retrieve_chunks(chunks, query, top_k=max(12, limit), semantic_scores=semantics)
    question = EvidenceQuery.from_text(query)
    by_chunk = {row["id"]: row for row in rows}
    papers, pages = {}, {}
    candidates = []
    for result in ranked:
        paper_id = by_chunk[result.chunk.chunk_id]["paper_id"]
        allow_semantic = (result.semantic_score or 0.0) >= SEMANTIC_FLOOR
        if result.lexical_score <= 0 and not allow_semantic and not question.route.broad_question:
            continue
        excerpts = rank_excerpts(result.chunk, question, semantic=allow_semantic, section_relevant=result.section_relevant)
        if not excerpts:
            continue
        if paper_id not in papers:
            papers[paper_id] = store.paper(paper_id, include_text=True)
            if papers[paper_id]:
                pages[paper_id] = split_page_texts(papers[paper_id]["text"])
        paper = papers[paper_id]
        if not paper:
            continue
        for excerpt in excerpts[:3]:
            page_text = pages[paper_id].get(excerpt.page, "")
            offset = page_text.find(excerpt.quote)
            if offset < 0:
                continue
            source = {
                "paper_id": paper_id, "title": paper["title"], "page": excerpt.page, "quote": excerpt.quote,
                "chunk_id": result.chunk.chunk_id, "char_start": offset, "char_end": offset + len(excerpt.quote),
                "source_match_status": "exact", "claim_support_status": "uncertain", "library_scope": paper["library_scope"],
                "source_kind": "pdf" if paper["full_text_status"] == "full_text" else "abstract",
                "has_pdf": paper["has_pdf"],
            }
            candidates.append((source, excerpt, result.score))

    candidates.sort(key=lambda item: -(item[1].score + item[2]))
    preferred = set()
    if 1 < len(paper_ids) <= limit:
        # Preserve coverage on small multi-paper selections using only eligible quotations.
        first_per_paper = {}
        for index, (source, _, _) in enumerate(candidates):
            first_per_paper.setdefault(source["paper_id"], index)
        preferred.update(first_per_paper.values())
    for field in question.fields:
        matches = [(i, excerpt.fields[field.name]) for i, (_, excerpt, _) in enumerate(candidates) if field.name in excerpt.fields]
        if matches:
            best = next((i for i, status in matches if status == "found"), matches[0][0])
            preferred.add(best)
    candidates = [candidates[i] for i in sorted(preferred)] + [
        item for i, item in enumerate(candidates) if i not in preferred
    ]
    found = []
    positions = {}
    for source, excerpt, _ in candidates:
        if len(found) >= max(0, limit):
            break
        page_key = (source["paper_id"], source["page"])
        start, end = source["char_start"], source["char_end"]
        intervals = positions.setdefault(page_key, [])
        if any(other_start <= start and end <= other_end for other_start, other_end in intervals):
            continue
        intervals.append((start, end))
        found.append((source, excerpt))
    level, reason, fields = _retrieval_summary(found, question)
    summary = {
        "level": level, "reason": reason, "fields": fields,
        "engine": "BM25 + 本地多语言向量 + 章节意图" if semantics else "BM25 + 章节意图",
        "scope_papers": len(paper_ids), "semantic": semantic_info,
        "semantic_raw_max": max(semantics.values()) if semantics else None,
    }
    return [source for source, _ in found], summary

