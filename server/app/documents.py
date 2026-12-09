"""Deterministic, versioned document identity; raw system records stay immutable."""

import hashlib
import json
import re

from research.chunking import split_page_texts
from research.evidence import normalize_text
from .storage import encode, now

PROFILE_VERSION = "document-profile-v1"
TYPE_NAMES = {"lecture": "课程讲义", "survey": "综述", "technical_report": "技术报告", "research_paper": "研究论文", "unknown": "普通文档"}


def build_profile(paper: dict) -> dict:
    metadata = paper.get("metadata") or {}
    original = paper.get("original_title") or paper["title"]
    embedded = metadata.get("embedded_title", original)
    pages = split_page_texts(paper.get("text", ""))
    first = pages.get(1, next(iter(pages.values()), ""))[:6000]
    lines = [re.sub(r"\s+", " ", line).strip() for line in first.splitlines() if line.strip()]
    title_lines = [line for line in lines[:14] if 8 <= len(line) <= 220 and not re.match(r"(?i)^(?:arxiv|https?://|www\.|prof\.?|with content|copyright|©|\d{4}\b|[a-z]{2,5}\d{3}\b|ta:)", line)]
    specific = next((line for line in title_lines if re.search(r"(?i)^(?:introduction to |lecture\b|tutorial\b)|导论|绪论|课程", line)), "")
    body_title = specific or (title_lines[0] if title_lines else "")
    title_in_body = bool(normalize_text(embedded)) and normalize_text(embedded) in normalize_text(first)
    conflict = bool(embedded and body_title and not title_in_body and normalize_text(embedded) != normalize_text(body_title))
    readonly = paper.get("library_scope") == "system"
    display = original
    source = "catalog" if readonly else "metadata"
    if not readonly and conflict and specific:
        display, source = specific, "first_page"
    override = metadata.get("display_title_override")
    if override and not readonly:
        display, source = str(override)[:250], "user"
    outline = metadata.get("outline") or []
    combined = (display + "\n" + first[:3500]).casefold()
    if re.search(r"(?i)\b(?:csc|cs|stat|math|ece)\s?\d{3}\b|\blecture\b|课程|讲义", first) or (paper.get("total_pages", 0) >= 8 and len(paper.get("text", "")) / max(1, paper.get("indexed_pages", 1)) < 1100 and len(outline) >= paper.get("indexed_pages", 1) / 2):
        kind = "lecture"
    elif re.search(r"\bsurvey\b|\breview of\b|综述", display.casefold()):
        kind = "survey"
    elif re.search(r"technical report|技术报告", display.casefold()):
        kind = "technical_report"
    elif any(term in combined for term in ("abstract", "introduction", "摘要", "experiments", "propose")):
        kind = "research_paper"
    else:
        kind = "unknown"
    warnings = []
    if conflict and not readonly:
        warnings.append("PDF 内嵌标题与首页不一致；展示标题已优先使用明确的首页标题，也可手动修正。" if source == "first_page" else "PDF 内嵌标题与首页可能不一致，请核对或修正展示标题。")
    status = metadata.get("full_text_status", paper.get("full_text_status", "full_text"))
    if status != "full_text":
        warnings.append("当前只有摘要或元数据，不能据此确认完整论文的实验设置。")
    revision = hashlib.sha256(encode([paper.get("sha256", ""), PROFILE_VERSION, display, kind]).encode()).hexdigest()
    return {"version": PROFILE_VERSION, "revision": revision, "display_title": display[:250], "metadata_title": str(embedded)[:250], "body_title": body_title[:250], "title_source": source, "title_conflict": conflict and not readonly, "document_type": kind, "type_label": TYPE_NAMES[kind], "language": "zh" if len(re.findall(r"[\u4e00-\u9fff]", first)) > 100 else "en", "full_text_status": status, "indexed_pages": paper.get("indexed_pages", 0), "total_pages": paper.get("total_pages", 0), "warnings": warnings, "outline_preview": [i["title"] for i in outline[:12]]}


def get_profile(store, paper_id: str, *, refresh=False) -> dict:
    paper = store.paper(paper_id, include_text=True)
    if not paper:
        raise ValueError("论文不存在。")
    identity = hashlib.sha256(encode([paper["sha256"], paper["metadata"].get("display_title_override"), PROFILE_VERSION]).encode()).hexdigest()
    cached = store.one("SELECT * FROM document_profiles WHERE paper_id=?", (paper_id,))
    if cached and not refresh and cached["revision"] == identity and cached["version"] == PROFILE_VERSION:
        return json.loads(cached["payload"])
    profile = build_profile(paper)
    store.execute("INSERT INTO document_profiles VALUES (?,?,?,?,?) ON CONFLICT(paper_id) DO UPDATE SET revision=excluded.revision,version=excluded.version,payload=excluded.payload,updated_at=excluded.updated_at", (paper_id, identity, PROFILE_VERSION, encode(profile), now()))
    return profile


def refresh_personal_profiles(store):
    for paper in store.papers(library_scope="personal"):
        get_profile(store, paper["id"])
