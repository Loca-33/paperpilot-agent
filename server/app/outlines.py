"""Deterministic document navigation using PDF bookmarks or stored sections."""

from research.chunking import split_page_texts


def get_outline(store, paper_id):
    paper = store.paper(paper_id)
    if not paper:
        raise ValueError("论文不存在。")
    items = paper["metadata"].get("outline", [])
    origin = "pdf_bookmarks"
    if not items:
        origin = "section_detection"
        items, seen = [], set()
        names = {"abstract": "摘要", "introduction": "引言", "method": "方法", "dataset": "数据", "experiments": "实验", "experimental_setup": "实验设置", "implementation_details": "实现细节", "results": "结果", "ablation": "消融", "conclusion": "结论", "discussion": "讨论", "references": "参考文献", "appendix": "附录"}
        for chunk in store.chunks([paper_id]):
            key = chunk["section"] or "正文"
            if key not in seen:
                items.append({"level": 1, "title": names.get(key, key), "page": chunk["page_start"]})
                seen.add(key)
    items = sorted(items, key=lambda row: row["page"])
    sections = []
    for index, item in enumerate(items):
        start = item["page"]
        level = item.get("level", 1)
        # A parent includes its subsections. Keep the boundary page because the
        # next sibling can start halfway down that page; page-level reading
        # cannot safely discard the preceding section's final paragraphs.
        next_page = next((p["page"] for p in items[index + 1:] if p.get("level", 1) <= level), paper["indexed_pages"])
        sections.append({"section_id": f"section-{index + 1:03d}", "title": item["title"], "level": level, "page_start": start, "page_end": max(start, min(paper["indexed_pages"], next_page))})
    notice = "自动章节识别可能有遗漏；页码为已入库 PDF 的物理页。父章节包含子章节，按页补读可能包含相邻章节。" if paper["full_text_status"] == "full_text" else "当前只有公开摘要或元数据；段落编号不是 PDF 页码，不能据此确认全文内容。"
    return {"paper_id": paper_id, "title": paper["title"], "origin": origin, "sections": sections, "full_text_status": paper["full_text_status"], "notice": notice}


def read_section(store, paper_id, section_id):
    outline = get_outline(store, paper_id)
    section = next((s for s in outline["sections"] if s["section_id"] == section_id), None)
    if not section:
        raise ValueError("章节编号无效，请先读取论文大纲。")
    paper = store.paper(paper_id, include_text=True)
    pages = split_page_texts(paper["text"])
    selected, used = [], 0
    for page in range(section["page_start"], section["page_end"] + 1):
        text = pages.get(page, "")
        if used + len(text) > 18000:
            break
        selected.append((page, text)); used += len(text)
    if not selected:
        selected = [(section["page_start"], pages.get(section["page_start"], "")[:18000])]
    truncated = selected[-1][0] < section["page_end"] or len(selected[-1][1]) < len(pages.get(selected[-1][0], ""))
    return {"section": section, "text": "\n\n".join(f"[PAGE {page}]\n{text}" for page, text in selected), "pages": selected, "truncated": truncated, "full_text_status": paper["full_text_status"]}
