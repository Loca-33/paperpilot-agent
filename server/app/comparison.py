"""Evidence-backed, per-paper comparison with explicit protocol differences."""

import hashlib

from research.chunking import format_chunks_for_prompt
from research.evidence import normalize_text, verify_source_evidence
from research.models import EvidenceDraft, PaperChunk
from research.prompt_security import guarded_system_prompt, untrusted_document_block

from .analysis import experiment_table
from .storage import encode
from .workflows.contracts import ComparisonExtraction
from .workflows.analysis_graph import verify_support


async def compare(store, gateway, paper_ids, focus, emit, force_refresh=False):
    if not 2 <= len(set(paper_ids)) <= 6:
        raise ValueError("请选择 2～6 篇不同论文进行比较。")
    papers = [store.paper(p, include_text=True) for p in dict.fromkeys(paper_ids)]
    if any(p is None for p in papers):
        raise ValueError("部分论文不存在。")
    from .documents import get_profile
    key = hashlib.sha256(encode(["comparison-v3", [(p["id"], p["sha256"], get_profile(store, p["id"])["revision"]) for p in papers], focus, gateway.model]).encode()).hexdigest()
    cached = store.one("SELECT id FROM artifacts WHERE cache_key=? AND kind='comparison' AND owner_id='local' ORDER BY created_at DESC LIMIT 1", (key,))
    if cached and not force_refresh:
        return store.artifact(cached["id"])
    contexts, chunks_by_paper = [], {}
    for paper in papers:
        chunks = [PaperChunk(chunk_id=r["id"], page_start=r["page_start"], page_end=r["page_end"], section=r["section"], text=r["text"]) for r in store.chunks([paper["id"]])]
        chunks_by_paper[paper["id"]] = chunks
        prioritized = sorted(chunks, key=lambda c: (c.section not in {"method", "experiments", "results", "experimental_setup", "dataset", "abstract"}, c.page_start))
        selected, used = [], 0
        for chunk in prioritized:
            if used + len(chunk.text) <= 12000:
                selected.append(chunk); used += len(chunk.text)
        contexts.append({"paper_id": paper["id"], "title": paper["title"], "full_text_status": paper["full_text_status"], "chunks": format_chunks_for_prompt(selected)})
    emit("status", {"message": "正在逐篇提取比较字段，并检查实验协议差异"})
    system = guarded_system_prompt("对给定论文逐篇提取可比较信息，每个 paper_id 必须恰好出现一次。只依据给定文本，不能将一篇论文的事实归给另一篇。每篇方法说明最多 150 字，最多两条关键 evidence；结果表最多三行，每行附原文。数据划分、指标、测试协议未说明时保留未知，不能因为数值更大就判断更好。当前任务是有来源的并列比较。")
    with gateway.operation_budget(5):
        response = await gateway.structured(ComparisonExtraction, system, "比较重点：" + focus[:1500] + "\n" + untrusted_document_block("comparison_papers", contexts), max_tokens=16384)
        entries = {p.paper_id: p for p in response.papers if p.paper_id in paper_ids}
        evidence, records = [], []
        for index, paper in enumerate(papers, 1):
            extracted = entries.get(paper["id"])
            record = extracted.model_dump() if extracted else {"paper_id": paper["id"], "method_summary": "", "datasets": [], "metrics": [], "protocol": "", "limitations": [], "results": [], "evidence": []}
            drafts = [EvidenceDraft.model_validate(e) for e in record.pop("evidence", [])]
            drafts += [EvidenceDraft.model_validate(r["evidence"]) for r in record["results"] if r.get("evidence")]
            verified = verify_source_evidence(drafts[:4], paper["text"], chunks_by_paper[paper["id"]])
            for item in verified:
                value = item.model_dump(); value["id"] = f"C{index}-{item.id}"
                value.update({"paper_id": paper["id"], "title": paper["title"], "full_text_status": paper["full_text_status"]})
                evidence.append(value)
            record.update({"title": paper["title"], "full_text_status": paper["full_text_status"], "extraction_missing": extracted is None})
            records.append(record)
        evidence = await verify_support(gateway, evidence)
    for record in records:
        own = [e for e in evidence if e["paper_id"] == record["paper_id"]]
        for row in record["results"]:
            draft = row.pop("evidence", None)
            related = next((e for e in own if draft and e["claim"] == draft["claim"]), None)
            located = bool(related and any(c.isdigit() for c in row["value"]) and normalize_text(row["value"]).replace("%", "") in normalize_text(related["quote"]).replace("%", ""))
            row.update({"page": related["page"] if related else None, "claim_support_status": related["claim_support_status"] if related and located else "uncertain", "evidence_id": related["id"] if related else None, "numeric_value_located": located})
    differences = []
    def known(value):
        if isinstance(value, list):
            return bool(value) and all(known(v) for v in value)
        text = normalize_text(str(value or ""))
        return bool(text) and text not in {"未说明", "未找到", "未知", "无", "unknown", "n/a", "not reported", "not specified", "not stated"}
    for label, field in [("数据集", "datasets"), ("指标", "metrics"), ("实验协议/划分", "protocol")]:
        values = [encode(p.get(field)) for p in records]
        if any(not known(p.get(field)) for p in records):
            differences.append(label + "存在未说明项目，不能确认完全一致。")
        elif len(set(values)) > 1:
            differences.append(label + "存在差异，应先对齐再解释结果数值。")
        else:
            differences.append(label + "的已提取描述一致，仍需核对完整评估条件。")
    data = {"paper_ids": [p["id"] for p in papers], "papers": records, "evidence": evidence, "focus": focus, "protocol_differences": differences, "numeric_ranking_allowed": False, "scope_notice": "每篇资料受选入片段和入库页码限制。仅摘要条目不代表完整论文；缺少统一评估协议时不自动判定优劣。"}
    def cell(value):
        return str(value or "未说明").replace("|", "\\|").replace("\n", " ")
    table = ["| 论文 | 方法 | 数据集 | 指标 | 协议/划分 |", "| --- | --- | --- | --- | --- |"]
    table.extend("| " + " | ".join(cell(v) for v in [p["title"], p["method_summary"], "、".join(p["datasets"]), "、".join(p["metrics"]), p["protocol"]]) + " |" for p in records)
    md = ["# 论文专项比较", "> " + data["scope_notice"], "\n".join(table)]
    md.append("## 协议检查\n" + "\n".join("- " + d for d in differences))
    for p in records:
        md.append("## " + p["title"] + "\n" + (experiment_table(p["results"]) if p["results"] else "当前片段未提取到可核对的结果数值。"))
    source_names = {"exact": "原文精确匹配", "fuzzy": "原文近似匹配，需核对", "not_found": "未能定位原文"}
    support_names = {"supported": "直接支持", "partial": "部分支持", "unsupported": "不支持该结论", "uncertain": "尚无法确认"}
    for e in evidence:
        location = f"PDF 第 {e['page']} 页" if e["full_text_status"] == "full_text" else "公开摘要 / 元数据段落"
        md.append(f"### {e['title']} · {location}\n{e['claim']}\n\n> " + e["quote"].replace("\n", "\n> ") + f"\n\n来源：{source_names[e['source_match_status']]}；结论支持：{support_names[e['claim_support_status']]}。")
    result = store.add_artifact("comparison", "所选论文 · 专项比较", data, "\n\n".join(md), cache_key=key)
    return store.artifact(result["id"])
