"""Claim-level QA review: unmatched facts cannot borrow another fact's citation."""

import re

from research.prompt_security import guarded_system_prompt, untrusted_document_block
from .schemas import AnswerReview
from .provider import OperationBudgetExceeded


def split_claims(answer, source_ids, *, mode="papers"):
    claims = []
    kind = "paper_fact"
    for line in answer.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            kind = "proposal" if re.search(r"建议|计划|方案|背景|通用|假设", line) else "paper_fact"
            continue
        if re.fullmatch(r"[|:\-\s]+", line) or line.startswith(">"):
            continue
        # Keep citations with the preceding sentence, including `结论。[S1]`.
        text = re.sub(r"([。！？.!?])\s*((?:\[S\d+\]\s*)+)", r"\2\1", line)
        pieces = re.split(r"(?<=[。！？])\s*|(?<=[.!?])\s+(?=[A-Z])", text)
        for piece in pieces:
            piece = re.sub(r"^(?:[-*+] |\d+[.)、]\s*)", "", piece).strip()
            if len(piece) < 3:
                continue
            refs = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", piece)))
            category = "paper_fact" if refs else "proposal" if re.match(r"建议|可以考虑|假设|预计|推荐", piece) else kind
            if category != "paper_fact":
                continue
            ids = [r for r in refs if r in source_ids]
            claims.append({"claim_id": f"C{len(claims) + 1:03d}", "text": piece, "source_ids": ids, "claim_support_status": "uncertain" if ids else "unsupported", "claim_support_reason": "等待语义核验。" if ids else "该结论没有关联本轮可定位的原文引用。"})
    return claims


async def audit_answer(answer, tools, mode, emit):
    requested = list(dict.fromkeys(re.findall(r"\[(S\d+)\]", answer)))
    valid = [key for key in requested if key in tools.sources][:24]
    invalid = [key for key in requested if key not in valid]
    for key in invalid:
        answer = answer.replace(f"[{key}]", "[引用不可用]")
    sources = [dict(tools.sources[key]) for key in valid]
    claims = split_claims(answer, set(valid), mode=mode)
    by_id = {s["id"]: s for s in sources}
    pending = [{"reference_id": c["claim_id"], "answer_passages": c["text"][:1600], "quote": "\n".join(by_id[s]["quote"] for s in c["source_ids"][:3])[:3500]} for c in claims if c["source_ids"]][:24]
    if pending:
        emit("status", {"message": "正在逐条核对回答结论与原文支持关系"})
        try:
            review = await tools.gateway.structured(AnswerReview, guarded_system_prompt("逐条核对 answer_passages 是否由 quote 支持。每个 reference_id 是独立结论编号，不能借用其他结论的证据。supported=全部直接支持，partial=部分支持，unsupported=不支持，uncertain=无法判断。返回每个编号的决定和简短中文理由。"), untrusted_document_block("claim_review", pending), max_tokens=6144)
            decisions = {d.reference_id: d for d in review.decisions}
        except (ValueError, OperationBudgetExceeded):
            decisions = {}
        for claim in claims:
            if claim["source_ids"]:
                decision = decisions.get(claim["claim_id"])
                claim.update(claim_support_status=decision.status if decision else "uncertain", claim_support_reason=decision.reason if decision else "本轮未完成该结论的语义核验，请人工检查。")
    for source in sources:
        linked = [c for c in claims if source["id"] in c["source_ids"]]
        statuses = [c["claim_support_status"] for c in linked]
        source["claim_support_status"] = "supported" if statuses and all(s == "supported" for s in statuses) else "partial" if any(s in {"supported", "partial"} for s in statuses) else "unsupported" if statuses and all(s == "unsupported" for s in statuses) else "uncertain"
        source["claim_support_reason"] = "；".join(dict.fromkeys(c["claim_support_reason"] for c in linked))[:600]
    supported = sum(c["claim_support_status"] == "supported" for c in claims)
    total = len(claims)
    status = "supported" if total and supported == total else "partially_supported" if any(c["claim_support_status"] in {"supported", "partial"} for c in claims) else "needs_review" if sources else "insufficient"
    notice = f"逐条结论核验：{supported}/{total} 条获得直接支持。背景解释与实验建议不属于论文实测结论。"
    if invalid:
        notice += " 未能定位的引用编号已移除。"
    if mode == "papers" and sources and not any(c["claim_support_status"] in {"supported", "partial"} for c in claims):
        answer = "找到了相关原文，但本次回答与引文的支持关系尚未通过核验，暂不输出未经支持的论文结论。请查看原文或调整问题。"
    return answer, {"sources": sources, "basis": "paper" if mode == "papers" else "mixed", "notice": notice, "claims": claims, "supported_claims": supported, "total_claims": total, "evidence_coverage": supported / total if total else 0.0, "support_status": status}
