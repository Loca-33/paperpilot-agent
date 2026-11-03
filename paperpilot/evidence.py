"""Programmatic verification for model-proposed paper evidence."""

import re
import unicodedata
from difflib import SequenceMatcher

from .chunking import split_page_texts
from .models import Evidence, EvidenceDraft, PaperChunk


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = (
        normalized.replace("ﬁ", "fi")
        .replace("ﬂ", "fl")
        .replace("ﬀ", "ff")
        .replace("ﬃ", "ffi")
        .replace("ﬄ", "ffl")
        .replace("\u00ad", "")
    )
    normalized = normalized.replace("‐", "-").replace("–", "-").replace("—", "-")
    # PDF text extraction often splits one word across a visual line break.
    normalized = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip().casefold()


def _fuzzy_contains(quote: str, page_text: str, threshold: float = 0.78) -> bool:
    if not quote or not page_text:
        return False
    matcher = SequenceMatcher(None, quote, page_text, autojunk=False)
    longest = matcher.find_longest_match(0, len(quote), 0, len(page_text)).size
    return longest / max(1, len(quote)) >= threshold


def _resolve_chunk_id(
    draft: EvidenceDraft,
    chunks: list[PaperChunk],
) -> str:
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    proposed = by_id.get(draft.chunk_id)
    if proposed and proposed.page_start <= draft.page <= proposed.page_end:
        return proposed.chunk_id

    normalized_quote = normalize_text(draft.quote)
    page_candidates = [
        chunk for chunk in chunks if chunk.page_start <= draft.page <= chunk.page_end
    ]
    for chunk in page_candidates:
        if normalized_quote and normalized_quote in normalize_text(chunk.text):
            return chunk.chunk_id
    return page_candidates[0].chunk_id if page_candidates else ""


def verify_evidence(
    drafts: list[EvidenceDraft],
    paper_text: str,
    chunks: list[PaperChunk],
) -> list[Evidence]:
    """Verify that every quote exists on the cited PDF page."""

    pages = split_page_texts(paper_text)
    verified: list[Evidence] = []
    seen: set[tuple[int, str, str]] = set()

    for draft in drafts:
        normalized_quote = normalize_text(draft.quote)
        normalized_claim = normalize_text(draft.claim)
        identity = (draft.page, normalized_quote, normalized_claim)
        if identity in seen:
            continue
        seen.add(identity)

        page_text = normalize_text(pages.get(draft.page, ""))
        if normalized_quote and normalized_quote in page_text:
            status = "verified_exact"
        elif _fuzzy_contains(normalized_quote, page_text):
            status = "verified_fuzzy"
        else:
            status = "unverified"

        verified.append(
            Evidence(
                id=f"EV-{len(verified) + 1:03d}",
                page=draft.page,
                claim=draft.claim.strip(),
                chunk_id=_resolve_chunk_id(draft, chunks),
                quote=draft.quote.strip(),
                verification_status=status,
                evidence_type="paper_fact",
            )
        )
    return verified


def evidence_status_counts(evidence: list[Evidence]) -> dict[str, int]:
    counts = {
        "verified_exact": 0,
        "verified_fuzzy": 0,
        "unverified": 0,
    }
    for item in evidence:
        counts[item.verification_status] += 1
    return counts
