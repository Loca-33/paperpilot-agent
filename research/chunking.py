"""Page-aware section detection and prioritized chunk selection."""

import re
from collections.abc import Iterable

from .models import PaperChunk


_PAGE_PATTERN = re.compile(r"(?m)^\[PAGE\s+(\d+)\]\s*$")

_SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("abstract", re.compile(r"^abstract$", re.I)),
    ("introduction", re.compile(r"^(?:introduction|overview)$", re.I)),
    ("related_work", re.compile(r"^(?:related work|prior work|literature review)$", re.I)),
    ("background", re.compile(r"^(?:background|preliminaries|preliminary)$", re.I)),
    (
        "experimental_setup",
        re.compile(r"^(?:experimental setup|experiment setup|evaluation setup)$", re.I),
    ),
    (
        "implementation_details",
        re.compile(
            r"^(?:implementation details?|training details?|implementation|training setup)$",
            re.I,
        ),
    ),
    ("ablation", re.compile(r"^(?:ablation(?: study| studies)?|ablation analysis)$", re.I)),
    ("dataset", re.compile(r"^(?:datasets?|data|data setup)$", re.I)),
    (
        "experiments",
        re.compile(r"^(?:experiments?|experimental evaluation|evaluation)$", re.I),
    ),
    ("results", re.compile(r"^(?:results?|main results?|quantitative results?)$", re.I)),
    (
        "method",
        re.compile(
            r"^(?:method|methods|methodology|approach|proposed method|model|framework|materials and methods)$",
            re.I,
        ),
    ),
    ("discussion", re.compile(r"^(?:discussion|analysis|limitations?)$", re.I)),
    ("conclusion", re.compile(r"^(?:conclusion|conclusions|concluding remarks)$", re.I)),
    ("references", re.compile(r"^(?:references|bibliography)$", re.I)),
    ("appendix", re.compile(r"^(?:appendix|appendices|supplementary material)$", re.I)),
]

_GROUP_SECTIONS = {
    "论文概览": {"abstract", "introduction", "conclusion"},
    "方法": {"related_work", "background", "method", "discussion"},
    "实验": {
        "dataset",
        "experiments",
        "experimental_setup",
        "implementation_details",
        "ablation",
        "results",
        "appendix",
    },
}

_GROUP_BUDGETS = {
    "论文概览": 45_000,
    "方法": 60_000,
    "实验": 80_000,
    "补充内容": 35_000,
}


def split_page_texts(text: str) -> dict[int, str]:
    """Return page-number-to-text mapping from ``[PAGE N]`` markers."""

    matches = list(_PAGE_PATTERN.finditer(text))
    pages: dict[int, str] = {}
    for index, match in enumerate(matches):
        page = int(match.group(1))
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        pages[page] = text[start:end].strip()
    return pages


def strip_page_markers(text: str) -> str:
    """Remove structural page labels from text used for retrieval scoring."""
    return _PAGE_PATTERN.sub("\n", text).strip()


def detect_section_heading(line: str) -> str | None:
    """Map a likely section-heading line to a canonical section name."""

    candidate = " ".join(line.strip().split())
    if not candidate or len(candidate) > 90:
        return None
    candidate = re.sub(
        r"^(?:(?:\d+(?:\.\d+)*)|(?:[IVXLC]+))[\s.、:-]+",
        "",
        candidate,
        flags=re.I,
    ).strip(" .:—–-")
    for section, pattern in _SECTION_PATTERNS:
        if pattern.fullmatch(candidate):
            return section
    return None


def _split_long_segment(text: str, max_characters: int) -> list[str]:
    if len(text) <= max_characters:
        return [text]
    pieces: list[str] = []
    remaining = text
    while len(remaining) > max_characters:
        split_at = remaining.rfind("\n", 0, max_characters)
        if split_at < max_characters // 2:
            split_at = max_characters
        pieces.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def build_paper_chunks(
    text: str,
    max_chunk_characters: int = 12_000,
) -> list[PaperChunk]:
    """Detect sections page by page and merge adjacent segments into chunks."""

    pages = split_page_texts(text)
    segments: list[tuple[int, str | None, str]] = []
    current_section: str | None = None

    for page, page_text in pages.items():
        buffer: list[str] = []

        def flush() -> None:
            segment_text = "\n".join(buffer).strip()
            if segment_text:
                for piece in _split_long_segment(segment_text, max_chunk_characters):
                    segments.append((page, current_section, piece))

        for line in page_text.splitlines():
            detected = detect_section_heading(line)
            if detected is not None:
                flush()
                buffer.clear()
                current_section = detected
            buffer.append(line)
        flush()

    chunks: list[PaperChunk] = []
    pending_section: str | None = None
    pending_start = 0
    pending_end = 0
    pending_parts: list[str] = []
    pending_length = 0

    def flush_chunk() -> None:
        nonlocal pending_section, pending_start, pending_end, pending_parts, pending_length
        if not pending_parts:
            return
        chunks.append(
            PaperChunk(
                chunk_id=f"chunk-{len(chunks) + 1:03d}",
                page_start=pending_start,
                page_end=pending_end,
                section=pending_section,
                text="\n\n".join(pending_parts),
            )
        )
        pending_section = None
        pending_start = 0
        pending_end = 0
        pending_parts = []
        pending_length = 0

    for page, section, segment_text in segments:
        labelled = f"[PAGE {page}]\n{segment_text}"
        same_section = pending_parts and section == pending_section
        fits = pending_length + len(labelled) <= max_chunk_characters
        if pending_parts and (not same_section or not fits):
            flush_chunk()
        if not pending_parts:
            pending_section = section
            pending_start = page
        pending_end = page
        pending_parts.append(labelled)
        pending_length += len(labelled)
    flush_chunk()
    return chunks


def readable_window_spans(
    text: str,
    max_characters: int,
    overlap_characters: int,
) -> list[tuple[int, int]]:
    """Return readable overlapping windows without changing the source text."""

    if len(text) <= max_characters:
        return [(0, len(text))]

    spans: list[tuple[int, int]] = []
    start = 0
    minimum_window = max(300, max_characters // 2)
    while start < len(text):
        hard_end = min(len(text), start + max_characters)
        end = hard_end
        if hard_end < len(text):
            lower_bound = start + minimum_window
            candidates = [
                text.rfind("\n\n", lower_bound, hard_end),
                text.rfind("\n", lower_bound, hard_end),
                text.rfind(". ", lower_bound, hard_end),
                text.rfind("。", lower_bound, hard_end),
            ]
            readable_end = max(candidates)
            if readable_end > lower_bound:
                end = readable_end + (2 if text[readable_end : readable_end + 2] == ". " else 1)
        if end <= start:
            end = hard_end
        spans.append((start, end))
        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap_characters)
        newline = text.find("\n", next_start, min(end, next_start + 160))
        start = newline + 1 if newline >= 0 else next_start
    return spans


def _page_at_offset(
    matches: list[re.Match[str]],
    offset: int,
    default_page: int,
) -> int:
    page = default_page
    for match in matches:
        if match.start() > offset:
            break
        page = int(match.group(1))
    return page


def build_qa_chunks(
    text: str,
    max_chunk_characters: int = 2_400,
    overlap_characters: int = 280,
) -> list[PaperChunk]:
    """Build a fine-grained, overlapping index used only by paper Q&A.

    The original ``build_paper_chunks`` output remains unchanged for the
    Stage A/B/C analysis pipeline.  Q&A uses smaller windows so paraphrases,
    individual results, and short evidence passages are easier to retrieve.
    """

    if max_chunk_characters < 500:
        raise ValueError("问答分块长度不能小于 500 个字符。")
    if overlap_characters < 0 or overlap_characters >= max_chunk_characters:
        raise ValueError("问答分块重叠长度必须大于等于 0 且小于分块长度。")

    source_chunks = build_paper_chunks(text)
    qa_chunks: list[PaperChunk] = []
    for source in source_chunks:
        page_matches = list(_PAGE_PATTERN.finditer(source.text))
        for start, end in readable_window_spans(
            source.text,
            max_characters=max_chunk_characters,
            overlap_characters=overlap_characters,
        ):
            window = source.text[start:end].strip()
            if not window:
                continue
            page_start = _page_at_offset(page_matches, start, source.page_start)
            page_end = _page_at_offset(
                page_matches,
                max(start, end - 1),
                page_start,
            )
            if not _PAGE_PATTERN.match(window):
                window = f"[PAGE {page_start}]\n{window}"
            qa_chunks.append(
                PaperChunk(
                    chunk_id=f"qa-chunk-{len(qa_chunks) + 1:04d}",
                    page_start=page_start,
                    page_end=page_end,
                    section=source.section,
                    text=window,
                )
            )
    return qa_chunks


def _select_with_budget(
    chunks: Iterable[PaperChunk],
    budget: int,
) -> tuple[list[PaperChunk], bool]:
    selected: list[PaperChunk] = []
    used = 0
    limited = False
    for chunk in chunks:
        if used + len(chunk.text) <= budget:
            selected.append(chunk)
            used += len(chunk.text)
        else:
            limited = True
    return selected, limited


def group_chunks_for_extraction(
    chunks: list[PaperChunk],
) -> tuple[list[tuple[str, list[PaperChunk]]], bool]:
    """Group chunks by purpose and apply a separate cost budget to each group."""

    grouped: dict[str, list[PaperChunk]] = {
        "论文概览": [],
        "方法": [],
        "实验": [],
        "补充内容": [],
    }
    for chunk in chunks:
        if chunk.section == "references":
            continue
        target = "补充内容"
        for group_name, sections in _GROUP_SECTIONS.items():
            if chunk.section in sections:
                target = group_name
                break
        grouped[target].append(chunk)

    result: list[tuple[str, list[PaperChunk]]] = []
    any_limited = False
    for group_name, group_chunks in grouped.items():
        selected, limited = _select_with_budget(
            group_chunks,
            _GROUP_BUDGETS[group_name],
        )
        if selected:
            result.append((group_name, selected))
        any_limited = any_limited or limited
    return result, any_limited


def format_chunks_for_prompt(chunks: list[PaperChunk]) -> str:
    return "\n\n".join(
        f"[CHUNK {chunk.chunk_id} | SECTION {chunk.section or 'unknown'} | "
        f"PAGES {chunk.page_start}-{chunk.page_end}]\n{chunk.text}"
        for chunk in chunks
    )
