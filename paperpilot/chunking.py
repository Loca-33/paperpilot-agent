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
