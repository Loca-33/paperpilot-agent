"""Extract page-labelled text from an uploaded PDF."""

from dataclasses import dataclass

import pymupdf

from .chunking import build_paper_chunks
from .models import PaperChunk


@dataclass(frozen=True)
class ExtractedPaper:
    text: str
    total_pages: int
    analyzed_pages: int
    character_count: int
    chunks: tuple[PaperChunk, ...] = ()


def extract_pdf_text(pdf_bytes: bytes, max_pages: int = 30) -> ExtractedPaper:
    if not pdf_bytes:
        raise ValueError("PDF 文件为空。")
    if len(pdf_bytes) > 20 * 1024 * 1024:
        raise ValueError("基础版只支持不超过 20 MB 的 PDF。")
    if max_pages < 1:
        raise ValueError("max_pages 必须大于 0。")

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except (pymupdf.EmptyFileError, pymupdf.FileDataError, RuntimeError) as exc:
        raise ValueError("无法读取 PDF，文件可能损坏、加密或不是有效 PDF。") from exc

    try:
        total_pages = document.page_count
        analyzed_pages = min(total_pages, max_pages)
        blocks: list[str] = []

        for page_index in range(analyzed_pages):
            page = document.load_page(page_index)
            page_text = page.get_text("text", sort=True).strip()
            if page_text:
                blocks.append(f"[PAGE {page_index + 1}]\n{page_text}")

        text = "\n\n".join(blocks)
    finally:
        document.close()

    if len(text) < 100:
        raise ValueError("几乎未提取到文字；该文件可能是扫描版 PDF，基础版暂不支持 OCR。")

    return ExtractedPaper(
        text=text,
        total_pages=total_pages,
        analyzed_pages=analyzed_pages,
        character_count=len(text),
        chunks=tuple(build_paper_chunks(text)),
    )


def limit_text(text: str, max_characters: int = 100_000) -> tuple[str, bool]:
    """Keep the beginning and ending when input exceeds the MVP limit."""

    if len(text) <= max_characters:
        return text, False

    beginning_size = int(max_characters * 0.7)
    ending_size = max_characters - beginning_size
    limited = (
        text[:beginning_size]
        + "\n\n[中间部分因基础版长度限制而省略]\n\n"
        + text[-ending_size:]
    )
    return limited, True
