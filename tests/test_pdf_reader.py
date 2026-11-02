import pymupdf
import pytest

from paperpilot.pdf_reader import extract_pdf_text, limit_text


def _build_test_pdf(
    text: str = (
        "A tiny research paper for testing. "
        "This sample contains enough extracted text to pass the "
        "minimum text check used for ordinary text-based PDFs."
    ),
) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    content = document.tobytes()
    document.close()
    return content


def test_extract_pdf_text_adds_page_marker() -> None:
    result = extract_pdf_text(_build_test_pdf())
    assert result.total_pages == 1
    assert "[PAGE 1]" in result.text
    assert "tiny research paper" in result.text


def test_invalid_pdf_has_friendly_error() -> None:
    with pytest.raises(ValueError, match="无法读取 PDF"):
        extract_pdf_text(b"not a pdf")


def test_limit_text_keeps_both_ends() -> None:
    result, was_trimmed = limit_text("A" * 80 + "B" * 80, max_characters=100)
    assert was_trimmed is True
    assert result.startswith("A")
    assert result.endswith("B")
    assert "省略" in result

