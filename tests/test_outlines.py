from types import SimpleNamespace

from server.app.outlines import get_outline, read_section


def document(bookmarks, status="full_text"):
    paper = {"id": "paper-1", "title": "Nested paper", "metadata": {"outline": bookmarks}, "indexed_pages": 8, "full_text_status": status, "text": "\n".join(f"[PAGE {n}]\nText from page {n}." for n in range(1, 9))}
    return SimpleNamespace(paper=lambda *args, **kwargs: paper, chunks=lambda *args: [])


def test_parent_section_covers_subsections_and_keeps_shared_boundary_page():
    store = document([{"level": 1, "title": "Method", "page": 2}, {"level": 2, "title": "Architecture", "page": 3}, {"level": 2, "title": "Optimization", "page": 4}, {"level": 1, "title": "Experiments", "page": 6}, {"level": 2, "title": "Tests", "page": 6}, {"level": 1, "title": "Conclusion", "page": 8}])
    sections = get_outline(store, "paper-1")["sections"]
    assert [(s["page_start"], s["page_end"]) for s in sections[:3]] == [(2, 6), (3, 4), (4, 6)]
    content = read_section(store, "paper-1", sections[0]["section_id"])
    assert [p for p, _ in content["pages"]] == [2, 3, 4, 5, 6]
    assert not content["truncated"]


def test_siblings_on_same_page_do_not_expand_past_next_sibling():
    store = document([{"level": 1, "title": "Introduction", "page": 1}, {"level": 1, "title": "Background", "page": 2}, {"level": 1, "title": "Method", "page": 2}, {"level": 1, "title": "Results", "page": 6}])
    sections = get_outline(store, "paper-1")["sections"]
    assert sections[0]["page_end"] == 2
    assert sections[1]["page_start"] == sections[1]["page_end"] == 2


def test_abstract_navigation_does_not_claim_pdf_page_numbers():
    store = document([{"level": 1, "title": "Abstract", "page": 1}], "abstract")
    assert "不是 PDF 页码" in get_outline(store, "paper-1")["notice"]
