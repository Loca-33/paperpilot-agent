from paperpilot.chunking import (
    build_paper_chunks,
    build_qa_chunks,
    group_chunks_for_extraction,
)


def test_section_chunking_preserves_middle_experiment_sections() -> None:
    paper_text = """[PAGE 1]
Abstract
We introduce a compact model.
Introduction
The problem is difficult.

[PAGE 2]
Methods
Our model uses two layers.

[PAGE 3]
Experimental Setup
We train for 20 epochs with a learning rate of 0.001.

[PAGE 4]
Ablation Study
Removing the second layer reduces accuracy.

[PAGE 5]
Conclusion
The compact model performs well.
"""

    chunks = build_paper_chunks(paper_text)
    sections = {chunk.section for chunk in chunks}
    assert "abstract" in sections
    assert "method" in sections
    assert "experimental_setup" in sections
    assert "ablation" in sections
    assert "conclusion" in sections

    grouped, was_limited = group_chunks_for_extraction(chunks)
    experiment_chunks = next(items for name, items in grouped if name == "实验")
    experiment_text = "\n".join(chunk.text for chunk in experiment_chunks)
    assert "learning rate of 0.001" in experiment_text
    assert "Removing the second layer" in experiment_text
    assert was_limited is False


def test_qa_chunks_are_smaller_and_do_not_change_analysis_chunks() -> None:
    paragraphs = "\n\n".join(
        f"Paragraph {index} explains a different aspect of the proposed model "
        "and contains enough detail for retrieval."
        for index in range(90)
    )
    paper_text = f"""[PAGE 1]
Abstract
This paper studies robust multilingual retrieval.

[PAGE 2]
Methods
{paragraphs}
"""

    analysis_chunks_before = build_paper_chunks(paper_text)
    qa_chunks = build_qa_chunks(paper_text)
    analysis_chunks_after = build_paper_chunks(paper_text)

    assert analysis_chunks_before == analysis_chunks_after
    assert len(qa_chunks) > len(analysis_chunks_before)
    assert all(chunk.chunk_id.startswith("qa-chunk-") for chunk in qa_chunks)
    assert max(len(chunk.text) for chunk in qa_chunks) <= 2_450
    assert {chunk.section for chunk in qa_chunks} >= {"abstract", "method"}

