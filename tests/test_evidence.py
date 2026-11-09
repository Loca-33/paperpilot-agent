from paperpilot.chunking import build_paper_chunks
from paperpilot.evidence import (
    normalize_text,
    verify_claim_support,
    verify_evidence,
)
from paperpilot.models import (
    ClaimSupportDecision,
    ClaimSupportVerification,
    EvidenceDraft,
)


def test_evidence_verification_distinguishes_exact_fuzzy_and_unverified() -> None:
    paper_text = (
        "[PAGE 1]\n"
        "Experiments\n"
        "We evaluate our model on CIFAR-10 with a learning rate of 0.001."
    )
    chunks = build_paper_chunks(paper_text)
    drafts = [
        EvidenceDraft(
            page=1,
            claim="Uses CIFAR-10",
            chunk_id=chunks[0].chunk_id,
            quote="We evaluate our model on CIFAR-10",
        ),
        EvidenceDraft(
            page=1,
            claim="Uses a learning rate",
            chunk_id="wrong-chunk",
            quote="with learning rate of 0.001",
        ),
        EvidenceDraft(
            page=2,
            claim="Uses ImageNet",
            chunk_id="wrong-chunk",
            quote="We train on ImageNet",
        ),
    ]

    result = verify_evidence(drafts, paper_text, chunks)

    assert [item.id for item in result] == ["EV-001", "EV-002", "EV-003"]
    assert result[0].source_match_status == "exact"
    assert result[0].verification_status == "verified_exact"
    assert result[1].source_match_status == "fuzzy"
    assert result[1].verification_status == "verified_fuzzy"
    assert result[1].chunk_id == chunks[0].chunk_id
    assert result[2].verification_status == "unverified"
    assert all(item.evidence_type == "paper_fact" for item in result)


def test_claim_support_verification_is_separate_from_source_matching() -> None:
    paper_text = "[PAGE 1]\nThe model improves accuracy on Dataset X."
    chunks = build_paper_chunks(paper_text)
    source_evidence = verify_evidence(
        [
            EvidenceDraft(
                page=1,
                claim="The model improves accuracy on Dataset X",
                chunk_id=chunks[0].chunk_id,
                quote="The model improves accuracy on Dataset X.",
            ),
            EvidenceDraft(
                page=1,
                claim="The model is faster than Baseline Y",
                chunk_id=chunks[0].chunk_id,
                quote="The model improves accuracy on Dataset X.",
            ),
        ],
        paper_text,
        chunks,
    )

    verified = verify_claim_support(
        source_evidence,
        support_verifier=lambda payload: ClaimSupportVerification(
            decisions=[
                ClaimSupportDecision(
                    evidence_id=payload[0]["evidence_id"],
                    claim_support_status="supported",
                    rationale="The quote directly states the claim.",
                ),
                ClaimSupportDecision(
                    evidence_id=payload[1]["evidence_id"],
                    claim_support_status="unsupported",
                    rationale="The quote does not mention speed or Baseline Y.",
                ),
            ]
        ),
    )

    assert verified[0].source_match_status == "exact"
    assert verified[0].claim_support_status == "supported"
    assert verified[1].source_match_status == "exact"
    assert verified[1].claim_support_status == "unsupported"


def test_missing_semantic_verifier_remains_uncertain_not_supported() -> None:
    paper_text = "[PAGE 1]\nThe model improves accuracy on Dataset X."
    chunks = build_paper_chunks(paper_text)
    source_evidence = verify_evidence(
        [
            EvidenceDraft(
                page=1,
                claim="The model improves accuracy",
                chunk_id=chunks[0].chunk_id,
                quote="The model improves accuracy on Dataset X.",
            )
        ],
        paper_text,
        chunks,
    )

    verified = verify_claim_support(source_evidence)

    assert verified[0].source_match_status == "exact"
    assert verified[0].claim_support_status == "uncertain"


def test_pdf_line_break_hyphenation_and_ligatures_are_normalized() -> None:
    extracted = "The multi-\nlingual model uses an efﬁcient retriever."
    expected = "The multilingual model uses an efficient retriever."

    assert normalize_text(extracted) == normalize_text(expected)
