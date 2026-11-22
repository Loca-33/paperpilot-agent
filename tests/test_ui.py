from paperpilot import ui


def test_build_export_filename_contains_uploaded_paper_name() -> None:
    assert (
        ui.build_export_filename(
            "Attention Is All You Need.pdf",
            "report",
            "md",
        )
        == "Attention_Is_All_You_Need_paperpilot_report.md"
    )
    assert (
        ui.build_export_filename("强化学习:方法?.PDF", "analysis", ".json")
        == "强化学习_方法_paperpilot_analysis.json"
    )


def test_build_export_filename_has_safe_fallback() -> None:
    assert (
        ui.build_export_filename(None, "report", "md")
        == "paper_paperpilot_report.md"
    )


def test_sort_evidence_by_page_is_ascending_and_stable() -> None:
    evidence = [
        {"id": "page-5", "page": 5},
        {"id": "page-1-a", "page": 1},
        {"id": "page-3", "page": 3},
        {"id": "page-1-b", "page": 1},
        {"id": "unknown", "page": None},
    ]

    result = ui.sort_evidence_by_page(evidence)

    assert [item["id"] for item in result] == [
        "page-1-a",
        "page-1-b",
        "page-3",
        "page-5",
        "unknown",
    ]


def test_evidence_chart_keeps_page_labels_horizontal(monkeypatch) -> None:
    rendered = {}

    monkeypatch.setattr(
        ui.st,
        "vega_lite_chart",
        lambda *args, **kwargs: rendered.setdefault(
            "chart", kwargs.get("spec", args[0] if args else None)
        ),
    )
    monkeypatch.setattr(ui.st, "caption", lambda *args, **kwargs: None)

    ui.render_evidence_chart(
        [
            {
                "page": 1,
                "verification_status": "verified_exact",
            }
        ]
    )

    chart_spec = rendered["chart"]
    assert chart_spec["encoding"]["x"]["axis"]["labelAngle"] == 0
