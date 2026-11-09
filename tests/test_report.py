from paperpilot.models import Evidence, PaperAnalysis, ReproductionStep
from paperpilot.report import analysis_to_markdown


def test_analysis_to_markdown_contains_key_sections() -> None:
    analysis = PaperAnalysis(
        title="Test Paper",
        authors=["Alice"],
        one_sentence_summary="一句话总结",
        research_problem="测试问题",
        core_contributions=["贡献一"],
        method_summary="方法概述",
        datasets=["Dataset A"],
        baselines=["Baseline A"],
        metrics=["Accuracy"],
        experiment_setup=["10 epochs"],
        missing_information=[],
        reproduction_steps=[
            ReproductionStep(
                order=1,
                task="准备数据",
                estimated_time="30 分钟",
                difficulty="低",
                tools=["Python"],
                command="python prepare.py",
                expected_output="data/",
                verification="目录存在",
            )
        ],
        risks=["算力不足"],
        estimated_difficulty="中",
        estimated_duration="1 天",
        hardware_requirements="普通电脑",
        minimum_deliverables=["README"],
        evidence=[
            Evidence(
                page=1,
                claim="使用数据集 A",
                quote="Dataset A",
                source_match_status="exact",
                claim_support_status="supported",
                claim_support_reason="原文直接说明该数据集。",
            )
        ],
    )

    report = analysis_to_markdown(analysis)
    assert "# 论文阅读与最小复现计划" in report
    assert "Test Paper" in report
    assert "一句话总结" in report
    assert "预计耗时：30 分钟" in report
    assert "python prepare.py" in report
    assert "第 1 页" in report
    assert "来源匹配：精确匹配" in report
    assert "结论支持：支持" in report
    assert "原文直接说明该数据集" in report
