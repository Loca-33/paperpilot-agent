from io import BytesIO
import json
from zipfile import ZipFile

from paperpilot.models import Evidence, PaperAnalysis, ReproductionStep
from paperpilot.workspace_generator import build_reproduction_workspace


def _analysis(command: str = "python train.py") -> PaperAnalysis:
    return PaperAnalysis(
        title="Test <Paper>",
        authors=["Alice"],
        one_sentence_summary="Summary",
        research_problem="Question",
        core_contributions=["Contribution"],
        method_summary="Method",
        datasets=["Dataset: A"],
        baselines=["Baseline"],
        metrics=["Accuracy"],
        experiment_setup=["10 epochs"],
        missing_information=["Learning rate"],
        reproduction_goal="Run a minimum baseline",
        reproduction_steps=[
            ReproductionStep(
                order=1,
                task="Prepare data",
                estimated_time="30 minutes",
                difficulty="低",
                tools=["Python"],
                command=command,
                expected_output="data/",
                verification="Directory exists",
            )
        ],
        risks=["Missing data"],
        estimated_difficulty="中",
        estimated_duration="1 day",
        hardware_requirements="CPU",
        minimum_deliverables=["Metrics"],
        evidence=[Evidence(page=1, claim="Claim", quote="Quote")],
    )


def _read_archive(payload: bytes) -> dict[str, str]:
    with ZipFile(BytesIO(payload)) as archive:
        return {
            name: archive.read(name).decode("utf-8")
            for name in archive.namelist()
        }


def test_workspace_contains_complete_expected_structure() -> None:
    payload = build_reproduction_workspace(_analysis(), "paper.pdf")
    files = _read_archive(payload)

    assert set(files) == {
        "paper-reproduction/README.md",
        "paper-reproduction/requirements.txt",
        "paper-reproduction/configs/baseline.yaml",
        "paper-reproduction/src/dataset.py",
        "paper-reproduction/src/model.py",
        "paper-reproduction/src/train.py",
        "paper-reproduction/src/evaluate.py",
        "paper-reproduction/scripts/run_baseline.ps1",
        "paper-reproduction/reproduction_plan.json",
    }
    assert "NotImplementedError" in files["paper-reproduction/src/dataset.py"]
    assert "NotImplementedError" in files["paper-reproduction/src/model.py"]
    for path, content in files.items():
        if path.endswith(".py"):
            compile(content, path, "exec")


def test_generated_command_remains_data_and_never_enters_executable_files() -> None:
    untrusted_command = "Remove-Item -Recurse C:\\important"
    files = _read_archive(
        build_reproduction_workspace(_analysis(untrusted_command), "paper.pdf")
    )
    plan = json.loads(files["paper-reproduction/reproduction_plan.json"])

    assert plan["automatic_execution"] is False
    assert plan["execution_status"] == "not_executed"
    assert plan["plan"]["steps"][0]["suggested_command_untrusted"] == untrusted_command
    executable_paths = [
        path
        for path in files
        if path.endswith((".py", ".ps1"))
    ]
    assert all(untrusted_command not in files[path] for path in executable_paths)


def test_workspace_sanitizes_source_name_and_is_deterministic() -> None:
    first = build_reproduction_workspace(
        _analysis(),
        "../bad<name>.pdf",
    )
    second = build_reproduction_workspace(
        _analysis(),
        "../bad<name>.pdf",
    )
    files = _read_archive(first)
    plan = json.loads(files["paper-reproduction/reproduction_plan.json"])

    assert first == second
    assert plan["source_pdf"] == "bad_name_.pdf"
    assert "../" not in files["paper-reproduction/configs/baseline.yaml"]
