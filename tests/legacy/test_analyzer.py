import json
from types import SimpleNamespace

import pytest

from paperpilot import analyzer
from paperpilot.models import PaperAnalysis, PaperFactExtraction


def valid_analysis():
    return {
        "title": "Test paper",
        "authors": ["A. Author"],
        "one_sentence_summary": "One sentence summary",
        "research_problem": "Test question",
        "core_contributions": ["Contribution"],
        "method_summary": "Test method",
        "datasets": ["Dataset"],
        "baselines": [],
        "metrics": ["Accuracy"],
        "experiment_setup": [],
        "missing_information": [],
        "reproduction_steps": [
            {
                "order": 1,
                "task": "Run the test",
                "estimated_time": "10 分钟",
                "difficulty": "低",
                "tools": ["Python"],
                "command": "python test.py",
                "expected_output": "A result",
                "verification": "Check the result",
            }
        ],
        "risks": [],
        "estimated_difficulty": "低",
        "estimated_duration": "半天",
        "hardware_requirements": "普通电脑",
        "minimum_deliverables": ["A report"],
        "evidence": [{"page": 1, "claim": "Claim", "quote": "Short quote"}],
    }


def fact_response():
    return {
        "title": "Test paper",
        "authors": ["A. Author"],
        "one_sentence_summary": "One sentence summary",
        "research_problem": "Test question",
        "core_contributions": ["Contribution"],
        "method_summary": "Test method",
        "datasets": ["Dataset"],
        "baselines": [],
        "metrics": ["Accuracy"],
        "experiment_setup": [],
        "code_url": None,
        "dataset_url": None,
        "explicit_missing_information": [],
        "evidence": [
            {
                "page": 1,
                "claim": "The paper contains text",
                "chunk_id": "chunk-001",
                "quote": "Paper text",
            }
        ],
    }


def plan_response():
    return {
        "reproduction_goal": "Run a minimal test",
        "reproduction_steps": [
            {
                "order": 1,
                "task": "Run the test",
                "estimated_time": "10 分钟",
                "difficulty": "低",
                "tools": ["Python"],
                "command": "python test.py",
                "expected_output": "A result",
                "verification": "Check the result",
            }
        ],
        "risks": [],
        "estimated_difficulty": "低",
        "estimated_duration": "半天",
        "hardware_requirements": "普通电脑",
        "minimum_deliverables": ["A report"],
    }


def claim_support_response():
    return {
        "decisions": [
            {
                "evidence_id": "EV-001",
                "claim_support_status": "supported",
                "rationale": "The quote directly supports the claim.",
            }
        ]
    }


def test_analyze_paper_uses_deepseek_responses_json_schema(monkeypatch):
    captured = {"requests": []}

    class FakeOpenAI:
        def __init__(self, **options):
            captured["client_options"] = options
            self.responses = SimpleNamespace(create=self.create_response)

        @staticmethod
        def create_response(**options):
            captured["requests"].append(options)
            schema_name = options["text"]["format"]["name"]
            payload = {
                "PaperFactExtraction": fact_response,
                "ClaimSupportVerification": claim_support_response,
                "ReproductionPlan": plan_response,
            }[schema_name]()
            return SimpleNamespace(
                status="completed",
                incomplete_details=None,
                error=None,
                output_text=json.dumps(payload, ensure_ascii=False),
            )

    monkeypatch.setattr(analyzer, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(
        analyzer,
        "load_dotenv",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Production must not read .env")
        ),
    )
    monkeypatch.setenv("PAPERPILOT_ENV", "production")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "deepseek-flash")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.deepseek.com")

    result, was_trimmed = analyzer.analyze_paper("[PAGE 1]\nPaper text", "Summarize")

    assert isinstance(result, PaperAnalysis)
    assert result.title == "Test paper"
    assert result.reproduction_steps[0].command == "python test.py"
    assert result.reproduction_goal == "Run a minimal test"
    assert result.evidence[0].verification_status == "verified_exact"
    assert result.evidence[0].chunk_id == "chunk-001"
    assert was_trimmed is False
    assert captured["client_options"]["base_url"] == "https://api.deepseek.com"
    assert len(captured["requests"]) == 3
    assert all(request["model"] == "deepseek-flash" for request in captured["requests"])
    assert all(
        request["text"]["format"]["type"] == "json_schema"
        for request in captured["requests"]
    )
    assert captured["requests"][0]["text"]["format"]["name"] == "PaperFactExtraction"
    assert (
        captured["requests"][1]["text"]["format"]["name"]
        == "ClaimSupportVerification"
    )
    assert captured["requests"][2]["text"]["format"]["name"] == "ReproductionPlan"
    assert all(
        "schema" in request["text"]["format"] for request in captured["requests"]
    )
    assert all(
        request["max_output_tokens"] == analyzer.MODEL_MAX_OUTPUT_TOKENS
        for request in captured["requests"]
    )
    assert all(
        request["reasoning"] == {"effort": "none"}
        for request in captured["requests"]
    )
    assert all(request["stream"] is False for request in captured["requests"])
    assert "严谨的机器学习论文事实提取器" in captured["requests"][0]["instructions"]
    assert "论文分块" in captured["requests"][0]["input"]
    assert "claim" in captured["requests"][1]["input"]
    assert "程序核验后的证据" in captured["requests"][2]["input"]


def test_local_development_loads_dotenv_without_overriding_environment(monkeypatch) -> None:
    captured = {}

    class StopAfterClient(Exception):
        pass

    def fake_load_dotenv(*args, **kwargs):
        captured["dotenv"] = (args, kwargs)
        return True

    def fake_openai(**options):
        captured["client"] = options
        raise StopAfterClient

    monkeypatch.setattr(analyzer, "load_dotenv", fake_load_dotenv)
    monkeypatch.setattr(analyzer, "OpenAI", fake_openai)
    monkeypatch.setenv("PAPERPILOT_ENV", "development")
    monkeypatch.setenv("OPENAI_API_KEY", "environment-secret")

    with pytest.raises(StopAfterClient):
        analyzer.analyze_paper("[PAGE 1]\nPaper text", "Summarize")

    assert captured["dotenv"][1]["override"] is False
    assert captured["client"]["api_key"] == "environment-secret"


def test_public_byok_analysis_never_falls_back_to_environment_key(monkeypatch) -> None:
    captured = {"requests": []}

    class FakeOpenAI:
        def __init__(self, **options):
            captured["client_options"] = options
            self.responses = SimpleNamespace(create=self.create_response)

        @staticmethod
        def create_response(**options):
            captured["requests"].append(options)
            schema_name = options["text"]["format"]["name"]
            payload = {
                "PaperFactExtraction": fact_response,
                "ClaimSupportVerification": claim_support_response,
                "ReproductionPlan": plan_response,
            }[schema_name]()
            return SimpleNamespace(
                status="completed",
                incomplete_details=None,
                error=None,
                output_text=json.dumps(payload, ensure_ascii=False),
            )

    monkeypatch.setattr(analyzer, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(
        analyzer,
        "load_dotenv",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Public BYOK must not read .env")
        ),
    )
    monkeypatch.setenv("OPENAI_API_KEY", "deployment-owner-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://unexpected.example")

    analyzer.analyze_paper(
        "[PAGE 1]\nPaper text",
        "Summarize",
        api_key="visitor-session-key",
        allow_environment_key=False,
    )

    assert captured["client_options"]["api_key"] == "visitor-session-key"
    assert captured["client_options"]["base_url"] == analyzer.DEFAULT_API_BASE_URL
    assert all(
        request["model"] == analyzer.DEFAULT_MODEL
        for request in captured["requests"]
    )


def test_public_byok_analysis_requires_an_explicit_key(monkeypatch) -> None:
    monkeypatch.setattr(
        analyzer,
        "load_dotenv",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Public BYOK must not read .env")
        ),
    )
    monkeypatch.setenv("OPENAI_API_KEY", "deployment-owner-key")

    with pytest.raises(ValueError, match="Live 模式需要提供自己的 API Key"):
        analyzer.analyze_paper(
            "[PAGE 1]\nPaper text",
            "Summarize",
            allow_environment_key=False,
        )


def test_analyze_paper_rejects_invalid_structured_json(monkeypatch):
    class FakeOpenAI:
        def __init__(self, **options):
            self.responses = SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    status="completed",
                    incomplete_details=None,
                    error=None,
                    output_text='{"authors":"not-a-list"}',
                )
            )

    monkeypatch.setattr(analyzer, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(analyzer, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "deepseek-flash")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.deepseek.com")

    with pytest.raises(RuntimeError, match="schema_validation_failed"):
        analyzer.analyze_paper("[PAGE 1]\nPaper text", "Summarize")


def test_call_json_model_rejects_empty_content() -> None:
    client = SimpleNamespace(
        responses=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                status="completed",
                incomplete_details=None,
                error=None,
                output_text="   ",
            )
        )
    )

    with pytest.raises(RuntimeError, match="empty_content"):
        analyzer._call_json_model(
            client=client,
            model="deepseek-flash",
            system_prompt="Return JSON.",
            user_prompt="Test",
            output_model=PaperAnalysis,
            stage_name="Test stage",
        )


def test_call_json_model_reports_length_truncation() -> None:
    client = SimpleNamespace(
        responses=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                status="incomplete",
                incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                error=None,
                output_text='{"title":',
            )
        )
    )

    with pytest.raises(RuntimeError, match="max_output_tokens"):
        analyzer._call_json_model(
            client=client,
            model="deepseek-flash",
            system_prompt="Return JSON.",
            user_prompt="Test",
            output_model=PaperAnalysis,
            stage_name="Test stage",
        )


def test_call_json_model_rejects_invalid_json() -> None:
    client = SimpleNamespace(
        responses=SimpleNamespace(
            create=lambda **kwargs: SimpleNamespace(
                status="completed",
                incomplete_details=None,
                error=None,
                output_text="not-json",
            )
        )
    )

    with pytest.raises(RuntimeError, match="invalid_json"):
        analyzer._call_json_model(
            client=client,
            model="deepseek-flash",
            system_prompt="Return JSON.",
            user_prompt="Test",
            output_model=PaperAnalysis,
            stage_name="Test stage",
        )


def test_call_json_model_recovers_once_with_higher_limit() -> None:
    requests = []

    def create_response(**options):
        requests.append(options)
        if len(requests) == 1:
            return SimpleNamespace(
                status="incomplete",
                incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                error=None,
                output_text="",
            )
        return SimpleNamespace(
            status="completed",
            incomplete_details=None,
            error=None,
            output_text=json.dumps(valid_analysis(), ensure_ascii=False),
        )

    result = analyzer._call_json_model(
        client=SimpleNamespace(
            responses=SimpleNamespace(create=create_response),
        ),
        model="deepseek-flash",
        system_prompt="Return JSON.",
        user_prompt="Test",
        output_model=PaperAnalysis,
        stage_name="Test stage",
    )

    assert result.title == "Test paper"
    assert len(requests) == 2
    assert requests[0]["max_output_tokens"] == 16_384
    assert requests[1]["max_output_tokens"] == 32_768
    assert all(request["reasoning"] == {"effort": "none"} for request in requests)


def test_merge_fact_extractions_keeps_balanced_evidence() -> None:
    extractions = []
    for group_index in range(4):
        payload = fact_response()
        payload["evidence"] = [
            {
                "page": group_index + 1,
                "claim": f"Group {group_index} claim {item_index}",
                "chunk_id": f"chunk-{group_index + 1:03d}",
                "quote": f"Group {group_index} quote {item_index}",
            }
            for item_index in range(20)
        ]
        extractions.append(PaperFactExtraction.model_validate(payload))

    merged = analyzer._merge_fact_extractions(extractions)

    assert len(merged.evidence) == 48
    assert {item.page for item in merged.evidence} == {1, 2, 3, 4}
