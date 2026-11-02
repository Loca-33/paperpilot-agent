import json
from types import SimpleNamespace

import pytest

from paperpilot import analyzer
from paperpilot.models import PaperAnalysis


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


def test_analyze_paper_uses_deepseek_chat_and_validates_json(monkeypatch):
    captured = {"requests": []}

    class FakeOpenAI:
        def __init__(self, **options):
            captured["client_options"] = options
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self.create_completion)
            )

        @staticmethod
        def create_completion(**options):
            captured["requests"].append(options)
            payload = fact_response() if len(captured["requests"]) == 1 else plan_response()
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(payload, ensure_ascii=False)
                        )
                    )
                ]
            )

    monkeypatch.setattr(analyzer, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(analyzer, "load_dotenv", lambda *args, **kwargs: None)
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
    assert len(captured["requests"]) == 2
    assert all(request["model"] == "deepseek-flash" for request in captured["requests"])
    assert all(
        request["response_format"] == {"type": "json_object"}
        for request in captured["requests"]
    )
    assert all(request["stream"] is False for request in captured["requests"])
    assert "JSON Schema" in captured["requests"][0]["messages"][1]["content"]
    assert "程序核验后的证据" in captured["requests"][1]["messages"][1]["content"]


def test_analyze_paper_rejects_invalid_structured_json(monkeypatch):
    class FakeOpenAI:
        def __init__(self, **options):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kwargs: SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content='{"authors":"not-a-list"}')
                            )
                        ]
                    )
                )
            )

    monkeypatch.setattr(analyzer, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(analyzer, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "deepseek-flash")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.deepseek.com")

    with pytest.raises(RuntimeError, match="JSON 缺少必需字段"):
        analyzer.analyze_paper("[PAGE 1]\nPaper text", "Summarize")
