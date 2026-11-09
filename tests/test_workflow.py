import json
from types import SimpleNamespace

from paperpilot.models import PaperChunk
from paperpilot.workflow import PaperAnalysisWorkflow


def fact_payload(quote: str = "Paper text") -> dict:
    return {
        "title": "Test paper",
        "authors": ["A. Author"],
        "one_sentence_summary": "A small workflow test.",
        "research_problem": "Test a graph workflow.",
        "core_contributions": ["A test contribution"],
        "method_summary": "A test method",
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
                "claim": "The page contains paper text",
                "chunk_id": "chunk-001",
                "quote": quote,
            }
        ],
    }


def plan_payload(step_order: int = 1) -> dict:
    return {
        "reproduction_goal": "Run a minimal test",
        "reproduction_steps": [
            {
                "order": step_order,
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


class FakeClient:
    def __init__(self, payloads: list[dict]):
        self.payloads = list(payloads)
        self.requests = []
        self.responses = SimpleNamespace(create=self.create_response)

    def create_response(self, **options):
        self.requests.append(options)
        schema_name = options["text"]["format"]["name"]
        if schema_name == "ClaimSupportVerification":
            payload = {
                "decisions": [
                    {
                        "evidence_id": "EV-001",
                        "claim_support_status": "supported",
                        "rationale": "The quote directly supports the claim.",
                    }
                ]
            }
        else:
            payload = self.payloads.pop(0)
        return SimpleNamespace(
            status="completed",
            incomplete_details=None,
            error=None,
            output_text=json.dumps(payload, ensure_ascii=False),
        )


def test_graph_contains_recommended_task_nodes_and_checkpoint() -> None:
    client = FakeClient([fact_payload(), plan_payload()])
    events: list[str] = []
    workflow = PaperAnalysisWorkflow(
        client=client,
        model="test-model",
        progress_callback=events.append,
    )

    node_names = set(workflow.graph.get_graph().nodes)
    assert {
        "parse_node",
        "chunk_node",
        "metadata_node",
        "method_node",
        "experiment_node",
        "merge_node",
        "evidence_verify_node",
        "retry_extraction_node",
        "reproduction_plan_node",
        "quality_check_node",
        "repair_node",
        "report_node",
    } <= node_names

    analysis, was_limited = workflow.run(
        paper_text="[PAGE 1]\nPaper text",
        user_goal="Summarize",
        thread_id="checkpoint-test",
    )
    snapshot = workflow.graph.get_state(
        {"configurable": {"thread_id": "checkpoint-test"}}
    )

    assert analysis.title == "Test paper"
    assert was_limited is False
    assert snapshot.values["analysis"]["title"] == "Test paper"
    assert snapshot.next == ()
    assert len(client.requests) == 3
    assert client.requests[1]["text"]["format"]["name"] == "ClaimSupportVerification"
    assert client.requests[2]["text"]["format"]["name"] == "ReproductionPlan"
    assert any("quality_check_node：质量检查通过" in event for event in events)


def test_failed_evidence_routes_to_one_retry_then_verifies() -> None:
    repaired_evidence = {
        "evidence": [
            {
                "page": 1,
                "claim": "The page contains paper text",
                "chunk_id": "chunk-001",
                "quote": "Paper text",
            }
        ]
    }
    client = FakeClient(
        [
            fact_payload(quote="A quotation that is not on the page"),
            repaired_evidence,
            plan_payload(),
        ]
    )
    events: list[str] = []
    workflow = PaperAnalysisWorkflow(
        client=client,
        model="test-model",
        progress_callback=events.append,
    )

    analysis, _ = workflow.run(
        paper_text="[PAGE 1]\nPaper text",
        user_goal="Summarize",
    )

    assert len(client.requests) == 4
    assert analysis.evidence[0].verification_status == "verified_exact"
    assert sum("retry_extraction_node" in event for event in events) == 1
    assert client.requests[1]["text"]["format"]["name"] == "EvidenceRepairResult"


def test_quality_failure_routes_to_deterministic_repair_once() -> None:
    client = FakeClient([fact_payload(), plan_payload(step_order=2)])
    events: list[str] = []
    workflow = PaperAnalysisWorkflow(
        client=client,
        model="test-model",
        progress_callback=events.append,
    )

    analysis, _ = workflow.run(
        paper_text="[PAGE 1]\nPaper text",
        user_goal="Summarize",
    )

    assert len(client.requests) == 3
    assert analysis.reproduction_steps[0].order == 1
    assert sum("repair_node" in event for event in events) == 1
    assert events[-1] == "LangGraph 论文分析工作流完成。"


def test_unrepairable_evidence_stops_after_bounded_recovery() -> None:
    client = FakeClient(
        [
            fact_payload(quote="A quotation that is not on the page"),
            {"evidence": []},
            plan_payload(),
        ]
    )
    events: list[str] = []
    workflow = PaperAnalysisWorkflow(
        client=client,
        model="test-model",
        progress_callback=events.append,
    )

    analysis, _ = workflow.run(
        paper_text="[PAGE 1]\nPaper text",
        user_goal="Summarize",
    )

    assert len(client.requests) == 3
    assert sum("retry_extraction_node" in event for event in events) == 1
    assert sum("repair_node" in event for event in events) == 1
    assert any("论文证据均未通过原文核验" in item for item in analysis.missing_information)
