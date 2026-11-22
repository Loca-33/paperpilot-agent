import json
from pathlib import Path
from unittest.mock import patch

from evals.metrics import evaluate_benchmark
from evals.run_eval import run_evaluation


def _gold() -> list[dict]:
    return [
        {
            "paper_id": "paper_01",
            "structured": {
                "datasets": ["Dataset A"],
                "metrics": ["Accuracy"],
                "baselines": ["Baseline"],
                "experiment_setup": ["10 epochs"],
            },
            "evidence": [
                {
                    "id": "EV-001",
                    "page": 2,
                    "quote": "Exact source quote",
                    "claim_support_status": "supported",
                }
            ],
        }
    ]


def _predictions() -> dict:
    return {
        "papers": {
            "paper_01": {
                "structured": {
                    "datasets": ["Dataset A"],
                    "metrics": ["Accuracy"],
                    "baselines": ["Baseline"],
                    "experiment_setup": ["10 epochs"],
                },
                "evidence": [
                    {
                        "id": "EV-001",
                        "page": 2,
                        "quote": "Exact source quote",
                        "claim_support_status": "supported",
                    }
                ],
                "agent": {
                    "workflow_success": True,
                    "evidence_retry_count": 0,
                    "repair_attempted": 0,
                    "repair_successful": 0,
                },
                "latency_seconds": 10.0,
                "llm_calls": 3,
                "input_tokens": 1000,
                "output_tokens": 200,
                "estimated_cost_usd": 0.02,
            }
        },
        "qa": [
            {
                "case_id": "q1",
                "answer": "The model uses Accuracy and Dataset A.",
                "retrieved_chunk_ids": ["chunk-001", "chunk-002"],
                "claims": [{"claim_support_status": "supported"}],
                "evidence_ids": ["EV-001"],
                "evidence_coverage": 1.0,
                "support_status": "supported",
                "retrieval_confidence": "high",
                "insufficient_information": False,
            }
        ],
    }


def test_evaluate_benchmark_returns_all_metric_groups() -> None:
    qa_cases = [
        {
            "case_id": "q1",
            "relevant_chunk_ids": ["chunk-001"],
            "expected_answer_points": ["Dataset A", "Accuracy"],
            "should_abstain": False,
        }
    ]
    metrics = evaluate_benchmark(_gold(), qa_cases, _predictions())

    assert metrics["structured_extraction"]["dataset_precision"] == 1.0
    assert metrics["evidence"]["quote_exact_match_rate"] == 1.0
    assert metrics["rag"]["recall_at_3"] == 1.0
    assert metrics["qa"]["groundedness"] == 1.0
    assert metrics["agent"]["workflow_success_rate"] == 1.0
    assert metrics["engineering"]["p95_latency_seconds"] == 10.0


def test_run_evaluation_writes_json_without_api_calls() -> None:
    project_root = Path(__file__).resolve().parents[1]
    predictions_path = project_root / "evals" / "predictions.example.json"
    output_path = Path("virtual_eval_output.json")
    with patch.object(Path, "write_text") as write_text:
        result = run_evaluation(
            predictions_path=predictions_path,
            output_path=output_path,
            gold_dir=project_root / "evals" / "gold",
            qa_cases_path=project_root / "evals" / "qa_cases.json",
        )
    assert write_text.call_count == 1
    assert json.loads(write_text.call_args.args[0]) == result


def test_qa_coverage_is_computed_from_claims_not_self_reported_score() -> None:
    qa_cases = [
        {
            "case_id": "q1",
            "relevant_chunk_ids": ["chunk-001"],
            "expected_answer_points": [],
            "expected_evidence_ids": ["EV-001"],
            "should_abstain": False,
        }
    ]
    predictions = _predictions()
    predictions["qa"][0]["claims"] = [
        {"claim_support_status": "supported"},
        {"claim_support_status": "unsupported"},
    ]
    # This field is intentionally wrong; the benchmark must not trust it.
    predictions["qa"][0]["evidence_coverage"] = 1.0

    metrics = evaluate_benchmark(_gold(), qa_cases, predictions)

    assert metrics["qa"]["evidence_coverage"] == 0.5
    assert metrics["qa"]["groundedness"] == 0.5
    assert metrics["qa"]["hallucination_rate"] == 0.5


def test_rag_metrics_do_not_count_duplicate_chunks_twice() -> None:
    qa_cases = [
        {
            "relevant_chunk_ids": ["chunk-001", "chunk-002"],
            "retrieved_chunk_ids": [
                "chunk-001",
                "chunk-001",
                "chunk-001",
                "chunk-003",
                "chunk-004",
                "chunk-002",
            ],
        }
    ]

    from evals.metrics import rag_metrics

    metrics = rag_metrics(qa_cases)

    assert metrics["recall_at_3"] == 0.5
    assert metrics["recall_at_5"] == 1.0
