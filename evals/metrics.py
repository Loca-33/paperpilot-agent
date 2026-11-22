"""Deterministic, dependency-free metrics for the PaperPilot benchmark."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean


_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\u3400-\u9fff]+", re.UNICODE)


def _normalise(value: object) -> str:
    text = str(value or "").casefold().strip()
    text = _PUNCT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def _string_set(values: Iterable[object] | None) -> set[str]:
    return {_normalise(value) for value in (values or []) if _normalise(value)}


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _macro(values: Iterable[float]) -> float:
    values = list(values)
    return mean(values) if values else 0.0


def precision_recall(
    predicted: Iterable[object] | None,
    gold: Iterable[object] | None,
) -> dict[str, float]:
    """Return set-based precision, recall, and F1 for one extracted field."""

    predicted_set = _string_set(predicted)
    gold_set = _string_set(gold)
    overlap = len(predicted_set & gold_set)
    precision = _safe_div(overlap, len(predicted_set))
    recall = _safe_div(overlap, len(gold_set))
    return {
        "precision": precision,
        "recall": recall,
        "f1": _safe_div(2 * precision * recall, precision + recall),
    }


def _field_metrics(
    gold_records: Sequence[Mapping[str, object]],
    prediction_records: Mapping[str, Mapping[str, object]],
    field: str,
) -> dict[str, float]:
    scores = [
        precision_recall(
            prediction_records.get(str(record.get("paper_id")), {})
            .get("structured", {})
            .get(field, []),
            record.get("structured", {}).get(field, []),
        )
        for record in gold_records
    ]
    return {
        "precision": _macro(item["precision"] for item in scores),
        "recall": _macro(item["recall"] for item in scores),
        "f1": _macro(item["f1"] for item in scores),
    }


def structured_extraction_metrics(
    gold_records: Sequence[Mapping[str, object]],
    prediction_records: Mapping[str, Mapping[str, object]],
) -> dict[str, float]:
    """Evaluate list-valued extraction fields with macro set metrics."""

    dataset = _field_metrics(gold_records, prediction_records, "datasets")
    metric = _field_metrics(gold_records, prediction_records, "metrics")
    baseline = _field_metrics(gold_records, prediction_records, "baselines")
    setup_scores: list[float] = []
    for record in gold_records:
        paper_id = str(record.get("paper_id"))
        predicted = prediction_records.get(paper_id, {}).get("structured", {}).get(
            "experiment_setup", []
        )
        gold = record.get("structured", {}).get("experiment_setup", [])
        setup_scores.append(float(_string_set(predicted) == _string_set(gold)))
    return {
        "dataset_precision": dataset["precision"],
        "dataset_recall": dataset["recall"],
        "metric_precision": metric["precision"],
        "metric_recall": metric["recall"],
        "baseline_precision": baseline["precision"],
        "baseline_recall": baseline["recall"],
        "experiment_setup_accuracy": _macro(setup_scores),
    }


def _evidence_identity(item: Mapping[str, object], index: int) -> str:
    return str(item.get("id") or f"index-{index}")


def evidence_metrics(
    gold_records: Sequence[Mapping[str, object]],
    prediction_records: Mapping[str, Mapping[str, object]],
) -> dict[str, float]:
    """Measure source exactness, page correctness, and claim support."""

    quote_scores: list[float] = []
    page_scores: list[float] = []
    support_true = 0
    support_predicted = 0
    unsupported = 0
    claim_total = 0
    for record in gold_records:
        predicted = prediction_records.get(str(record.get("paper_id")), {}).get(
            "evidence", []
        )
        predicted_by_id = {
            _evidence_identity(item, index): item
            for index, item in enumerate(predicted)
        }
        for index, gold_item in enumerate(record.get("evidence", [])):
            item = predicted_by_id.get(_evidence_identity(gold_item, index))
            quote_scores.append(
                float(
                    bool(item)
                    and _normalise(item.get("quote"))
                    == _normalise(gold_item.get("quote"))
                )
            )
            page_scores.append(
                float(bool(item) and item.get("page") == gold_item.get("page"))
            )
        gold_by_id = {
            _evidence_identity(item, index): item
            for index, item in enumerate(record.get("evidence", []))
        }
        for index, item in enumerate(predicted):
            status = item.get("claim_support_status")
            if status in {"supported", "partial", "unsupported", "uncertain"}:
                claim_total += 1
            if status in {"supported", "partial"}:
                support_predicted += 1
                matching_gold = gold_by_id.get(_evidence_identity(item, index))
                if matching_gold and matching_gold.get("claim_support_status") in {
                    "supported",
                    "partial",
                }:
                    support_true += 1
            if status == "unsupported":
                unsupported += 1
    return {
        "quote_exact_match_rate": _macro(quote_scores),
        "page_accuracy": _macro(page_scores),
        "claim_support_precision": _safe_div(support_true, support_predicted),
        "unsupported_claim_rate": _safe_div(unsupported, claim_total),
    }


def _dcg(relevances: Sequence[int]) -> float:
    return sum(
        relevance / math.log2(index + 2)
        for index, relevance in enumerate(relevances)
    )


def rag_metrics(qa_cases: Sequence[Mapping[str, object]]) -> dict[str, float]:
    """Calculate Recall@3/5, MRR, and binary nDCG over QA retrieval cases."""

    def unique_in_order(values: Iterable[object]) -> list[object]:
        """Keep the first rank for each chunk so duplicates cannot inflate nDCG."""

        result: list[object] = []
        seen: set[object] = set()
        for value in values:
            try:
                if value in seen:
                    continue
                seen.add(value)
            except TypeError:
                # Chunk IDs are normally strings. Ignore an invalid/unhashable
                # entry rather than making the whole offline evaluation fail.
                continue
            result.append(value)
        return result

    recall_at_3: list[float] = []
    recall_at_5: list[float] = []
    reciprocal_ranks: list[float] = []
    ndcgs: list[float] = []
    for case in qa_cases:
        relevant = set(case.get("relevant_chunk_ids", []))
        retrieved = unique_in_order(case.get("retrieved_chunk_ids", []))
        recall_at_3.append(
            _safe_div(len(set(retrieved[:3]) & relevant), len(relevant))
        )
        recall_at_5.append(
            _safe_div(len(set(retrieved[:5]) & relevant), len(relevant))
        )
        first_rank = next(
            (index + 1 for index, chunk_id in enumerate(retrieved) if chunk_id in relevant),
            None,
        )
        reciprocal_ranks.append(1 / first_rank if first_rank else 0.0)
        relevance = [int(chunk_id in relevant) for chunk_id in retrieved[:5]]
        ideal = [1] * min(len(relevant), 5)
        ndcgs.append(_safe_div(_dcg(relevance), _dcg(ideal)))
    return {
        "recall_at_3": _macro(recall_at_3),
        "recall_at_5": _macro(recall_at_5),
        "mrr": _macro(reciprocal_ranks),
        "ndcg": _macro(ndcgs),
    }


def _actual_abstention(case: Mapping[str, object]) -> bool:
    return bool(
        case.get("support_status") == "insufficient"
        or case.get("retrieval_confidence") == "low"
        or case.get("insufficient_information") is True
    )


def _qa_evidence_coverage(case: Mapping[str, object]) -> float:
    """Compute coverage from claim statuses, never from a self-reported score.

    The application defines evidence coverage as fully supported claims divided
    by all claims. Partial, uncertain, and unsupported claims therefore do not
    count as covered. For legacy predictions without claim-level records, use
    the independently annotated expected evidence IDs as a conservative
    fallback.
    """

    claims = case.get("claims", []) or []
    if claims:
        valid_claims = [claim for claim in claims if isinstance(claim, Mapping)]
        if valid_claims:
            supported = sum(
                claim.get("claim_support_status") == "supported"
                for claim in valid_claims
            )
            return _safe_div(supported, len(valid_claims))

    expected_ids = _string_set(case.get("expected_evidence_ids", []))
    predicted_ids = _string_set(case.get("evidence_ids", []))
    if expected_ids:
        return _safe_div(len(expected_ids & predicted_ids), len(expected_ids))
    return 0.0


def qa_metrics(qa_cases: Sequence[Mapping[str, object]]) -> dict[str, float]:
    """Evaluate answer key-point accuracy and groundedness from predictions."""

    answer_scores: list[float] = []
    groundedness: list[float] = []
    coverage: list[float] = []
    abstention: list[float] = []
    hallucination: list[float] = []
    for case in qa_cases:
        answer = _normalise(case.get("answer", ""))
        points = [_normalise(point) for point in case.get("expected_answer_points", [])]
        answer_scores.append(
            _safe_div(sum(point in answer for point in points), len(points))
            if points
            else float(not answer)
        )
        claims = case.get("claims", []) or []
        valid_claims = [claim for claim in claims if isinstance(claim, Mapping)]
        if valid_claims:
            supported = sum(
                claim.get("claim_support_status") == "supported"
                for claim in valid_claims
            )
            unsupported = sum(
                claim.get("claim_support_status") == "unsupported"
                for claim in valid_claims
            )
            groundedness.append(_safe_div(supported, len(valid_claims)))
            hallucination.append(_safe_div(unsupported, len(valid_claims)))
        else:
            expected_ids = _string_set(case.get("expected_evidence_ids", []))
            predicted_ids = _string_set(case.get("evidence_ids", []))
            groundedness.append(
                _safe_div(len(expected_ids & predicted_ids), len(expected_ids))
                if expected_ids
                else 0.0
            )
            hallucination.append(0.0)
        coverage.append(_qa_evidence_coverage(case))
        abstention.append(
            float(_actual_abstention(case) == bool(case.get("should_abstain", False)))
        )
    return {
        "answer_accuracy": _macro(answer_scores),
        "groundedness": _macro(groundedness),
        "evidence_coverage": _macro(coverage),
        "abstention_accuracy": _macro(abstention),
        "hallucination_rate": _macro(hallucination),
    }


def agent_metrics(
    gold_records: Sequence[Mapping[str, object]],
    prediction_records: Mapping[str, Mapping[str, object]],
) -> dict[str, float]:
    retry_rates: list[float] = []
    repair_success: list[float] = []
    workflow_success: list[float] = []
    for record in gold_records:
        prediction = prediction_records.get(str(record.get("paper_id")), {}).get(
            "agent", {}
        )
        retry_count = int(prediction.get("evidence_retry_count", 0) or 0)
        retry_rates.append(float(retry_count > 0))
        attempted = int(prediction.get("repair_attempted", 0) or 0)
        successful = int(prediction.get("repair_successful", 0) or 0)
        repair_success.append(_safe_div(successful, attempted) if attempted else 0.0)
        workflow_success.append(float(prediction.get("workflow_success", False)))
    return {
        "evidence_retry_rate": _macro(retry_rates),
        "repair_success_rate": _macro(repair_success),
        "workflow_success_rate": _macro(workflow_success),
    }


def engineering_metrics(
    prediction_records: Mapping[str, Mapping[str, object]],
) -> dict[str, float]:
    records = list(prediction_records.values())
    latencies = [float(item.get("latency_seconds", 0.0) or 0.0) for item in records]
    latencies_sorted = sorted(latencies)
    if latencies_sorted:
        p95_index = min(
            len(latencies_sorted) - 1,
            math.ceil(len(latencies_sorted) * 0.95) - 1,
        )
        p95 = latencies_sorted[p95_index]
    else:
        p95 = 0.0
    return {
        "average_latency_seconds": _macro(latencies),
        "p95_latency_seconds": p95,
        "llm_calls_per_paper": _macro(
            float(item.get("llm_calls", 0) or 0) for item in records
        ),
        "input_tokens": _macro(
            float(item.get("input_tokens", 0) or 0) for item in records
        ),
        "output_tokens": _macro(
            float(item.get("output_tokens", 0) or 0) for item in records
        ),
        "estimated_cost_usd": sum(
            float(item.get("estimated_cost_usd", 0.0) or 0.0) for item in records
        ),
    }


def evaluate_benchmark(
    gold_records: Sequence[Mapping[str, object]],
    qa_cases: Sequence[Mapping[str, object]],
    predictions: Mapping[str, object],
) -> dict[str, object]:
    """Compute all benchmark groups from JSON-compatible records."""

    prediction_records = predictions.get("papers", {})
    prediction_qa_by_id = {
        str(item.get("case_id")): item for item in predictions.get("qa", [])
    }
    merged_qa = [
        {
            **gold_case,
            **prediction_qa_by_id.get(str(gold_case.get("case_id")), {}),
        }
        for gold_case in qa_cases
    ]
    return {
        "schema_version": "paperpilot-eval-v1",
        "paper_count": len(gold_records),
        "qa_case_count": len(qa_cases),
        "structured_extraction": structured_extraction_metrics(
            gold_records, prediction_records
        ),
        "evidence": evidence_metrics(gold_records, prediction_records),
        "rag": rag_metrics(merged_qa),
        "qa": qa_metrics(merged_qa),
        "agent": agent_metrics(gold_records, prediction_records),
        "engineering": engineering_metrics(prediction_records),
    }
