# PaperPilot Evaluation Benchmark

`pytest` verifies that the implementation follows its design. This benchmark
adds a separate, human-labelled evaluation layer for measuring whether the
system is accurate on papers and questions.

## Directory structure

```text
evals/
├── papers/              # benchmark PDFs; add only files you may redistribute
├── gold/                # one human-reviewed JSON annotation per paper
├── qa_cases.json        # question, relevant chunks, answer points, abstention label
├── metrics.py           # deterministic metric functions
├── run_eval.py          # offline CLI; never calls an LLM API
└── results/             # generated metrics JSON, ignored except for .gitkeep
```

The repository includes a small `paper_01.json` schema example based on the
bundled demonstration text. It is not a substitute for a real, licensed PDF
benchmark set. Add real papers and independently reviewed gold labels before
reporting numbers.

## Prediction schema

Create a JSON file with this shape after running PaperPilot:

```json
{
  "papers": {
    "paper_01": {
      "structured": {
        "datasets": ["..."],
        "metrics": ["..."],
        "baselines": ["..."],
        "experiment_setup": ["..."]
      },
      "evidence": [
        {
          "id": "EV-001",
          "page": 1,
          "quote": "...",
          "claim_support_status": "supported"
        }
      ],
      "agent": {
        "workflow_success": true,
        "evidence_retry_count": 0,
        "repair_attempted": 0,
        "repair_successful": 0
      },
      "latency_seconds": 12.4,
      "llm_calls": 3,
      "input_tokens": 12000,
      "output_tokens": 3000,
      "estimated_cost_usd": 0.02
    }
  },
  "qa": [
    {
      "case_id": "paper_01_q1",
      "answer": "...",
      "retrieved_chunk_ids": ["chunk-004", "chunk-002"],
      "evidence_ids": ["EV-002"],
      "claims": [
        {"claim_support_status": "supported"}
      ],
      "evidence_coverage": 1.0,
      "support_status": "supported",
      "retrieval_confidence": "high",
      "insufficient_information": false
    }
  ]
}
```

For a quick dry run, copy the non-authoritative template and then replace its
empty values with the actual PaperPilot outputs:

```powershell
Copy-Item evals\predictions.example.json evals\predictions.json
```

`predictions.example.json` only checks the file format; it must not be used as
an accuracy result.

## Run

From the repository root:

```powershell
python -m evals.run_eval --predictions evals/predictions.json
```

The command writes `evals/results/latest.json` by default. It never calls the
DeepSeek API, never reads an API key, and does not modify production results.

## Metrics

- **Structured Extraction**: `dataset_precision`, `dataset_recall`, `metric_precision`, `metric_recall`, `baseline_precision`, `baseline_recall`, `experiment_setup_accuracy`.
- **Evidence**: `quote_exact_match_rate`, `page_accuracy`, `claim_support_precision`, `unsupported_claim_rate`.
- **RAG**: `recall_at_3`, `recall_at_5`, `mrr`, `ndcg`.
- **QA**: `answer_accuracy`, `groundedness`, `evidence_coverage`, `abstention_accuracy`, `hallucination_rate`.
- **Agent**: `evidence_retry_rate`, `repair_success_rate`, `workflow_success_rate`.
- **Engineering**: `average_latency_seconds`, `p95_latency_seconds`, `llm_calls_per_paper`, `input_tokens`, `output_tokens`, `estimated_cost_usd`.

Metrics are macro-averaged across papers or QA cases where applicable. QA
Evidence Coverage and Groundedness are recomputed from claim-level support
statuses (or, for legacy records without claims, the annotated evidence IDs);
the evaluator does not trust a self-reported `evidence_coverage` value.
Duplicate retrieved chunk IDs are counted only at their first rank. The
benchmark deliberately does not invent accuracy numbers: meaningful results
require real predictions and human-reviewed gold annotations.

## Platform execution records

Version 3.1 also includes `platform_metrics.py` for recorded task outcomes and
tool invocations. This is separate from human-labelled answer quality.

```powershell
.\.venv-platform\Scripts\python.exe -m evals.platform_metrics --runs evals\platform_runs.json --output evals\results\platform.json
```

The input is an array of actual recorded runs. Fields include `status`,
`outcome`, `tools` (objects with `status`), `artifacts` (objects with `kind`),
optional `expected_artifact_kind` and `latency_seconds`. The script measures
fulfilled tasks, tool success/failure/no-match, expected artifact delivery and
recorded latency. Missing observations are `null`, not invented zero timings.
It makes no model calls. Do not report these execution statistics as factual
accuracy or calibrated confidence.
