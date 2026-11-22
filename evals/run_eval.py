"""Run the offline PaperPilot benchmark against exported predictions.

Example:
    python -m evals.run_eval --predictions evals/predictions.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .metrics import evaluate_benchmark


ROOT = Path(__file__).resolve().parent
GOLD_DIR = ROOT / "gold"
QA_CASES_PATH = ROOT / "qa_cases.json"
DEFAULT_OUTPUT = ROOT / "results" / "latest.json"


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_gold_records(gold_dir: Path = GOLD_DIR) -> list[dict[str, Any]]:
    return [
        _load_json(path)
        for path in sorted(gold_dir.glob("*.json"))
        if path.name != "README.json"
    ]


def run_evaluation(
    predictions_path: Path,
    output_path: Path = DEFAULT_OUTPUT,
    gold_dir: Path = GOLD_DIR,
    qa_cases_path: Path = QA_CASES_PATH,
) -> dict[str, object]:
    """Evaluate one exported prediction file and persist JSON metrics."""

    predictions = _load_json(predictions_path)
    gold_records = load_gold_records(gold_dir)
    qa_cases = _load_json(qa_cases_path)
    metrics = evaluate_benchmark(gold_records, qa_cases, predictions)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate PaperPilot predictions without calling an LLM API."
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="JSON exported in the schema documented by evals/README.md",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON path; defaults to evals/results/latest.json",
    )
    parser.add_argument(
        "--gold-dir",
        type=Path,
        default=GOLD_DIR,
        help="Directory containing one gold JSON file per paper",
    )
    parser.add_argument(
        "--qa-cases",
        type=Path,
        default=QA_CASES_PATH,
        help="QA case JSON path",
    )
    return parser


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    if not args.predictions.is_file():
        parser.error(
            f"预测文件不存在：{args.predictions}\n"
            "请先准备 predictions JSON；快速试运行可执行："
            " Copy-Item evals\\predictions.example.json evals\\predictions.json"
        )
    metrics = run_evaluation(
        predictions_path=args.predictions,
        output_path=args.output,
        gold_dir=args.gold_dir,
        qa_cases_path=args.qa_cases,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
