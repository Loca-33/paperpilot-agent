"""Summarize recorded platform runs, separately from human-labelled QA quality.

python -m evals.platform_metrics --runs path/to/run_records.json --output evals/results/platform.json
Input: a JSON array of {status, outcome, tools: [...], artifacts: [...],
expected_artifact_kind?: string, latency_seconds?: number}.
No model calls or database access are performed.
"""

import argparse
import json
import math
from pathlib import Path


def summarize_runs(records):
    tools = [tool for record in records for tool in record.get('tools', [])]
    expected = [r for r in records if r.get('expected_artifact_kind')]
    latencies = sorted(float(r['latency_seconds']) for r in records if isinstance(r.get('latency_seconds'), (int, float)) and r['latency_seconds'] >= 0)
    def ratio(count, total):
        return count / total if total else None
    return {
        'schema_version': 'paperpilot-platform-runs-v1',
        'notice': 'Execution statistics only; these do not measure factual accuracy or calibrated confidence.',
        'run_count': len(records), 'tool_call_count': len(tools),
        'run_fulfillment_rate': ratio(sum(r.get('outcome') == 'fulfilled' for r in records), len(records)),
        'tool_success_rate': ratio(sum(t.get('status') in {'ok', 'succeeded'} for t in tools), len(tools)),
        'tool_failure_rate': ratio(sum(t.get('status') == 'failed' for t in tools), len(tools)),
        'tool_no_match_rate': ratio(sum(t.get('status') == 'no_match' for t in tools), len(tools)),
        'expected_artifact_cases': len(expected),
        'expected_artifact_rate': ratio(sum(any(a.get('kind') == r['expected_artifact_kind'] for a in r.get('artifacts', [])) for r in expected), len(expected)),
        'recorded_latency_cases': len(latencies),
        'average_latency_seconds': sum(latencies) / len(latencies) if latencies else None,
        'p95_latency_seconds': latencies[min(len(latencies)-1, max(0, math.ceil(len(latencies)*.95)-1))] if latencies else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    records = json.loads(args.runs.read_text(encoding='utf-8-sig'))
    if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
        parser.error('runs must be a JSON array of recorded run objects')
    result = summarize_runs(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
