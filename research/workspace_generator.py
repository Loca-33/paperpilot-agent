"""Generate a reviewable reproduction workspace without executing any code."""

from __future__ import annotations

from io import BytesIO
import json
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from research.models import PaperAnalysis


WORKSPACE_ROOT = "paper-reproduction"
_MAX_TEXT_LENGTH = 4_000


def _clean_text(value: object, *, fallback: str = "未提供") -> str:
    """Normalize generated text before placing it in a user-facing artifact."""

    text = str(value or "")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:_MAX_TEXT_LENGTH] or fallback


def _safe_source_name(source_filename: str | None) -> str:
    source_name = (source_filename or "paper.pdf").replace("\\", "/").rsplit("/", 1)[-1]
    safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", source_name)
    safe_name = re.sub(r"\s+", "_", safe_name).strip(" ._")
    return safe_name[:120].rstrip(" ._") or "paper.pdf"


def _markdown_text(value: object, *, fallback: str = "未提供") -> str:
    text = _clean_text(value, fallback=fallback)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _markdown_list(values: list[str], *, fallback: str = "未提供") -> str:
    cleaned = [_markdown_text(value) for value in values if str(value or "").strip()]
    return "\n".join(f"- {value}" for value in cleaned) or f"- {fallback}"


def _build_readme(analysis: PaperAnalysis, source_filename: str) -> str:
    steps = []
    for step in sorted(analysis.reproduction_steps, key=lambda item: item.order):
        steps.append(
            f"{step.order}. **{_markdown_text(step.task)}**  \n"
            f"   预计耗时：{_markdown_text(step.estimated_time)}；"
            f"难度：{_markdown_text(step.difficulty)}  \n"
            f"   预期产物：{_markdown_text(step.expected_output)}  \n"
            f"   验收方式：{_markdown_text(step.verification)}"
        )

    return rf"""# 最小论文复现工程

> 本工程由 PaperPilot 根据研究资料与实验计划生成。它只提供工程骨架和复现计划，生成过程没有运行论文代码、安装依赖或访问网络。轻量计划不等于完整论文分析，配置仍需人工核对。

## 论文与目标

- 论文：{_markdown_text(analysis.title)}
- 来源文件：{_markdown_text(source_filename)}
- 最小复现目标：{_markdown_text(analysis.reproduction_goal)}
- 预计难度：{_markdown_text(analysis.estimated_difficulty)}
- 预计时间：{_markdown_text(analysis.estimated_duration)}
- 建议硬件：{_markdown_text(analysis.hardware_requirements)}

## 已提取的实验线索

### 数据集

{_markdown_list(analysis.datasets)}

### 评价指标

{_markdown_list(analysis.metrics)}

### 实验设置

{_markdown_list(analysis.experiment_setup)}

## 最小复现步骤

{chr(10).join(steps) or '未生成复现步骤。'}

模型建议的原始命令只保存在 `reproduction_plan.json` 中作为待审核数据，没有写入任何可执行脚本。

## 工程结构

```text
paper-reproduction/
├── README.md
├── requirements.txt
├── configs/
│   └── baseline.yaml
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── scripts/
│   └── run_baseline.ps1
└── reproduction_plan.json
```

## 使用顺序

1. 人工核对 `reproduction_plan.json`、论文证据、数据许可和依赖来源。
2. 修改 `configs/baseline.yaml` 中的数据路径和训练参数。
3. 在 `src/dataset.py` 中实现真实的数据加载与划分。
4. 在 `src/model.py` 中实现论文模型或可比较的最小基线。
5. 检查所有源码及 `scripts/run_baseline.ps1` 后，再自行创建虚拟环境并安装依赖。
6. 只有在确认代码和配置安全后，才手动运行基线脚本。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.\scripts\run_baseline.ps1
```

## 重要边界

- `dataset.py` 和 `model.py` 默认会抛出 `NotImplementedError`，防止未适配论文就误运行。
- 配置中的 CPU、随机种子和轮数只是安全的起始值，不代表论文原始设置。
- PaperPilot 不保证模型建议命令、依赖版本或外部资源可信；执行前必须人工检查。
- 本工程没有包含论文 PDF、API Key、`.env` 或本机路径中的其他文件。
"""


def _build_config(analysis: PaperAnalysis, source_filename: str) -> str:
    dataset_name = analysis.datasets[0] if analysis.datasets else "TODO"
    metric_name = analysis.metrics[0] if analysis.metrics else "TODO"

    # JSON strings are valid YAML scalars and safely preserve special characters.
    return f"""project:
  title: {json.dumps(_clean_text(analysis.title), ensure_ascii=False)}
  source_pdf: {json.dumps(source_filename, ensure_ascii=False)}
  reproduction_goal: {json.dumps(_clean_text(analysis.reproduction_goal), ensure_ascii=False)}

execution:
  seed: 42
  device: "cpu"

data:
  name: {json.dumps(_clean_text(dataset_name), ensure_ascii=False)}
  path: "data/raw"

model:
  name: "baseline"

training:
  epochs: 10
  learning_rate: 0.001

evaluation:
  primary_metric: {json.dumps(_clean_text(metric_name), ensure_ascii=False)}

output:
  directory: "outputs"
"""


def _build_plan_payload(
    analysis: PaperAnalysis,
    source_filename: str,
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "generator": "PaperPilot",
        "execution_status": "not_executed",
        "automatic_execution": False,
        "source_pdf": source_filename,
        "paper": {
            "title": _clean_text(analysis.title),
            "authors": [_clean_text(value) for value in analysis.authors],
            "code_url": (
                _clean_text(analysis.code_url, fallback="") or None
            ),
            "dataset_url": (
                _clean_text(analysis.dataset_url, fallback="") or None
            ),
        },
        "plan": {
            "goal": _clean_text(analysis.reproduction_goal),
            "estimated_difficulty": analysis.estimated_difficulty,
            "estimated_duration": _clean_text(analysis.estimated_duration),
            "hardware_requirements": _clean_text(analysis.hardware_requirements),
            "steps": [
                {
                    "order": step.order,
                    "task": _clean_text(step.task),
                    "estimated_time": _clean_text(step.estimated_time),
                    "difficulty": step.difficulty,
                    "tools": [_clean_text(tool) for tool in step.tools],
                    "suggested_command_untrusted": _clean_text(
                        step.command,
                        fallback="",
                    ),
                    "expected_output": _clean_text(step.expected_output),
                    "verification": _clean_text(step.verification),
                }
                for step in sorted(
                    analysis.reproduction_steps,
                    key=lambda item: item.order,
                )
            ],
            "risks": [_clean_text(value) for value in analysis.risks],
            "minimum_deliverables": [
                _clean_text(value) for value in analysis.minimum_deliverables
            ],
        },
        "manual_review_required": [
            "论文证据与页码",
            "数据集许可和下载来源",
            "依赖包名称与版本",
            "所有建议命令和外部链接",
            "数据加载与模型实现",
        ],
    }


_DATASET_PY = '''"""Dataset adapter for the minimum reproduction.

Implement this file only after checking the paper, dataset license, and local paths.
"""


def load_dataset(config: dict):
    """Return train, validation, and test data for the selected paper."""

    raise NotImplementedError(
        "Implement src/dataset.py for the paper before running the experiment."
    )
'''


_MODEL_PY = '''"""Model adapter for the minimum reproduction."""


def build_model(config: dict):
    """Build a model exposing fit() and save() methods."""

    raise NotImplementedError(
        "Implement src/model.py for the paper before running the experiment."
    )


def load_model(config: dict, checkpoint_path):
    """Load the trained checkpoint and return a model exposing evaluate()."""

    raise NotImplementedError(
        "Implement checkpoint loading in src/model.py before evaluation."
    )
'''


_TRAIN_PY = '''"""Training entry point for the user-reviewed baseline."""

import argparse
import json
from pathlib import Path

import yaml

from dataset import load_dataset
from model import build_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    train_data, validation_data, _ = load_dataset(config)
    model = build_model(config)
    model.fit(train_data, validation_data)

    output_dir = Path(config["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "model_checkpoint"
    if not hasattr(model, "save"):
        raise NotImplementedError(
            "The adapted model must implement save(checkpoint_path)."
        )
    model.save(checkpoint_path)
    metadata = {
        "status": "trained",
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
    }
    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
'''


_EVALUATE_PY = '''"""Evaluation entry point for the user-reviewed baseline."""

import argparse
import json
from pathlib import Path

import yaml

from dataset import load_dataset
from model import load_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    _, _, test_data = load_dataset(config)
    output_dir = Path(config["output"]["directory"])
    checkpoint_path = output_dir / "model_checkpoint"
    model = load_model(config, checkpoint_path)
    if not hasattr(model, "evaluate"):
        raise NotImplementedError(
            "Implement model.evaluate() or adapt src/evaluate.py before running."
        )
    metrics = model.evaluate(test_data)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "evaluation_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
'''


_RUN_BASELINE_PS1 = r'''$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

Write-Host "Review the generated source and configuration before continuing."
python .\src\train.py --config .\configs\baseline.yaml
python .\src\evaluate.py --config .\configs\baseline.yaml
'''


def _write_text(archive: ZipFile, relative_path: str, content: str) -> None:
    """Write deterministic UTF-8 text to a fixed path inside the archive."""

    info = ZipInfo(f"{WORKSPACE_ROOT}/{relative_path}")
    info.date_time = (1980, 1, 1, 0, 0, 0)
    info.compress_type = ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    archive.writestr(info, content.encode("utf-8"))


def build_reproduction_workspace(
    analysis: PaperAnalysis | dict,
    source_filename: str | None = None,
) -> bytes:
    """Return a deterministic ZIP workspace; never write files or execute code."""

    validated = (
        analysis
        if isinstance(analysis, PaperAnalysis)
        else PaperAnalysis.model_validate(analysis)
    )
    safe_source_name = _safe_source_name(source_filename)
    plan_payload = _build_plan_payload(validated, safe_source_name)
    files = {
        "README.md": _build_readme(validated, safe_source_name),
        "requirements.txt": "PyYAML>=6.0,<7.0\n",
        "configs/baseline.yaml": _build_config(validated, safe_source_name),
        "src/dataset.py": _DATASET_PY,
        "src/model.py": _MODEL_PY,
        "src/train.py": _TRAIN_PY,
        "src/evaluate.py": _EVALUATE_PY,
        "scripts/run_baseline.ps1": _RUN_BASELINE_PS1,
        "reproduction_plan.json": json.dumps(
            plan_payload,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    }

    buffer = BytesIO()
    with ZipFile(buffer, mode="w") as archive:
        for relative_path, content in files.items():
            _write_text(archive, relative_path, content)
    return buffer.getvalue()
