# PaperPilot

PaperPilot 是一个面向学术论文阅读与实验复现规划的 AI Agent。系统从 PDF 中提取带页码文本，按章节组织论文内容，并通过“事实提取—证据核验—复现规划”三阶段流程生成结构化分析报告。

项目重点关注结果的可追溯性：论文事实与 Agent 推断分开展示，关键结论附带页码、原文引用、文本分块编号及核验状态，便于使用者回到原文检查。

## 核心功能

- **章节感知解析**：识别摘要、引言、方法、实验、消融、结论和附录等常见章节，并生成带页码的文本分块。
- **结构化论文分析**：提取研究问题、核心贡献、方法、数据集、评价指标、对比方法和实验设置。
- **证据核验**：程序化检查引用文本与对应 PDF 页面，标记为精确匹配、模糊匹配或未核验。
- **最小复现规划**：结合已提取事实、核验证据和缺失信息，生成目标、步骤、命令、预计耗时、风险、验收方式及最小交付物。
- **事实与建议分离**：明确区分论文原文事实、外部信息和 Agent 推断，降低将生成内容误认为原文结论的风险。
- **可视化展示**：展示结构化信息数量、证据页码分布和核验状态。
- **报告导出**：支持下载 Markdown 报告和 JSON 结构化数据。

## 工作流程

```text
上传 PDF
    ↓
PyMuPDF 按页提取文本
    ↓
章节检测、PaperChunk 分块与内容分组
    ↓
Stage A：按论文概览、方法、实验等分组提取事实
    ↓
Stage B：核验 quote、page 与 chunk_id
    ↓
Stage C：基于事实、证据和缺失信息生成最小复现计划
    ↓
Responses API JSON Schema 约束 + Pydantic 二次校验
    ↓
Streamlit 展示、可视化与报告导出
```

Stage A 和 Stage C 调用大语言模型；Stage B 在本地完成文本匹配与证据状态判定。

## 技术栈

- Python 3.11+
- Streamlit
- DeepSeek Responses API（JSON Schema Structured Output）
- OpenAI-compatible Python SDK
- PyMuPDF
- Pydantic
- Altair
- pytest

## 项目结构

```text
paperpilot-agent/
├── app.py                    # Streamlit 应用入口
├── paperpilot/
│   ├── analyzer.py           # 三阶段分析流程与 API 调用
│   ├── chunking.py           # 章节识别、文本分块和内容预算
│   ├── evidence.py           # 引用与页码核验
│   ├── models.py             # Pydantic 数据模型
│   ├── pdf_reader.py         # PDF 文本提取
│   ├── report.py             # Markdown 报告生成
│   └── ui.py                 # 页面组件与可视化图表
├── tests/                    # 本地自动化测试
├── .streamlit/config.toml    # Streamlit 配置
├── .env.example              # 环境变量示例
└── requirements.txt          # Python 依赖
```

## 安装

### 1. 获取项目

```bash
git clone https://github.com/Loca-33/paperpilot-agent.git
cd paperpilot-agent
```

### 2. 创建虚拟环境

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS 或 Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. 安装依赖

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## API 配置

复制环境变量模板：

Windows PowerShell：

```powershell
Copy-Item .env.example .env
```

macOS 或 Linux：

```bash
cp .env.example .env
```

在项目根目录的 `.env` 中填写：

```env
OPENAI_API_KEY=your_deepseek_api_key_here
OPENAI_MODEL=deepseek-flash
OPENAI_BASE_URL=https://api.deepseek.com
```

环境变量名称沿用 OpenAI-compatible SDK 的通用配置方式，默认示例连接 DeepSeek API。模型名称应以对应平台当前文档为准。

请勿将真实 API Key 写入 `.env.example`、源代码或版本库。`.env` 已通过 `.gitignore` 排除。

## 运行

启动应用：

```bash
python -m streamlit run app.py
```

默认访问地址：

```text
http://localhost:8501
```

如需指定端口：

```bash
python -m streamlit run app.py --server.port 8505
```

然后访问：

```text
http://localhost:8505
```

## 使用方法

1. 上传可复制文本的 PDF 论文。
2. 选择“快速读懂论文”“提取实验配置”“制订最小复现计划”，或填写自定义分析目标。
3. 设置最大读取页数并开始分析。
4. 在“论文概览”“实验信息”“复现计划”和“论文证据”四个标签页中查看结果。
5. 人工检查模糊匹配、未核验证据及模型生成的复现命令。
6. 按需下载 Markdown 或 JSON 报告。

## 输出内容

### 论文概览

- 研究问题
- 核心贡献
- 方法概述
- 一句话结论

### 实验信息

- 数据集
- 评价指标
- 对比方法
- 实验设置
- 论文中缺失的信息
- 代码与数据资源链接

### 复现计划

- 最小复现目标
- 预计时间、难度与硬件要求
- 按顺序排列的复现步骤
- 每步的工具、命令、产物和验收方式
- 风险与最小交付物

### 论文证据

- 支持结论的 PDF 页码
- 原文引用
- 文本分块编号
- 证据来源类型
- 精确匹配、模糊匹配或未核验状态

## 测试

运行全部测试：

```bash
python -m pytest -q
```

现有测试不调用真实 API，不消耗 API 额度，覆盖 PDF 文本处理、章节分块、证据核验、分析结果组装、报告生成和界面辅助逻辑。

## 设计边界

- 系统生成的是论文分析与复现计划，不会自动完成真实训练实验。
- 系统不会执行论文中的命令，不会自动安装依赖，也不会运行论文代码。
- 当前版本不包含 OCR，扫描版 PDF 可能无法正确提取文字。
- 复杂双栏排版、公式和表格可能出现阅读顺序或文本提取误差。
- 模糊匹配、未核验证据及 Agent 建议需要人工检查。
- 分析过程通常包含多次 API 调用，耗时和费用取决于论文长度、分块数量、模型及服务商计费规则。

## 安全说明

- PDF 内容仅作为待分析数据，不应被视为可执行指令。
- API Key 仅保存在本地 `.env` 文件中。
- 生成的命令在执行前应检查路径、依赖、参数和来源。
- 对外分享报告前，应复核引用、页码和可能包含的敏感信息。
