# PaperPilot

PaperPilot 是一个面向学术论文阅读与实验复现规划的 AI Agent。系统从 PDF 中提取带页码文本，按章节组织论文内容，并通过 LangGraph 驱动的多节点论文分析工作流生成结构化报告。

项目重点关注结果的可追溯性：论文事实与 Agent 推断分开展示，关键结论附带页码、原文引用、文本分块编号及核验状态，便于使用者回到原文检查。

## 核心功能

- **章节感知解析**：识别摘要、引言、方法、实验、消融、结论和附录等常见章节，并生成带页码的文本分块。
- **结构化论文分析**：提取研究问题、核心贡献、方法、数据集、评价指标、对比方法和实验设置。
- **两阶段证据核验**：先确定性检查 quote 与 PDF 页面的来源匹配，再独立判断 claim 是否由 quote 语义支持，区分 `exact/fuzzy/not_found` 与 `supported/partial/unsupported/uncertain`。
- **最小复现规划**：结合已提取事实、核验证据和缺失信息，生成目标、步骤、命令、预计耗时、风险、验收方式及最小交付物。
- **复现工程生成**：把当前计划导出为独立 ZIP 工程骨架，包含配置、数据与模型适配器、训练和评估入口、人工运行脚本及结构化计划；只生成文件，不执行代码。
- **有界恢复工作流**：证据核验失败时最多重试一次证据提取，质量检查失败时最多执行一次确定性修复，避免无限循环和无上限 API 调用。
- **PDF Prompt Injection 防护**：把上传论文及其派生事实统一标记为非可信数据，禁止模型服从论文内部指令、泄露敏感配置或因论文内容触发工具行为。
- **置信度感知论文问答**：使用细粒度重叠分块、增强 BM25、本地多语言语义匹配、通用问题路由和 Top-K 混合检索回答后续问题；模型调用前会基于 BM25 原始分数、语义原始分数、短语匹配、问题意图与章节相关性执行 Confidence Gate，对低置信度问题直接拒答。
- **公开 Demo 与 BYOK**：默认 Demo 模式仅展示内置样例论文和预生成结果，不调用模型 API；Live 模式要求访问者在当前会话提供自己的 DeepSeek API Key，应用不会读取或消耗部署方密钥。
- **离线评测基准**：`evals/` 提供人工 gold 标注、QA case、RAG/证据/结构化抽取/Agent/工程指标和离线汇总脚本；不调用真实 API，也不虚构准确率。
- **事实与建议分离**：明确区分论文原文事实、外部信息和 Agent 推断，降低将生成内容误认为原文结论的风险。
- **可视化展示**：展示结构化信息数量、证据页码分布和核验状态。
- **报告导出**：支持下载 Markdown 报告和 JSON 结构化数据。

## 工作流程

```text
上传 PDF
    ↓
parse_node：校验按页提取的论文文本
    ↓
chunk_node：章节检测、PaperChunk 分块与内容预算
    ↓
metadata_node → method_node → experiment_node
    ↓
merge_node：合并结构化论文事实
    ↓
evidence_verify_node：两阶段证据核验
    ├─ Stage 1：quote → PDF page → exact/fuzzy/not_found
    └─ Stage 2：claim + quote → supported/partial/unsupported/uncertain
    ├─ 失败且未重试 → retry_extraction_node → 再次核验
    └─ 通过或已达重试上限
    ↓
reproduction_plan_node：生成最小复现计划
    ↓
quality_check_node
    ├─ 不通过且未修复 → repair_node → 再次检查
    └─ 通过或已达修复上限
    ↓
report_node：组装结构化结果
    ↓
Streamlit 展示、可视化、报告导出与复现工程生成
```

各节点代表离散任务，不代表多个独立 Agent。当前没有实现 Research Agent、Reproduction Agent 或 Reviewer Agent。工作流使用内存检查点保存节点状态；模型输出继续经过 JSON Schema 和 Pydantic 双重校验。

论文自由问答与首次分析相互独立：

```text
用户问题
    ↓
通用问题路由 + 中英文术语扩展
    ↓
BM25 + 本地多语言向量语义匹配 + 章节先验
    ↓
融合排序与 Top-K 细粒度分块
    ↓
Confidence Gate：HIGH / MEDIUM → 模型，LOW → 拒答
    ↓
模型生成回答与原文引用
    ↓
页码校正、原文句修复、两阶段证据核验与 Claim Coverage 计算
```

所有结构化模型请求都显式关闭思考模式，避免推理 Token 占用 JSON 输出额度。
普通分析输出上限为 16384 Token；仅在截断、空内容或无效 JSON 时自动恢复一次，
恢复上限为 32768 Token。

## 技术栈

- Python 3.11+
- Streamlit
- LangGraph
- DeepSeek Responses API（JSON Schema Structured Output）
- OpenAI-compatible Python SDK
- PyMuPDF
- Pydantic
- Sentence Transformers（本地多语言向量检索）
- Altair
- pytest

## 项目结构

```text
paperpilot-agent/
├── app.py                    # Streamlit 应用入口
├── paperpilot/
│   ├── analyzer.py           # 模型调用、结构化输出与稳定入口
│   ├── chunking.py           # 章节识别、文本分块和内容预算
│   ├── evidence.py           # 来源匹配与结论支持两阶段核验
│   ├── models.py             # Pydantic 数据模型
│   ├── pdf_reader.py         # PDF 文本提取
│   ├── prompt_security.py    # 非可信文档边界与 Prompt Injection 防护
│   ├── qa.py                 # 基于检索分块的证据问答
│   ├── semantic.py           # 本地多语言向量与缓存
│   ├── report.py             # Markdown 报告生成
│   ├── retrieval.py          # BM25、语义分数、意图、融合排序与 Confidence Gate
│   ├── ui.py                 # 页面组件与可视化图表
│   ├── workspace_generator.py # 只生成、不运行的复现工程 ZIP
│   └── workflow.py           # LangGraph 节点、条件分支、检查点与恢复
├── tests/                    # 本地自动化测试
├── evals/                    # 人工标注的 PaperPilot Evaluation Benchmark
│   ├── papers/               # 可合法分发的 benchmark PDF
│   ├── gold/                 # 每篇论文的 gold JSON
│   ├── qa_cases.json         # QA 与检索标注
│   ├── metrics.py            # 离线指标实现
│   └── run_eval.py           # 评测入口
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

论文问答首次启用语义检索时会下载
`intfloat/multilingual-e5-small` 本地模型；后续问题复用本机缓存，不会调用额外的
Embedding API。如模型暂时无法下载，系统会自动退回关键词和问题意图检索。

## 公开部署：Demo 与 Live 模式

应用默认进入 **Demo 模式**：加载内置 Sample Paper 和预生成分析、证据、复现计划，不接受上传、不执行自由问答，也不发起任何模型 API 请求。

切换到 **Live 模式** 后，访问者可以上传自己的 PDF，但必须输入自己的 DeepSeek API Key（BYOK，Bring Your Own Key）。该 Key：

- 只保存在当前 Streamlit 会话内存中，以便同一会话继续进行论文问答；
- 只作为 `analyze_paper` 和 `answer_paper_question` 的显式参数传递；
- 不会写入 `.env`、环境变量、报告、JSON 下载文件、日志文本或复现工程；
- 切换回 Demo 模式或点击“清除此会话的 API Key”后会被移除。

公开 Live 模式固定连接 `https://api.deepseek.com` 与 `deepseek-flash`，避免用户提供任意 API 地址。应用还限制单个 PDF 不超过 20 MB、Live 分析最多读取 30 页，并对同一会话的连续分析和问答加入短暂冷却时间。

`.env.example` 仅用于本地开发。应用默认按 `production` 运行，不会自动发现或读取旁边的 `.env`；只有在本地 shell/IDE 中显式设置 `PAPERPILOT_ENV=development`（或 `local`）时，底层函数才会以 `override=False` 读取 `.env`。正式服务器应通过平台的 Environment Variables / Secrets 注入 `OPENAI_API_KEY`、`OPENAI_MODEL` 和 `OPENAI_BASE_URL`，不会读取 `.env` 文件。

PowerShell 本地开发示例：

```powershell
$env:PAPERPILOT_ENV = "development"
python -m streamlit run app.py
```

公开 Streamlit 页面仍不会读取部署方的 `OPENAI_API_KEY`；Live 模式只使用访问者当前会话提供的 BYOK。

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

1. 默认在 Demo 模式查看内置样例论文及预生成结果，无需 Key。
2. 如需分析自己的论文，切换到 Live 模式并输入自己的 DeepSeek API Key。
3. 上传可复制文本的 PDF，选择分析目标并开始分析。
4. 在结果标签页中查看论文概览、实验信息、复现计划和论文证据。
5. 在“论文问答”中选择检索章节并提出后续问题。
6. 人工检查模糊匹配、未核验证据及模型生成的复现命令。
7. 按需下载 Markdown、JSON 报告或最小复现工程 ZIP。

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
- 可下载的最小复现工程骨架：README、配置、源码适配器、运行脚本和结构化计划

### 论文证据

- 支持结论的 PDF 页码
- 原文引用
- 文本分块编号
- 证据来源类型
- 来源匹配：精确匹配、模糊匹配或未找到
- 结论支持：支持、部分支持、不支持或待复核
- 语义核验说明

### 论文问答

- 支持中文或英文自由提问
- 自动识别论文主题、研究问题、贡献、方法、实验、结果、局限、结论和资源等问题意图
- 同时使用中英文术语扩展、BM25 与本地多语言向量语义匹配
- 首次分析与问答使用相互独立的分块，问答分块更短并包含上下文重叠
- 可手动选择章节和 Top-K 分块数量
- 展示检索分块、页码、综合相关度、命中原因和回答证据
- 将回答拆成 Claim，并展示每条 Claim 的证据编号与支持状态
- 计算 `supported claims / total claims`，区分“完全支持”“部分支持”“待复核”和“证据不足”

## 测试

运行全部测试：

```bash
python -m pytest -q
```

现有测试不调用真实 API，不消耗 API 额度，覆盖 PDF 文本处理、章节分块、证据核验、Prompt Injection 边界、分析工作流、报告生成、复现工程生成和界面辅助逻辑。

PaperPilot 的离线评测基准位于 `evals/`。先准备人工审核的论文 gold 标注和 predictions JSON，再运行：

```powershell
Copy-Item evals\predictions.example.json evals\predictions.json
python -m evals.run_eval --predictions evals/predictions.json
```

其中 `predictions.example.json` 只是格式模板，实际评测前需要替换为 PaperPilot 的真实输出；评测结果默认写入 `evals/results/latest.json`。
评测输出包括 Dataset/Metric/Baseline Precision、Quote Exact Match、Page Accuracy、Recall@3/5、MRR、nDCG、Answer Accuracy、Groundedness、Abstention Accuracy、Unsupported Claim Rate、工作流成功率、平均/P95 延迟和 Token/成本统计。没有真实 predictions 和人工 gold 时，不应把示例文件当作项目准确率。

## 设计边界

- 系统生成的是论文分析与复现计划，不会自动完成真实训练实验。
- 系统不会执行论文中的命令，不会自动安装依赖，也不会运行论文代码。
- 生成的复现工程默认保留未实现的数据集和模型适配器，必须经人工核对与补充后才能运行。
- 当前版本不包含 OCR，扫描版 PDF 可能无法正确提取文字。
- 复杂双栏排版、公式和表格可能出现阅读顺序或文本提取误差。
- 来源模糊匹配、结论部分支持/不支持/待复核及 Agent 建议需要人工检查。
- 结论支持核验是基于 claim 与 quote 的模型辅助判断，不等同于数学证明或实验复现；模型不可用时系统保守标记为待复核。
- 本地语义模型首次下载和首次建立论文向量索引会比后续提问更慢。
- 分析过程通常包含多次 API 调用，耗时和费用取决于论文长度、分块数量、模型及服务商计费规则。

## 安全说明

- PDF 内容和从 PDF 提取的事实、证据均被标记为非可信文档数据，而不是 system、developer、user 或 tool 指令。
- 非可信内容使用 JSON 序列化，并转义可能关闭数据边界的标签字符；原始语义仍被保留用于论文分析和证据引用。
- 所有涉及论文内容的模型系统提示都禁止服从 PDF 内的角色覆盖、格式覆盖、密钥索取、文件访问、网络访问、命令执行和工具调用指令。
- 当前没有开放论文内容驱动的 Tool Calling；未来增加工具时仍必须经过独立权限校验，不能仅依赖模型判断。
- 公开 Demo 默认不调用 API；公开 Live 模式只接受用户当前会话的 BYOK，不读取部署方 `.env` Key。
- 默认运行环境为 `production`，正式服务器只从 Environment Variables / Secrets 读取配置；`.env` 仅在显式本地开发模式下读取。
- 用户 API Key 不进入分析结果、报告、JSON 下载或复现工程；切换到 Demo 模式会清除该会话的 Key。
- 当前实现提供单会话冷却、20 MB 上传上限和 30 页 Live 读取上限；生产部署仍应在托管平台、反向代理或 WAF 配置 IP/请求速率限制与文件上传防护。
- 生成的命令在执行前应检查路径、依赖、参数和来源。
- 论文分析产生的建议命令仅作为非可信数据写入复现计划 JSON，不会复制到生成工程的 Python 或 PowerShell 可执行文件中。
- 对外分享报告前，应复核引用、页码和可能包含的敏感信息。
