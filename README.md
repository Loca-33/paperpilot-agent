# PaperPilot

PaperPilot 是一个本地论文知识库与研究 Agent 平台。React 提供对话和资料管理界面，FastAPI 管理任务与数据，LangGraph 负责识别任务、准备上下文、执行和检查成果；开放式研究对话由 miiflow 决定工具调用，复杂论文分析使用独立分析子图。

使用自己的 **DeepSeek 官方 API Key**。可以不上传论文直接讨论概念，也可以检索个人资料与内置系统论文，生成可回到原文核对的分析、比较和实验计划。

## 核心功能

- **我的论文库**：上传、预览、检索、删除个人 PDF，创建个人资料集。每篇最大 20 MB，最多提取前 80 页。
- **系统论文库**：内置 24 篇经过来源核对的 AI / 大模型 / Agent 高被引代表论文目录。应用中只读，允许查看、检索、引用和比较，禁止上传、替换、编辑和删除。
- **持续研究对话**：正文流式显示、历史持久化、早期上下文摘要、按调用编号显示工具状态、停止与断线重连；失败时保留草稿及已生成成果。
- **文档身份与导航**：识别讲义、综述、研究论文等类型，提示标题冲突；支持修正个人展示标题、按章节补读、连续页内游标和引文定位。
- **LangGraph 论文分析**：分别提取概览、方法和实验，确定性核验引用来源，批量核验语义支持，再进行有限补取与质量检查。
- **实验结果表**：提取数据集、划分、方法、指标、数值、单位和协议，每行保留证据与核验状态。
- **专项比较**：逐篇覆盖 2～6 篇论文，列出方法、数据、指标与协议差异。未对齐评估条件时不自动按数值排名。
- **按重点刷新分析**：不同关注重点使用独立缓存；用户明确刷新时重新生成，旧报告仍保留。
- **研究笔记**：保存、检索和管理跨对话个人笔记。笔记作为研究线索，不自动视为论文原文。
- **外部论文查询**：通过 OpenAlex 获取真实论文元数据、原始链接与引用次数，受限时切换 arXiv/Crossref，并标明不同来源的引用口径；不自动下载或导入这些检索结果。
- **实验与复现规划**：结合论文事实、用户目标和硬件条件生成计划；支持无论文的实验设计。
- **成果导出**：阅读报告、结果表和比较支持 Markdown / JSON；论文关联的实验计划可导出工程 ZIP。只生成，不运行代码。

## 运行

需要 Python **3.11 或 3.12**、Node.js **22.12+**，或 Docker Desktop。

Windows PowerShell，在项目根目录执行：

```powershell
.\scripts\setup-platform.ps1
.\scripts\start-platform.ps1
```

打开 **[http://localhost:8000](http://localhost:8000)**，在左下角「本地研究空间」中填写 API Key 和账户可用的模型 ID。默认模型为 `deepseek-flash`，所有请求显式关闭思考模式。

安装脚本使用独立的 `.venv-platform`，无需激活环境。若终端禁止执行脚本，可先仅对当前终端设置：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

以后启动只需执行 `.\scripts\start-platform.ps1`。终端持续运行表示服务正在监听，Ctrl+C 停止。

### 获取系统论文公开全文

源码包含固定版本目录、作者、年份、OpenAlex 引用快照、摘要与原始来源链接。PDF 保存在本机数据目录，不把许可未明确的全文打包进源码或 Docker 镜像。

首次安装并获取公开 PDF：

```powershell
.\scripts\setup-platform.ps1 -DownloadSystemPapers
```

已有环境时，先停止 API 服务，再执行：

```powershell
.\.venv-platform\Scripts\python.exe -m server.app.catalog --download
```

下载只访问预置目录中的公开学术来源，不使用模型 Key，不执行论文代码。原文无法取得时保留摘要或元数据，并在界面明确标注；后续可以重试。2026-12-07 的本地验证取得了 21 篇公开 PDF，另外 3 篇保留摘要 / 元数据。具体来源与选择规则见 [系统目录说明](catalog/README.md)。

### Docker

```powershell
docker compose up --build -d
```

打开同一个 8000 地址。数据挂载到本机 `data/`，停止容器不会删除资料。

```powershell
docker compose logs -f
docker compose down
```

新机器可在镜像构建后、服务停止时获取系统全文：

```powershell
docker compose run --rm paperpilot python -m server.app.catalog --download
docker compose up -d
```

Docker 和 Python 启动方式使用同一端口，同一时间启动一种。Key 在网页填写，不使用旧版 `.env`。

### VS Code 开发

在 VS Code 打开项目目录，使用「PaperPilot FastAPI」调试配置，或分别启动：

```powershell
.\.venv-platform\Scripts\python.exe -m uvicorn server.app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir server --reload-dir research
```

另一个终端：

```powershell
cd web
npm run dev
```

开发页面为 [http://localhost:5173](http://localhost:5173)，Vite 同源代理到后端。使用单服务启动方式时，修改 React 后需在 `web/` 重新执行 `npm run build`。

## 使用方式

1. 连接自己的 DeepSeek Key。保存配置不会立即调用模型，发送问题才会在线验证。
2. 可以直接提问，也可以上传 PDF，或从系统论文库选择资料。
3. 「选择论文」可指定个人库、系统库或两者，并选择最多 6 篇。
4. 「自动融合」结合资料与模型解释；「仅依据论文」要求原文支持；「通用回答」不读取论文库。
5. 论文详情提供大纲、分析、实验结果表、按重点刷新和复现计划入口。
6. 多选论文后点击「专项比较」。研究笔记与外部发现入口位于论文库页面。
7. 点击引用查看来源与语义状态，点击成果卡片预览、下载。
8. 停止或服务重启后，论文详情会保留分析记录。需要继续时明确点击「从检查点继续」，重新配置 Key 后恢复。

保存后，API Key 和模型名称会加密写入本机数据目录。同一浏览器使用相同访问地址时，刷新、重开页面或重启服务后会自动恢复。可以在「本地研究空间」更换密钥、单独修改模型或清除配置。更换浏览器、清除网站 Cookie 或 Cookie 过期后需重新配置。调用模型时，相关论文文本和对话上下文会发给 DeepSeek。

## 架构与目录

```text
paperpilot_mvp/
├── server/app/                   # FastAPI、Agent、任务与业务服务
│   ├── main.py                   # HTTP、SSE、下载和静态页面
│   ├── runtime.py                # miiflow 任务执行、历史摘要、回答核验
│   ├── provider.py               # DeepSeek 适配与统一调用预算
│   ├── tools.py                  # 16 个研究工具
│   ├── workflows/                # 异步 LangGraph 与阶段数据结构
│   ├── library.py                # 个人 / 系统资料范围与检索
│   ├── catalog.py                # 系统目录导入和显式公开全文下载
│   ├── outlines.py               # 大纲与章节阅读
│   ├── comparison.py             # 有证据的专项比较
│   ├── discovery.py              # 多来源外部论文发现
│   ├── analysis.py               # 分析入口、实验规划与报告渲染
│   ├── storage.py                # SQLite、迁移、只读约束与个人笔记
│   └── schemas.py                # API 数据结构
├── research/                     # 活跃的论文解析、分块、核验和工程生成
├── web/src/                      # React + TypeScript 前端
│   └── components/               # 共享界面、知识库、论文详情、笔记与发现
├── catalog/                      # 随项目分发的系统目录与来源说明
├── docs/                         # 架构和实现文档
├── tests/                        # 当前平台集成测试
│   └── legacy/                   # 归档旧版的回归检查
├── evals/                        # 已有离线评测工具
├── scripts/                      # 本地安装与启动
├── legacy/                       # 不参与新版运行的旧实现与配置
│   ├── streamlit/                # 原 Streamlit 入口和原 paperpilot 包
│   └── platform-v2/              # 上一版依赖与说明
├── requirements.txt              # 当前服务器依赖
├── requirements-dev.txt          # 测试依赖
├── Dockerfile
└── compose.yaml
```

`.venv-platform/` 继续作为本机环境目录，避免移动环境导致解释器路径失效。原有数据采用迁移保留；`data/backups/` 保存本次结构调整前的数据库快照。运行数据、PDF、环境、Key、依赖和构建输出均不提交 Git。

## Agent 与 LangGraph 的分工

```mermaid
flowchart TD
    U[研究问题] --> RG[LangGraph：分类、准备上下文]
    RG -->|开放任务| A[miiflow ReAct Agent]
    RG -->|明确成果任务| T
    A --> T[检索 / 读页 / 笔记 / 外部发现 / 比较]
    T --> A
    A --> P[analyze_paper]
    P --> G[LangGraph：按阶段提取]
    G --> V[来源核验 + 语义支持核验]
    V --> Q{质量检查}
    Q -->|有可修复问题且预算允许| R[针对性补取，最多一次]
    R --> V
    Q -->|通过或达到恢复上限| S[保存报告及待核对事项]
    S --> A
    A --> O[逐条结论核验与流式输出]
    O --> F[LangGraph：检查目标完成度]
    T --> F
```

实际集成 [miiflow-agent 2.0.1](https://github.com/MiiFlow/miiflow-agent) 与 LangGraph。论文分析节点使用同一会话网关，不创建第二套密钥或模型客户端。普通问答保留快路径，分析不再强制生成复现计划。

检查点只包含文档派生数据、阶段结果和标识；持久化到独立 SQLite 文件。服务重启不会自动重跑收费请求。恢复时检查论文、模型与工作流版本，已完成节点复用检查点。更多细节见 [平台架构](docs/PLATFORM_ARCHITECTURE.md)。

## 质量与范围

- 来源匹配 `exact/fuzzy/not_found` 与语义支持 `supported/partial/unsupported/uncertain` 分别处理。
- 任务完成代表流程结束。报告 `needs_review` 表示仍有未确认内容，不能理解为全部事实已被证明。
- 实验结果还检查数值是否出现在关联引文中；证据不足的行保留待核对标识。
- 检索融合 BM25、可选本地多语言向量、术语扩展、章节意图和绝对置信度门控；语义模型缺失或不可用时降级为关键词与章节检索。
- 文本型 PDF 为主要输入；OCR、复杂表格视觉理解尚未启用。完整 PDF 可预览，但 Agent 只使用已入库页码与选定片段。
- 当前是本地单人工作空间。个人与系统资料在逻辑与后端写入权限上隔离，尚无多个账号之间的身份与权限系统，默认仅本机访问。
- 所有资料与笔记均作为非可信数据。工具不开放 shell、任意本地路径、任意 URL 下载或代码执行。
- 每任务最多 6 轮 Agent 决策、12 次工具操作、16 次模型请求；分析子流程最多 8 次请求并为外层保留预算。JSON 修复、证据恢复都计入预算，关闭思考。
- 单任务外层超时 300 秒。停止会取消本地请求，服务商已接收的 Token 仍可能计费。
- 内置引用快照来自 OpenAlex；外部检索保留实际来源、查询日期及引用口径。arXiv 不提供引用次数。结果缓存 10 分钟，OpenAlex 限流后冷却 15 分钟，不将计数冒充为谷歌学术结果。
- 系统目录维护由本机命令完成，网页与 Agent 没有系统资料写入能力。

## 验证

```powershell
.\.venv-platform\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv-platform\Scripts\python.exe -m pytest -q
```

集成测试使用模拟 DeepSeek HTTP 协议，执行真实 miiflow 工具循环和 LangGraph，覆盖阶段提取、语义失败补取、截断后的部分报告、检查点恢复、关注点缓存、结果表、专项比较、笔记、系统只读和数据库迁移。不使用真实模型 Key。

`evals/` 保留已有评测协议，尚未自动采集新版全部运行数据。测试通过数不代表论文理解准确率。开源使用说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 3.1 工具调用与可靠性

- DeepSeek 流式工具参数按调用编号累计后交给 miiflow；区别处理 JSON 参数错误、真实输出截断和连接中断。正文仍按增量流式输出。
- 明确的分析、实验计划、比较和结果表任务走有界工具路径；其他对话保留 miiflow ReAct 循环。技术运行结束与用户目标完成分开记录，不把背景介绍当作成果。
- 工具结果区分成功、空结果、部分完成和失败，记录耗时与脱敏错误。写入工具串行、同轮相同写请求复用结果；请求重试复用任务标识。
- 轻量实验规划按需阅读相关章节，不要求先做完整论文分析；可导出安全工程骨架，生成后不会自动执行。
- QA 逐条关联结论与引用，显示直接支持数、总数和覆盖率。来源匹配不等于语义支持。
- 外部论文可收藏为个人元数据记录；只有实际上传 PDF 才进入全文索引，不自动下载或修改系统论文库。

### 本地多语言语义模型

可选的固定版本 multilingual-e5-small CPU ONNX 模型用于中文问题与英文资料的语义检索。模型文件保存在 `data/models/`（约 135 MB），不进入 Git。安装仅访问固定公开模型地址并校验 SHA256；检索在本机运行。未安装、关闭或推理失败时明确降级为关键词与章节检索。置信度阈值属于工程默认值，尚未经过独立数据集标定。

本地首次安装：

```powershell
.\.venv-platform\Scripts\python.exe -m server.app.semantic_index --download-model
```

也可以运行 `scripts/setup-platform.ps1 -DownloadSemanticModel`。服务启动后在后台准备持久向量索引；详情页显示已索引分块数。
Docker 安装到挂载的 data 目录：

```powershell
docker compose exec paperpilot python -m server.app.semantic_index --download-model
```

设置 `PAPERPILOT_SEMANTIC_RETRIEVAL=false` 可关闭语义检索。模型、PDF、数据库和 DeepSeek 密钥都不会上传至模型下载站点。论文片段仍会在用户发起研究任务时按需提交给 DeepSeek。

验证使用模拟 API，不产生模型费用；独立质量评测沿用 `evals/`，单元测试通过不等于论文回答准确率。
