# PaperPilot

PaperPilot 是一个可在本地运行的论文知识库与研究 Agent 平台。通过 React 工作台与 FastAPI 服务，连接研究对话、PDF 资料、原文引用、论文分析和实验规划。

用户使用自己的 **DeepSeek 官方 API Key**。可以直接讨论一般研究问题，也可以让 Agent 从已有论文库中查找证据，无需每次重新上传文件。新版不含 Demo 模式。

## 可以做什么

- **持续研究对话**：支持流式回复、历史记录、重命名、停止任务与断线重连。较长的对话会整理早期上下文，完整消息仍保存在本地。
- **管理论文知识库**：创建论文库、上传文本型 PDF、按标题筛选、预览原文、去重和删除。
- **三种回答来源**：自动融合论文与模型知识、仅依据论文、通用回答。没有论文时仍可解释概念和设计实验。
- **查找原文依据**：Agent 可以检索片段、补读页面；点击回答中的引用，查看原文、物理页码、PDF 和语义支持状态。
- **分析论文**：生成研究问题、贡献、方法、数据集、基线、指标、实验设置和证据报告，保存后可再次使用。
- **比较论文**：选择最多 6 篇论文，讨论方法、实验协议、指标与局限。结果通过同一组检索与阅读工具生成。
- **实验与复现规划**：生成假设、基线、变量、数据划分、评价指标、资源估计、步骤和验收标准。支持不上传论文。
- **导出成果**：分析与计划支持 Markdown / JSON；与论文关联的计划还可导出复现工程 ZIP。生成的工程需要人工补全，应用不会执行其中代码。

## 界面

左侧是论文库与历史对话，中间是对话或资料管理页面，右侧按需打开引用原文。设置页用于填写当前会话的 DeepSeek API Key 和模型 ID。

前端采用灰白、灰黑与深蓝色，提供 Markdown、表格、数学公式与工具进度展示。

## Windows / VS Code 快速运行

需要 Python **3.11 或 3.12**、Node.js **22.12+（推荐 24 LTS）**，以及可访问 Python / npm 软件源的网络。

在 VS Code 中打开项目文件夹，在 PowerShell 终端执行：

```powershell
cd E:\paperpilot_mvp
.\scripts\setup-platform.ps1
.\scripts\start-platform.ps1
```

如果本机项目目录不同，将第一行换为实际路径。安装脚本会创建独立的 `.venv-platform`、安装后端依赖和构建前端，不需要激活虚拟环境。

如果 PowerShell 提示不允许运行脚本，先在**当前终端**执行：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

启动后打开 **[http://localhost:8000](http://localhost:8000)**。终端持续运行表示服务正在监听；关闭终端或按 Ctrl+C 会停止服务。

本地依赖和前端已经准备好时，以后只需：

```powershell
.\scripts\start-platform.ps1
```

### 第一次使用

1. 打开左下角的「连接与设置」。
2. 填入 [DeepSeek 官方平台](https://platform.deepseek.com/api_keys) 创建的 API Key，填写账户可用的模型 ID，点击「保存当前会话」。
3. 返回研究对话。可以直接询问“RAG 和微调有什么区别”，也可以先上传 PDF。
4. 在「选择论文」中指定论文或论文库，再提问、分析、比较或生成实验计划。
5. 点击引用查看原文，点击成果卡片预览和导出报告。

保存配置本身不会请求模型，也不代表密钥已经通过在线验证；发送问题时才会调用官方接口。默认模型 ID 为 `deepseek-flash`，可以改为账户实际支持的模型。所有请求显式关闭思考模式。

API Key 仅保存在当前后端会话内存，不写入浏览器存储、SQLite、报告或日志。会话最长 8 小时，服务重启后需要重新填写；可手动清除密钥并停止该会话的任务。不要把密钥作为聊天消息发送。提问与分析时，相关论文文本和对话上下文会发送到 DeepSeek 官方接口。

### 开发模式：前后端分别运行

后端终端，在项目根目录执行：

```powershell
.\.venv-platform\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir backend --reload-dir paperpilot
```

前端终端：

```powershell
cd web
npm run dev
```

打开 **[http://localhost:5173](http://localhost:5173)**，Vite 将 API 请求代理到 8000。浏览器直接调用同源接口，不需要另外配置 CORS。

VS Code 已提供「PaperPilot FastAPI」调试配置。修改 React 源码后，开发模式自动刷新；使用单服务启动脚本时，需要在 `web` 中重新执行 `npm run build`。

## Docker 运行

先启动 Docker Desktop，在项目根目录执行：

```powershell
docker compose up --build -d
```

打开 **[http://localhost:8000](http://localhost:8000)**，然后在网页中填写自己的 API Key。镜像不读取或打包本地 `.env`。

```powershell
docker compose logs -f
docker compose down
```

第一条查看日志；第二条停止服务。PDF、数据库与成果保存在宿主机 `data/platform/`，停止容器后仍保留。

Docker 与本地 Python 服务都使用 8000 端口，同一时间启动一种即可。首次构建需要下载基础镜像与依赖。

## 代码结构

```text
paperpilot-agent/
├── web/                          # React + TypeScript 前端
│   └── src/
│       ├── App.tsx               # 对话、论文库、论文详情、设置、引用面板
│       ├── api.ts                # HTTP 请求与 SSE 订阅
│       ├── types.ts              # 前端数据类型
│       └── styles.css            # 布局、配色与响应式样式
├── backend/app/                  # FastAPI 平台层
│   ├── main.py                   # API、上传、SSE、下载、前端静态文件
│   ├── runtime.py                # miiflow Agent、任务、上下文与回答核验
│   ├── provider.py               # DeepSeek 适配、调用预算、JSON 校验
│   ├── tools.py                  # 本地研究工具与论文范围限制
│   ├── library.py                # PDF 入库、去重、分块检索
│   ├── analysis.py               # 论文分析与实验计划服务
│   ├── storage.py                # SQLite 持久化
│   ├── sessions.py               # 内存会话与 BYOK
│   ├── schemas.py                # API 与模型结果的数据结构
│   └── config.py                 # 路径与资源上限
├── paperpilot/                   # 复用的解析、检索、证据、数据模型、工程生成
├── tests/                        # 原有回归测试与新版平台集成测试
├── evals/                        # 已有离线评测工具
├── scripts/                      # Windows 安装与启动脚本
├── docs/PLATFORM_ARCHITECTURE.md  # 架构、工具循环和边界说明
├── THIRD_PARTY_NOTICES.md        # 开源集成与许可说明
├── requirements-platform.txt     # 新版后端依赖
├── requirements-platform-dev.txt # 测试与兼容回归依赖
├── Dockerfile
├── compose.yaml
└── app.py                        # 保留的旧版 Streamlit 入口
```

`data/`、`.venv-platform/`、`web/node_modules/`、`web/dist/` 与密钥文件均不进入 Git。复制源码到新机器后先重新安装依赖，不要复制虚拟环境。

## Agent 如何工作

```mermaid
flowchart TD
    A[问题 + 对话上下文 + 当前论文范围] --> B[FastAPI 创建有界任务]
    B --> C[miiflow ReAct Agent]
    C --> D{是否需要工具}
    D -->|需要| E[检索 / 读页面 / 分析 / 实验规划]
    E --> F[工具结果作为非可信数据返回]
    F --> C
    D -->|已有足够信息| G[生成流式回答]
    G --> H[检查引用来源与相关段落的语义支持]
    H --> I[保存消息、引用和成果]
```

**实际集成** [MiiFlow/miiflow-agent](https://github.com/MiiFlow/miiflow-agent)，固定版本 `2.0.1`，使用其 ReAct 循环、工具注册与流式事件。通过自定义 `ModelClient` 连接 DeepSeek 官方 Chat Completions；没有把开源 Agent 的名称仅写进文档。

已有的 PDF 提取、章节分块、BM25 / 问题意图、来源核验、数据模型和复现工程生成继续复用。新版分析服务使用有界异步提取流程；旧版 LangGraph 工作流未改写，也不是新版对话的运行引擎。

## 当前版本的范围

这是**本地单人工作空间**。同一工作目录中的论文、历史对话和成果由本机使用者共享；浏览器会话隔离 API Key 与运行任务，尚未实现账户登录和资料的多人权限隔离。默认仅绑定本机地址。

- 新版基础检索使用 **BM25 + 术语扩展 / 章节意图 + 置信度门控**，尚未接入向量服务。原有语义检索代码仍保留，但新版没有加载它。
- 仅解析文本型 PDF，每篇最大 20 MB，最多读取前 80 页；扫描件 OCR、图表识别与复杂表格抽取尚未实现。
- 论文分析受上下文预算限制，不保证读完所有入库文本。报告会注明范围；“未找到”不能解释为论文完全没有。
- 引用原文定位与结论语义支持分别处理。支持核验只针对所列引用对应的回答段落，不表示整段回答的每个事实都已获得证明。没有论文证据的内容会标注为背景解释或研究建议。
- 没有互联网搜索、自动下载、shell、任意代码执行和多 Agent 协作。复现工程是人工补全的骨架。
- 对话会压缩较早上下文，历史消息不会因此删除；摘要有信息损失的可能，重要实验约束应再次确认。
- 每任务最多 6 轮 Agent 决策、12 次工具操作、16 次模型请求，并限制运行时间与内容预算。停止任务会取消本地请求；服务商已接收的 Token 仍可能计费。
- 通用回答依赖模型已有知识，不是实时互联网检索结果。

## 验证

安装测试依赖：

```powershell
.\.venv-platform\Scripts\python.exe -m pip install -r requirements-platform-dev.txt
.\.venv-platform\Scripts\python.exe -m pytest -q
```

平台集成测试通过模拟 DeepSeek HTTP 协议运行**真实 miiflow 工具循环**，覆盖无论文对话、历史记忆、上传与去重、引用核验、分析复用、计划与 ZIP 导出、幂等请求、取消、会话隔离和错误脱敏，不使用真实密钥。

`evals/` 继续保留原有评测协议；它不会自动收集新版平台的运行轨迹。未经人工标注与实际评测，不应将测试通过数转换为论文分析准确率。

## 旧版兼容

`app.py`、旧版 Streamlit 相关模块和原有测试保留，以避免破坏已有功能。新版的启动方式是 FastAPI + React，页面中没有旧版 Demo。

旧版仍使用原有 `.venv` 与 `requirements.txt`；新版使用 `.venv-platform` 与 `requirements-platform.txt`。两个环境分开，避免 OpenAI SDK 主版本约束冲突。新版不读取旧版 `.env`，无需修改旧密钥配置。
