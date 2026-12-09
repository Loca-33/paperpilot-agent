# PaperPilot 3：miiflow + LangGraph 研究平台

## 运行层次

React 工作台通过 HTTP 和 SSE 连接 FastAPI。API 创建有界任务、管理资料并通过 SSE 返回进度。外层 LangGraph 分类任务、准备文档档案、选择执行路径并核对成果；开放任务由 miiflow 完成工具决策，明确成果任务直接调用共享工具层。论文分析工具内部调用独立的异步 LangGraph。

```text
web/
  → server/app/main.py：资料、会话、任务和成果接口
  → runtime.py：RunManager + miiflow ReAct
  → tools.py：有范围限制的研究工具
  → workflows/analysis_graph.py：显式分析状态图
  → provider.py：统一 DeepSeek 请求与预算
  → storage.py：SQLite、资料类型、只读约束
  → research/：可复用的确定性论文处理
```

新版不导入 legacy/streamlit，不调用旧版同步 Responses API。旧代码与旧回归测试单独归档。

## LangGraph 节点

| 节点 | 工作 | 模型请求 |
| --- | --- | --- |
| validate_input | 校验允许的论文、原文和分块 | 0 |
| prepare_context | 按章节选择片段、限制输入大小、记录片段 ID | 0 |
| extract_overview | 研究问题、贡献、明确局限 | 1，格式失败最多恢复一次 |
| extract_method | 方法与模块关系 | 1，格式失败最多恢复一次 |
| extract_experiments | 数据、划分、指标、协议、结果表 | 1，格式失败最多恢复一次 |
| merge_facts | 去重、按字段合并、记录相同实验条件下的潜在数值冲突 | 0 |
| verify_sources | 确定性检查 quote、物理页码、分块 | 0 |
| verify_claim_support | 批量判断引用是否支持对应 claim | 按需 1 |
| quality_gate | 检查提取错误、来源与语义状态 | 0 |
| targeted_repair | 只补找有问题的结论引用 | 最多一次补取；仅重新核验改变的引用 |
| finalize_report | 组织报告、范围与待核对事项 | 0 |

主路径串行。各阶段分别写 overview、method、experiments，避免将来引入有限并行时多个节点写同一个列表导致状态冲突。

仅有摘要或元数据的系统条目跳过全文方法和实验提取，明确记录范围。未找到字段不会按常识补全。修复失败仍可保留已有事实、实验行和原文，报告标记 needs_review。

实验行同时保留原始数值、单位、协议、证据 ID、页码及语义状态。程序另检查数值字符串能否在引文中定位，这不是独立的数学或统计复核。

## 统一模型与资源预算

所有 Agent 请求、图节点、语义核验、JSON 恢复和实验规划共用当前会话的 DeepSeekGateway。

- 官方 Chat Completions 接口，显式关闭 thinking。
- JSON 输出上限通常为 16384 Token；兼容 deepseek-chat 时为 8192。
- 每任务最多 16 次模型请求；分析子流程最多 8 次，内部恢复计入预算，并为外层总结与核验预留请求。
- 每任务最多 6 轮 Agent 决策、12 次工具操作。
- 单模型请求设置超时；SDK 循环时间预算 250 秒，任务外层 300 秒。
- 接口鉴权、网络与服务错误使用脱敏说明，不能包装为成功回答。
- 格式失败与局部预算耗尽可以产生部分报告；传输失败不会伪装成内容核验通过。
- 没有原始无效大 JSON 的反复回填，也没有多层自动重试叠加。

更多节点不保证更快。分阶段提取用于明确覆盖和质量边界，缓存、按需工具调用和有界恢复控制额外开销。

## 缓存与持久化检查点

分析缓存依据论文版本、工作流版本、模型和归一化关注重点。相同请求复用结果；force_refresh 明确创建新分析，旧报告保留。

LangGraph 使用 AsyncSqliteSaver，将检查点写入 data/platform/workflow-checkpoints.sqlite3。图状态仅保存论文标识、关注重点、选定片段 ID、阶段 JSON、证据和质量信息；网关、Key、连接和回调不进入状态。默认关闭该图执行的外部追踪导出。

API 重启时将活动任务标记为 interrupted。用户在论文详情明确点击恢复后，服务检查论文版本、工作流版本、模型和权限范围，再使用当前会话 Key 继续。已经完成的节点复用检查点。处于请求中断边界的调用可能需要重新发起，不能保证服务商绝不重复计费。

网页 SSE 重连只重放已保存的进度事件，不提交新模型任务。运行过程的 workflow_step 事件与模型文字增量分开。

## 16 个工具

| 工具 | 能力 |
| --- | --- |
| search_papers | 当前范围内的论文标题与元数据 |
| search_evidence | BM25、本地多语言 E5、术语扩展、章节意图和绝对置信度门控 |
| read_paper_content | 按物理页补读，单次 1～4 页 |
| get_saved_analysis | 读取已有个人分析与原文线索 |
| analyze_paper | 调用 LangGraph，支持关注重点、刷新和显式恢复 |
| get_paper_outline | PDF 书签 / 自动章节导航，父章节覆盖子章节，保留共享边界页 |
| read_paper_section | 根据 section_id 补读章节并注明截断 |
| extract_experiment_results | 生成有证据状态的实验结果表 |
| compare_papers | 覆盖 2～6 篇论文并检查协议差异 |
| plan_experiment | 默认轻量按需读文；deep 模式可使用完整分析；生成待验证计划 |
| save_research_note | 用户明确要求时保存个人笔记 |
| search_research_notes | 跨对话查找当前本地用户的笔记 |
| search_external_papers | OpenAlex 元数据发现；限流时切换 arXiv/Crossref，标注真实来源，不下载、不自动入库 |

通用回答模式开放规划、笔记和外部发现工具，不开放论文正文读取。原文、标题、工具结果与笔记均使用非可信数据边界。引用编号只在本次任务内有效，历史引用需重新定位。

专项比较按请求的每篇论文建立记录，缺失字段保留未知。数据集、划分、指标与协议不一致或未说明时记录差异，不自动按数值排名。引用的支持状态只对应其 claim，不能证明表中所有字段都已独立核验。

## 个人库与系统库

collections.scope 区分 personal / system。当前本地用户 owner_id 为 local。论文、分析、计划、比较与笔记均存本机；系统论文的公共性质不会使用户生成的报告和笔记自动变成系统内容。

系统目录位于 catalog/system_papers.json，普通 HTTP 接口和 Agent 没有写入系统库的入口。API 检查与 SQLite 触发器共同禁止系统 collection、paper、chunk 的增删改及跨范围移动。

受控导入器只由本机 CLI 使用特定维护连接。下载仅访问目录中预置的学术域名，限制重定向、文件大小和 PDF 类型，不接受前端传来的任意 URL。

个人上传按资料集内 SHA-256 去重，相同 PDF 可以分别存在于个人库与系统库，删除个人副本不会删除系统资料。SQLite 迁移保留原 ID、原文、分块、对话和成果；本次调整前的数据快照位于 data/backups/。

这是本地单人工作空间，还没有多账号认证和多租户隔离。数据库中的 owner 字段为后续迁移提供边界，不代表已经实现线上账号系统。保持单个 API 进程。

## 证据与来源展示

PDF 原文、OpenAlex 摘要/元数据、外部发现记录、模型背景解释和个人研究笔记分别处理。

- PDF 引用可定位物理页并打开原文件。
- 摘要引用使用摘要标识，不将虚拟段落编号称作 PDF 页码。
- 外部发现显示元数据来源与查询日期，不声称读过全文。
- 来源匹配 exact / fuzzy / not_found 与语义支持 supported / partial / unsupported / uncertain 分开。
- 报告 ready 表示本次检查未发现列出的质量问题，不等同于整篇论文所有事实正确。
- needs_review 保留明确的不确定项；任务 completed 仅表示运行结束。

## 验证边界

当前测试运行真实 miiflow 与 LangGraph，模型网络使用 MockTransport。验证包括恢复时不重跑已完成节点、Key 不进入检查点、语义失败有限补取、截断后保留其他阶段结果、缓存和刷新、数值表、逐篇比较、笔记与系统只读，以及旧数据库迁移。

公开论文元数据与 PDF 已实际获取；没有读取用户旧 .env 或使用真实 DeepSeek Key 做收费测试。旧版回归测试仍独立运行。

## 3.1 外层任务图与执行记录

`workflows/research_graph.py`：classify → prepare → execute → verify → finalize。外层任务图不持久化检查点；原分析子图保留 AsyncSqliteSaver。任务图状态不包含 API Key。

新增工具：`get_document_profile`、`locate_evidence_quote`、`save_external_reference`。只读系统资料约束不变，文档档案和语义向量存于独立派生表。

`stream_protocol.py` 将增量参数转为 miiflow 所需累计快照，支持交错多调用和 usage 尾包；参数完整校验后才能执行。`tool_runtime.py` 统一状态、限次、超时、写操作互斥和同轮幂等，持久化脱敏结果。SDK 执行前校验失败也转成工具失败记录。没有把原始 SDK 错误或模型的思维链发送到前端。

`runs.status` 表示 pending/running/completed/failed/cancelled/interrupted，`outcome` 独立表示 fulfilled/partial/failed/abstained/needs_input/unknown；历史记录不追溯推断为成功。

`answer_review.py` 提取逐条事实、保持原句与引用，逐条核验；无引用事实不能借用其他结论的证据。规则分句和模型语义判断仍有边界，界面保留人工核对入口，不宣称证明了论文结论。

`research/semantic.py` 在 CPU 上运行固定 ONNX 模型。`semantic_index.py` 将按分块文本摘要和模型版本缓存的向量写入 SQLite；检索只读取当前论文范围的向量。后台准备索引，不在用户检索期间下载模型。缺失或失败时降级。
