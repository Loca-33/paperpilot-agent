# PaperPilot MVP

这是一个适合用 VS Code 从零完成的论文阅读与复现计划 Agent。

它会上传论文 PDF，按页识别章节并生成分块，通过“事实提取 → 程序证据核验 → 复现规划”三阶段 Pipeline 生成分析结果，支持下载 Markdown 与 JSON。

基础版不会自动下载数据、安装依赖或运行论文代码。它生成的是复现计划，不是已经验证过的复现实验。

## 项目文件

- app.py：Streamlit 页面入口
- paperpilot/pdf_reader.py：PDF 文本提取
- paperpilot/chunking.py：章节识别、分块、重点内容分组与预算控制
- paperpilot/evidence.py：引用文本、页码和分块的程序化核验
- paperpilot/models.py：结构化输出字段
- paperpilot/analyzer.py：DeepSeek API 调用与结果校验
- paperpilot/report.py：Markdown 报告生成
- paperpilot/ui.py：页面样式、摘要卡片与可视化图表
- .streamlit/config.toml：Streamlit 主题配置
- tests：不调用 API 的本地测试
- requirements.txt：Python 依赖
- .env.example：API Key 配置模板

## 第一步 安装软件

准备 Windows 10 或 11、Python 3.11 或 3.12、VS Code，以及 VS Code 的 Python 和 Pylance 扩展。

在 PowerShell 检查 Python：

    python --version

如果找不到 python，尝试：

    py --version

如果两个命令都失败，需要先安装 Python。安装时勾选 Add Python to PATH。

## 第二步 用 VS Code 打开项目

1. 把整个 paperpilot_mvp 文件夹复制到准备开发的位置。
2. 打开 VS Code。
3. 选择“文件 → 打开文件夹”。
4. 选择 paperpilot_mvp。
5. 选择“终端 → 新建终端”。

## 第三步 创建虚拟环境

在 VS Code 终端运行：

    python -m venv .venv

如果使用 py 命令：

    py -3.11 -m venv .venv

激活虚拟环境：

    .\.venv\Scripts\Activate.ps1

成功后终端行首会出现 (.venv)。

如果 PowerShell 提示禁止执行脚本，只对当前终端临时放开：

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .\.venv\Scripts\Activate.ps1

在 VS Code 按 Ctrl+Shift+P，搜索 Python: Select Interpreter，选择路径中带 .venv\Scripts\python.exe 的解释器。

## 第四步 安装依赖

    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

始终使用 python -m pip，可以减少依赖被装到错误环境的问题。

## 第五步 配置 API Key

复制模板：

    Copy-Item .env.example .env

打开 .env，填写：

    OPENAI_API_KEY=你的DeepSeek_API_Key
    OPENAI_MODEL=deepseek-flash
    OPENAI_BASE_URL=https://api.deepseek.com

注意：

- 不要在等号两侧加空格。
- 不要给 Key 加引号。
- 确认文件名是 .env，不是 .env.txt。
- 不要把 .env 上传到 GitHub。
- 变量名沿用 OpenAI SDK 的通用配置名，但当前项目请求的是 DeepSeek API。
- `OPENAI_MODEL` 使用 DeepSeek 文档中的准确模型名称，例如 `deepseek-flash`。
- 不要把真实 Key 放入 `.env.example`，只填写在本机项目根目录的 `.env`；不要把 `.env` 上传到 GitHub。
- DeepSeek API 账户需要有可用额度。ChatGPT 订阅与 API 余额分开计算。

## 第六步 运行测试

    python -m pytest -q

测试不会调用真实 API，也不会产生 API 费用。预期看到 8 passed。

## 第七步 启动应用

    python -m streamlit run app.py

浏览器通常会自动打开 http://localhost:8501 。如果没有自动打开，手动访问该地址。

## 第八步 第一次使用

第一次建议上传一篇 5 至 20 页的文本型机器学习论文。PDF 中的文字应当可以被选中和复制，并且没有密码保护。

页面按照三步操作：

1. 上传论文。
2. 选择“快速读懂论文”“提取实验配置”“制订最小复现计划”，或填写自定义目标。
3. 点击“开始分析论文”。

目标输入可以使用：

    请提取论文的模型结构、数据集、训练配置和评价指标，
    并设计一个在个人电脑上可完成的最小复现实验。

分析完成后，页面会先显示一句话结论、读取范围、复现难度、预计时间和硬件要求，再展示论文概览、实验信息、可勾选复现任务及带页码证据。证据会标记“精确匹配、模糊匹配、未核验”，时间、难度、硬件和复现步骤会明确标记为 Agent 推断或建议。

## 工作流程

    上传 PDF
        ↓
    PyMuPDF 按页提取 + 章节检测 + PaperChunk 分块
        ↓
    Stage A：按概览、方法、实验等分组提取论文事实
        ↓
    Stage B：程序核验 quote、page 与 chunk_id
        ↓
    Stage C：基于事实、核验证据和缺失信息生成复现计划
        ↓
    Pydantic 校验 + Streamlit 展示与导出

## 为什么基础版不使用 LangGraph 和 RAG

当前虽然已经是多阶段 Pipeline，但执行顺序仍然固定，不需要复杂状态图。只有在加入条件分支、失败恢复、审核循环和受控代码执行后，LangGraph 才会带来明显价值。

## 常见问题

### ModuleNotFoundError

运行下面命令检查解释器：

    python -c "import sys; print(sys.executable)"

输出路径应包含 paperpilot_mvp\.venv\Scripts\python.exe。然后重新安装依赖：

    python -m pip install -r requirements.txt

### 没有找到 OPENAI_API_KEY

确认根目录存在 .env，文件名不是 .env.txt，Key 写在 OPENAI_API_KEY= 后面，并在修改后重新启动 Streamlit。

### API 地址、模型或结构化输出不兼容

核对 `.env` 中的 `OPENAI_BASE_URL` 与 `OPENAI_MODEL`。HTTP 404 通常需要核对模型名称或 API 地址，HTTP 401/403 通常涉及 API Key 或权限，HTTP 400 可能是模型或 JSON 输出请求不兼容，HTTP 402/429 可能涉及账户余额或调用限制。

### PDF 提取不到文字

文件可能是扫描版 PDF。基础版没有 OCR，请优先使用 arXiv 下载的文本型 PDF。

### 双栏论文顺序混乱

PyMuPDF 使用 sort=True 改善阅读顺序，但复杂双栏排版仍可能错序。第一版需要人工核对至少三条页码证据。

### 论文过长或费用较高

在左侧降低最多读取页数，例如设为 15 页。系统不再使用“前 70% + 后 30%”截断，而是按论文概览、方法、实验和补充内容分别设置分析预算；超过预算时优先保留研究问题、方法和实验相关章节。多阶段分析会产生多次 API 调用，费用通常高于旧版单次调用。

## 安全边界

- 不运行论文代码。
- 不执行 PDF 中的命令。
- 不下载未知程序。
- 不访问电脑中的其他目录。
- 不自动安装论文依赖。
- 不声称已经完成真实实验复现。

## MVP 验收清单

- VS Code 使用 .venv 解释器。
- python -m pytest -q 全部通过。
- python -m streamlit run app.py 能启动页面。
- 能上传文本型 PDF。
- 能显示读取页数和字符数。
- 能输出研究问题、贡献和方法。
- 能提取数据集、指标和实验设置。
- 缺失信息不会被编造。
- 能生成带顺序、产物和验收方式的复现步骤。
- 每个复现步骤包含预计耗时、难度、工具和可复制命令，并支持完成状态勾选。
- 能显示结构化信息数量和证据页码分布图。
- 能将引用标记为精确匹配、模糊匹配或未核验。
- 能区分论文原文事实与 Agent 推断/建议。
- 重要结论带 PDF 页码。
- 能下载 Markdown 和 JSON。
- 人工核对至少三条页码证据。

## 完成后如何写进简历

PaperPilot MVP｜论文阅读与复现计划 Agent：基于 DeepSeek Chat Completions API 构建“章节事实提取—程序证据核验—复现规划”三阶段 Pipeline；使用 PyMuPDF 提取带页码文本并按章节生成 PaperChunk，通过精确/模糊匹配核验模型引用，再以 Pydantic 校验固定结构，最终生成区分论文事实与 Agent 建议的最小复现计划，并支持 Streamlit 可视化及 Markdown/JSON 导出。

不要写“自动完成论文复现”，因为当前版本没有实际运行训练实验。

## 下一版升级顺序

1. 保存历史分析结果。
2. 按论文章节切分并加入 RAG 问答。
3. 接入 arXiv 和 Semantic Scholar。
4. 使用 LangGraph 拆分解析、计划、审核和报告节点。
5. 生成固定模板的实验代码。
6. 在 Docker 沙箱中受控运行代码。
7. 比较论文指标与实际复现指标。
