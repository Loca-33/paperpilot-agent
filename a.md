# 一、第一优先级：彻底解决“100000 字符 + 前70%后30%”的问题

我认为这是目前 PaperPilot **最需要修改的地方**。

现在的做法是超过字符限制之后保留前 70% 和后 30%。你的设计理由很合理：前面通常有摘要、Introduction、Method，后面有 Conclusion。   PROJECT_REPORT

但对于 PaperPilot 的核心任务来说，它恰好可能丢掉最重要的部分：

> Experiments / Experimental Setup / Implementation Details / Ablation Study

这些往往就在论文中后部。

结果可能出现一种很危险的情况：

论文：

```
Introduction
Method
Dataset
Experiments
Implementation Details
Ablation
Conclusion
```

经过 70/30 截断：

```
Introduction
Method
Dataset

[大量内容被删除]

部分 Ablation
Conclusion
```

然后系统却要回答：

```
dataset
baselines
metrics
experiment_setup
hardware_requirements
reproduction_steps
```

模型不是能力不够，而是**你没把信息给它**。

## 更好的方案

不要马上上向量数据库。

第一阶段直接做：

```
PDF
↓
Page
↓
Section Detection
↓
Section Chunk
↓
分别提取
↓
Merge
```

例如：

```
Abstract
Introduction
Related Work
Method
Experiments
Implementation Details
Ablation
Conclusion
```

每个 chunk 保存：

```
class PaperChunk(BaseModel):    chunk_id: str    page_start: int    page_end: int    section: str | None    text: str
```

之后让实验配置提取器重点处理：

```
Experiments
Experimental Setup
Implementation Details
Dataset
Ablation
Appendix
```

而研究问题和贡献提取器重点读取：

```
Abstract
Introduction
Conclusion
```

这比简单：

```
text[:70000] + text[-30000:]
```

可靠很多。

而且目前 DeepSeek 的模型上下文实际上已经远大于你报告中的 100000 字符策略限制，所以这个 100000 字符更多是你的**成本和质量控制策略**，不是必须遵守的模型硬限制。即使如此，我也不建议简单粗暴地把限制提高；结构化分块通常比“把整篇论文全塞进去”更稳定。DeepSeek 当前文档给出的模型上下文已经达到 1M，并支持较大的输出上限。[DeepSeek API Docs](https://api-docs.deepseek.com/quick_start/pricing/?utm_source=chatgpt.com)

------

# 二、第二个最重要的升级：把“一次 LLM 调用”拆成多阶段 Pipeline

现在 `analyze_paper()` 基本承担了：

```
论文理解
+
信息提取
+
实验配置提取
+
缺失信息识别
+
复现难度判断
+
硬件估计
+
复现步骤规划
+
证据生成
```

这是目前最大的架构瓶颈之一。

报告里的系统提示词本身设计得不错，例如明确要求“不知道就写 missing_information”“不得捏造参数”“证据必须来自 `[PAGE N]`”。   PROJECT_REPORT

问题在于：

**Prompt 约束不是事实验证机制。**

我建议至少拆成三个阶段。

### Stage A：Paper Fact Extraction

只做论文事实。

输出：

```
title
authors
research_problem
contributions
method
datasets
baselines
metrics
experiment_setup
code_url
dataset_url
missing_information
evidence
```

这一阶段明确禁止：

```
建议
估计
复现方案
硬件猜测
```

------

### Stage B：Evidence Verification

拿 Stage A 的结果回查论文。

例如 Stage A 输出：

```
Dataset: CIFAR-10
page: 5
quote: "We evaluate our model on CIFAR-10..."
```

系统不应该直接相信。

应该由程序验证：

```
quote in normalized_page_text
```

如果完全匹配：

```
verified_exact
```

如果模糊匹配：

```
verified_fuzzy
```

完全找不到：

```
unverified
```

这样你的 Evidence 才真正从：

> “模型说证据在第 5 页”

升级为：

> “程序确认模型引用的文本确实存在于第 5 页”。

这是 PaperPilot 非常值得做的差异化能力。

------

### Stage C：Reproduction Planning

只有 Stage A + B 完成后，才生成：

```
复现目标
任务
依赖
工具
预计时间
硬件
验收方法
风险
```

此时 Prompt 明确告诉模型：

```
以下是经过验证的论文事实。
以下是论文没有说明的信息。
请基于二者生成建议。
```

这样你就能彻底区分：

```
论文事实
≠
Agent 推断
≠
Agent 建议
```

这是科研类 Agent 非常重要的一条设计原则。

------

# 三、你的 Evidence 机制可以变成整个项目最大的亮点

你现在已经有：

```
Evidence:    page    claim    quote
```

这个方向很好。   PROJECT_REPORT

建议升级为：

```
class Evidence(BaseModel):    id: str    claim: str    page: int    chunk_id: str    quote: str    verification_status:        Literal[            "verified_exact",            "verified_fuzzy",            "unverified"        ]    evidence_type:        Literal[            "paper_fact",            "agent_inference",            "external_source"        ]
```

特别是：

```
evidence_type
```

非常有价值。

未来页面上直接显示：

**论文原文事实**

> Learning rate = 1e-4
> Page 7 ✓ Verified

**Agent 推测**

> 至少需要 8GB GPU 显存
> Agent Estimate

用户一下就知道哪些东西能信到什么程度。

甚至我建议你不要轻易显示：

```
置信度：92%
```

因为没有校准过的 LLM confidence 百分比其实意义不大。

显示：

```
Exact Evidence
Fuzzy Evidence
No Evidence
Agent Estimate
External Verification
```

反而更加专业。

------

# 四、Pydantic 不能只负责“JSON 没坏”，应该升级成语义校验层

你已经清楚认识到：

> Pydantic 能保证结构正确，但不能保证事实正确。   PROJECT_REPORT

下一阶段建议增加业务级 Validator。

例如：

```
page <= analyzed_pages
```

否则：

```
论文只有 9 页
Evidence page = 17
```

虽然是合法整数，但显然是错误答案。

类似地可以检查：

```
reproduction_steps.order 是否重复

step.order 是否连续

difficulty 是否合理枚举

quote 是否为空

Evidence 是否指向真实页面

dataset 是否为空字符串

missing_information 是否和 experiment_setup 自相矛盾
```

尤其可以检查这种逻辑冲突：

```
experiment_setup:
learning rate = 0.001

missing_information:
learning rate not reported
```

这种错误 Pydantic 基本字段校验是发现不了的。