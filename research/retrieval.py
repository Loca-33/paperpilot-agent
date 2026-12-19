"""Hybrid, intent-aware retrieval for follow-up questions about one paper."""

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from .chunking import strip_page_markers
from .models import PaperChunk


_ENGLISH_OR_NUMBER = re.compile(r"[a-z][a-z0-9_-]*|\d+(?:\.\d+)?", re.I)
_CHINESE_SEQUENCE = re.compile(r"[\u3400-\u9fff]+")
_NUMBER_PATTERN = re.compile(r"(?<![a-z0-9_.])\d+(?:\.\d+)?(?![a-z0-9_]|\.\d)", re.I)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "what", "which", "why", "一个", "一下", "作者",
    "哪些", "如何", "怎么", "是否", "什么", "这个", "这些", "论文", "文章",
    "请问",
}

_WEAK_MATCH_TERMS = frozenset({
    "about", "analysis", "approach", "article", "describe", "evaluation", "experiment",
    "experimental", "explain", "main", "method", "metrics", "model", "overview",
    "paper", "performance", "report", "reported", "reports", "research", "result",
    "results", "score", "setup", "study", "summary", "use", "used", "uses",
    "研究", "实验", "结果", "模型", "方法", "表现", "指标", "报告", "写了", "提到", "使用", "采用",
    "多少", "几种", "什么", "的是", "的是什", "数据", "有没有", "有没", "没有", "了什",
})

_QUERY_EXPANSIONS = {
    "论文主题": ("paper", "topic", "main", "idea", "abstract", "overview"),
    "研究主题": ("research", "topic", "main", "idea", "abstract"),
    "主旨": ("main", "idea", "topic", "overview"),
    "大意": ("summary", "overview", "abstract"),
    "主要内容": ("main", "content", "summary", "overview"),
    "核心内容": ("main", "idea", "summary", "overview"),
    "摘要": ("abstract", "summary"),
    "标题": ("title",),
    "题目": ("title",),
    "研究问题": ("research", "problem", "task", "challenge"),
    "研究目标": ("research", "goal", "objective", "aim"),
    "研究目的": ("purpose", "objective", "aim"),
    "动机": ("motivation", "problem", "challenge"),
    "挑战": ("challenge", "problem", "difficulty"),
    "贡献": ("contribution", "contributions", "novelty"),
    "创新点": ("contribution", "novelty", "innovation"),
    "创新": ("novel", "novelty", "innovation"),
    "局限": ("limitation", "limitations", "weakness"),
    "不足": ("limitation", "weakness", "drawback"),
    "未来工作": ("future", "work", "direction"),
    "结论": ("conclusion", "finding", "findings"),
    "学习率": ("learning", "rate", "lr"),
    "消融": ("ablation",),
    "损失": ("loss", "objective"),
    "目标函数": ("objective", "loss"),
    "优化器": ("optimizer", "adam", "sgd"),
    "批次": ("batch", "size"),
    "训练设置": ("experimental", "setup", "training"),
    "训练参数": ("training", "hyperparameter", "implementation"),
    "训练": ("training", "train"),
    "设置": ("setup", "configuration"),
    "数据集": ("dataset", "datasets", "data", "benchmark"),
    "评价指标": ("metric", "metrics", "evaluation"),
    "指标": ("metric", "metrics", "evaluation"),
    "准确率": ("accuracy",),
    "宏平均": ("macro",),
    "微平均": ("micro",),
    "固定测试集": ("fixed", "test", "split", "test-set"),
    "测试集": ("test", "split", "held-out"),
    "工单": ("ticket", "tickets"),
    "划分": ("split", "partition"),
    "多数类": ("majority", "majority-class"),
    "逻辑回归": ("logistic", "regression"),
    "日语": ("japanese",),
    "日文": ("japanese",),
    "表格": ("table",),
    "图表": ("figure", "table"),
    "结果": ("result", "results", "performance"),
    "实验": ("experiment", "experimental", "evaluation"),
    "方法": ("method", "approach", "framework"),
    "模型": ("model", "architecture"),
    "框架": ("framework", "architecture", "approach"),
    "算法": ("algorithm", "method", "approach"),
    "参数": ("parameter", "hyperparameter"),
    "基线": ("baseline", "comparison"),
    "对比方法": ("baseline", "comparison", "compared"),
    "相关工作": ("related", "work", "prior"),
    "代码": ("code", "github", "implementation"),
    "公式": ("equation", "formula"),
    "为什么": ("reason", "because", "motivation"),
}

_SECTION_INTENTS = {
    "abstract": ("abstract", "summary", "摘要", "主题", "主旨", "大意"),
    "introduction": (
        "motivation", "research problem", "challenge", "overview", "研究问题",
        "动机", "目的", "贡献", "创新",
    ),
    "method": (
        "loss", "objective", "method", "approach", "architecture", "模型",
        "方法", "损失", "框架", "算法", "为什么",
    ),
    "experimental_setup": (
        "learning rate", "batch", "optimizer", "epoch", "training", "学习率",
        "批次", "优化器", "训练参数", "训练设置", "设置",
    ),
    "implementation_details": (
        "implementation", "training detail", "hyperparameter", "实现", "参数", "代码",
    ),
    "ablation": ("ablation", "消融"),
    "results": (
        "table", "figure", "result", "accuracy", "score", "performance", "表格",
        "图表", "结果", "指标", "基线",
    ),
    "experiments": ("experiment", "evaluation", "实验", "结果", "对比"),
    "dataset": ("dataset", "benchmark", "data", "数据集", "数据"),
    "related_work": ("related work", "prior work", "相关工作", "已有研究"),
    "background": ("background", "definition", "preliminary", "背景", "定义"),
    "discussion": (
        "limitation", "discussion", "future work", "局限", "不足", "讨论", "未来工作",
    ),
    "conclusion": ("conclusion", "finding", "结论", "发现", "总结"),
}


@dataclass(frozen=True)
class QueryRoute:
    intents: tuple[str, ...] = ()
    preferred_sections: tuple[str, ...] = ()
    expansion_terms: tuple[str, ...] = ()
    broad_question: bool = False


@dataclass(frozen=True)
class _IntentRule:
    name: str
    phrases: tuple[str, ...]
    sections: tuple[str, ...]
    expansions: tuple[str, ...]
    broad: bool = False


_INTENT_RULES = (
    _IntentRule(
        "title",
        ("标题", "题目", "论文名", "文章名", "paper title", "title of"),
        ("front_matter", "abstract"),
        ("title", "paper", "name"),
        True,
    ),
    _IntentRule(
        "overview",
        (
            "主题", "主旨", "大意", "主要内容", "核心内容", "讲了什么", "研究什么",
            "做了什么", "关于什么", "概括", "概述", "总结论文", "论文摘要",
            "paper about", "main idea", "main topic", "overview", "summarize",
            "summary of",
        ),
        ("front_matter", "abstract", "introduction", "conclusion"),
        ("abstract", "overview", "summary", "main", "idea", "topic"),
        True,
    ),
    _IntentRule(
        "research_problem",
        (
            "研究问题", "研究目标", "研究目的", "解决什么", "要解决", "针对什么",
            "为什么研究", "研究动机", "动机是什么", "背景是什么", "面临什么挑战", "挑战",
            "痛点", "research problem", "motivation", "objective", "research goal",
            "challenge addressed",
        ),
        ("abstract", "introduction", "background", "conclusion"),
        ("research", "problem", "motivation", "challenge", "objective", "aim"),
        True,
    ),
    _IntentRule(
        "contributions",
        (
            "贡献", "创新", "创新点", "新颖性", "亮点", "价值是什么", "提出了什么",
            "改进了什么", "优势是什么", "contribution", "what is new", "novelty",
            "innovation", "key advance",
        ),
        ("abstract", "introduction", "method", "conclusion"),
        ("contribution", "novelty", "innovation", "propose", "introduce"),
        True,
    ),
    _IntentRule(
        "method",
        (
            "使用什么方法", "采用什么方法", "方法是什么", "怎么实现", "如何实现",
            "模型结构", "网络结构", "整体框架", "工作流程", "算法流程", "技术路线",
            "method", "approach", "architecture", "framework", "pipeline",
        ),
        ("method", "background", "implementation_details"),
        ("method", "approach", "architecture", "framework", "algorithm"),
    ),
    _IntentRule(
        "dataset",
        ("数据集", "数据来源", "训练数据", "测试数据", "样本", "benchmark", "dataset", "corpus"),
        ("dataset", "experimental_setup", "experiments"),
        ("dataset", "data", "benchmark", "corpus", "training", "test"),
    ),
    _IntentRule(
        "training",
        (
            "训练设置", "实验设置", "实现细节", "超参数", "学习率", "批次", "优化器",
            "训练轮数", "硬件", "implementation detail", "training setting",
            "hyperparameter", "learning rate", "batch size", "optimizer",
        ),
        ("experimental_setup", "implementation_details", "experiments", "appendix"),
        ("training", "implementation", "hyperparameter", "setup", "configuration"),
    ),
    _IntentRule(
        "results",
        (
            "实验结果", "主要结果", "效果如何", "性能如何", "表现如何", "提升多少",
            "结果说明", "达到多少", "准确率", "得分", "result", "performance",
            "accuracy", "score",
        ),
        ("results", "experiments", "ablation", "conclusion"),
        ("result", "performance", "evaluation", "accuracy", "score"),
    ),
    _IntentRule(
        "comparison",
        ("基线", "对比方法", "优于", "超过", "相比", "比较", "baseline", "compared with", "outperform"),
        ("results", "experiments", "related_work"),
        ("baseline", "comparison", "compared", "outperform", "performance"),
    ),
    _IntentRule(
        "ablation",
        ("消融", "模块作用", "组件作用", "去掉", "移除", "ablation", "component analysis"),
        ("ablation", "results", "experiments"),
        ("ablation", "component", "remove", "without"),
    ),
    _IntentRule(
        "limitations",
        (
            "局限", "不足", "缺点", "弱点", "失败案例", "未来工作", "改进方向",
            "limitation", "weakness", "failure case", "future work",
        ),
        ("discussion", "conclusion", "appendix"),
        ("limitation", "weakness", "failure", "future", "work"),
    ),
    _IntentRule(
        "conclusion",
        ("结论", "最终发现", "主要发现", "研究发现", "作者认为", "conclusion", "finding", "takeaway"),
        ("conclusion", "discussion", "abstract"),
        ("conclusion", "finding", "takeaway", "result"),
        True,
    ),
    _IntentRule(
        "related_work",
        ("相关工作", "已有研究", "前人工作", "现有方法", "与以往", "related work", "prior work", "previous method"),
        ("related_work", "background", "introduction"),
        ("related", "prior", "previous", "existing", "work"),
    ),
    _IntentRule(
        "resources",
        ("代码地址", "开源代码", "项目地址", "数据地址", "github", "source code", "code available"),
        ("front_matter", "introduction", "appendix", "conclusion"),
        ("code", "github", "repository", "available", "dataset"),
    ),
    _IntentRule(
        "definition",
        ("是什么含义", "如何定义", "定义是什么", "公式", "符号", "变量", "definition", "equation", "formula", "denote"),
        ("background", "method", "appendix"),
        ("definition", "define", "denote", "equation", "formula"),
    ),
    _IntentRule(
        "table_figure",
        ("表格", "图表", "图中", "表中", "table ", "figure ", "fig. "),
        ("results", "experiments", "ablation", "appendix"),
        ("table", "figure", "result"),
    ),
)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: PaperChunk
    score: float
    matched_terms: tuple[str, ...]
    lexical_score: float = 0.0
    semantic_score: float | None = None
    retrieval_reasons: tuple[str, ...] = ()
    low_confidence: bool = False
    exact_phrase_match: bool = False
    section_relevant: bool = False


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _unique(items: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item for item in items if item))


def route_query(query: str) -> QueryRoute:
    """Recognize broad and technical question intents in Chinese or English."""

    normalized = _normalize(query)
    intents: list[str] = []
    sections: list[str] = []
    expansions: list[str] = []
    broad = False
    for rule in _INTENT_RULES:
        if any(phrase in normalized for phrase in rule.phrases):
            intents.append(rule.name)
            sections.extend(rule.sections)
            expansions.extend(rule.expansions)
            broad = broad or rule.broad
    return QueryRoute(
        intents=_unique(intents),
        preferred_sections=_unique(sections),
        expansion_terms=_unique(expansions),
        broad_question=broad,
    )


def tokenize(text: str) -> list[str]:
    """Tokenize English, numbers, and Chinese bigrams without extra packages."""

    normalized = _normalize(text)
    tokens = [token for token in _ENGLISH_OR_NUMBER.findall(normalized) if token not in _STOPWORDS]
    # Keep both the full identifier and useful components of hyphenated terms
    # such as macro-F1 and majority-class.
    components = [
        part for token in tokens if "-" in token
        for part in token.split("-") if len(part) >= 2 and part not in _STOPWORDS
    ]
    tokens.extend(components)
    for sequence in _CHINESE_SEQUENCE.findall(normalized):
        if len(sequence) == 1:
            if sequence not in _STOPWORDS:
                tokens.append(sequence)
            continue
        if len(sequence) <= 8 and sequence not in _STOPWORDS:
            tokens.append(sequence)
        tokens.extend(
            piece
            for index in range(len(sequence) - 1)
            if (piece := sequence[index : index + 2]) not in _STOPWORDS
        )
    return tokens


def _query_tokens(query: str, route: QueryRoute) -> list[str]:
    normalized = _normalize(query)
    tokens = tokenize(normalized)
    for phrase, expansions in _QUERY_EXPANSIONS.items():
        if phrase in normalized:
            tokens.extend(expansions)
    tokens.extend(route.expansion_terms)
    return [token for token in tokens if token not in _STOPWORDS]


def query_terms(query: str, route: QueryRoute) -> set[str]:
    return set(_query_tokens(query, route))


def informative_terms(terms: set[str]) -> set[str]:
    return {term for term in terms - _WEAK_MATCH_TERMS if not _NUMBER_PATTERN.fullmatch(term)}


def query_phrase(query: str) -> re.Pattern | None:
    text = " ".join(_normalize(query).split()).strip(" ?!。？！")
    if len(text) < 4:
        return None
    left = r"(?<![a-z0-9_.])" if re.match(r"[a-z0-9]", text) else ""
    right = r"(?![a-z0-9_]|\.\d)" if re.search(r"[a-z0-9]$", text) else ""
    return re.compile(left + re.escape(text) + right)


def infer_sections(query: str) -> set[str]:
    """Infer likely paper sections for soft boosts, never hard filtering."""

    normalized = _normalize(query)
    route = route_query(query)
    inferred = {section for section in route.preferred_sections if section != "front_matter"}
    inferred.update(
        section
        for section, keywords in _SECTION_INTENTS.items()
        if any(keyword in normalized for keyword in keywords)
    )
    return inferred


def _section_key(chunk: PaperChunk) -> str:
    return chunk.section or "front_matter"


def _normalized_scores(values: Mapping[str, float], *, relative: bool) -> dict[str, float]:
    if not values:
        return {}
    minimum = min(values.values())
    maximum = max(values.values())
    if maximum <= 0:
        return {key: 0.0 for key in values}
    if not relative:
        return {key: max(0.0, value) / maximum for key, value in values.items()}
    if maximum - minimum < 1e-6:
        return {key: 0.5 for key in values}
    return {key: (value - minimum) / (maximum - minimum) for key, value in values.items()}


def _select_diverse(
    ranked: list[RetrievedChunk],
    top_k: int,
    token_sets: Mapping[str, set[str]],
) -> list[RetrievedChunk]:
    selected: list[RetrievedChunk] = []
    for item in ranked:
        candidate_tokens = token_sets.get(item.chunk.chunk_id, set())
        too_similar = False
        for existing in selected:
            existing_tokens = token_sets.get(existing.chunk.chunk_id, set())
            union = candidate_tokens | existing_tokens
            overlap = len(candidate_tokens & existing_tokens) / max(1, len(union))
            if overlap >= 0.88:
                too_similar = True
                break
        if not too_similar:
            selected.append(item)
        if len(selected) >= top_k:
            return selected
    if len(selected) < top_k:
        selected_ids = {item.chunk.chunk_id for item in selected}
        selected.extend(item for item in ranked if item.chunk.chunk_id not in selected_ids)
    return selected[:top_k]


def retrieve_chunks(
    chunks: list[PaperChunk],
    query: str,
    top_k: int = 5,
    section: str | None = None,
    k1: float = 1.5,
    b: float = 0.75,
    semantic_scores: Mapping[str, float] | None = None,
) -> list[RetrievedChunk]:
    """Rank chunks with BM25, multilingual semantics, intent, and fallbacks."""

    if top_k <= 0 or not query.strip():
        return []
    candidates = [
        chunk
        for chunk in chunks
        if (section is None or chunk.section == section)
        and (section == "references" or chunk.section != "references")
    ]
    route = route_query(query)
    query_tokens = _query_tokens(query, route)
    if not candidates or not query_tokens:
        return []

    route_sections = set(route.preferred_sections)
    route_sections.update(infer_sections(query))
    preferred_sections = {section} if section is not None else set(route_sections)
    documents = [strip_page_markers(chunk.text) for chunk in candidates]
    document_tokens = [tokenize(text) for text in documents]
    token_sets = {chunk.chunk_id: set(tokens) for chunk, tokens in zip(candidates, document_tokens)}
    average_length = sum(map(len, document_tokens)) / max(1, len(document_tokens))
    document_frequency: Counter[str] = Counter()
    for tokens in document_tokens:
        document_frequency.update(set(tokens))

    query_terms = set(query_tokens)
    query_numbers = set(_NUMBER_PATTERN.findall(_normalize(query)))
    phrase = query_phrase(query)
    document_count = len(candidates)
    lexical_values: dict[str, float] = {}
    matched_by_chunk: dict[str, tuple[str, ...]] = {}
    exact_by_chunk: dict[str, bool] = {}

    for chunk, text, tokens in zip(candidates, documents, document_tokens):
        frequencies = Counter(tokens)
        document_length = len(tokens)
        matched_terms = query_terms.intersection(frequencies)
        score = 0.0
        for term in matched_terms:
            frequency = frequencies[term]
            frequency_in_documents = document_frequency[term]
            inverse_document_frequency = math.log(
                1 + (document_count - frequency_in_documents + 0.5) / (frequency_in_documents + 0.5)
            )
            length_normalization = 1 - b + b * document_length / max(1.0, average_length)
            score += inverse_document_frequency * (
                frequency * (k1 + 1) / (frequency + k1 * length_normalization)
            )
        normalized_document = re.sub(r"\s+", " ", _normalize(text))
        matching_numbers = query_numbers.intersection(_NUMBER_PATTERN.findall(normalized_document))
        if informative_terms(matched_terms):
            score += 1.5 * len(matching_numbers)
        score += 0.15 * len(matched_terms)
        exact_match = bool(phrase and phrase.search(normalized_document))
        if exact_match:
            score += 3.0
        lexical_values[chunk.chunk_id] = score
        matched_by_chunk[chunk.chunk_id] = tuple(sorted(matched_terms))
        exact_by_chunk[chunk.chunk_id] = exact_match

    supplied_semantic = semantic_scores or {}
    semantic_values = {
        chunk.chunk_id: float(supplied_semantic[chunk.chunk_id])
        for chunk in candidates
        if chunk.chunk_id in supplied_semantic
    }
    lexical_normalized = _normalized_scores(lexical_values, relative=False)
    semantic_normalized = _normalized_scores(semantic_values, relative=True)
    has_semantic = bool(semantic_values)
    ranked: list[RetrievedChunk] = []

    for chunk in candidates:
        chunk_id = chunk.chunk_id
        lexical = lexical_normalized.get(chunk_id, 0.0)
        semantic = semantic_normalized.get(chunk_id, 0.0)
        section_prior = 1.0 if _section_key(chunk) in preferred_sections else 0.0
        section_relevant = _section_key(chunk) in route_sections
        position_prior = 1.0 / (1.0 + 0.12 * max(0, chunk.page_start - 1))
        exact = 1.0 if exact_by_chunk[chunk_id] else 0.0
        if has_semantic:
            combined = (
                0.44 * semantic + 0.38 * lexical + 0.12 * section_prior
                + 0.04 * exact + 0.02 * position_prior
            )
        else:
            combined = 0.70 * lexical + 0.22 * section_prior + 0.06 * exact + 0.02 * position_prior

        reasons: list[str] = []
        if lexical_values[chunk_id] > 0:
            reasons.append("关键词匹配")
        if has_semantic:
            reasons.append("多语言语义匹配")
        if section_prior:
            reasons.append("问题意图章节")
        if exact:
            reasons.append("完整短语匹配")
        raw_semantic = semantic_values.get(chunk_id)
        low_confidence = lexical_values[chunk_id] <= 0 and (
            raw_semantic is None or raw_semantic < 0.45
        )
        ranked.append(
            RetrievedChunk(
                chunk=chunk,
                score=combined,
                matched_terms=matched_by_chunk[chunk_id],
                lexical_score=lexical_values[chunk_id],
                semantic_score=semantic_values.get(chunk_id) if has_semantic else None,
                retrieval_reasons=tuple(reasons) or ("低相关度兜底",),
                low_confidence=low_confidence,
                exact_phrase_match=bool(exact),
                section_relevant=section_relevant,
            )
        )

    ranked.sort(key=lambda item: (-item.score, item.chunk.page_start, item.chunk.chunk_id))
    if section is not None or has_semantic or any(value > 0 for value in lexical_values.values()):
        return _select_diverse(ranked, top_k, token_sets)
    if preferred_sections:
        fallback = [item for item in ranked if _section_key(item.chunk) in preferred_sections]
        if fallback:
            return _select_diverse(fallback, top_k, token_sets)

    # Unknown zero-overlap questions remain empty instead of sending random
    # paper text. General questions are handled by the intent fallback above.
    return []
