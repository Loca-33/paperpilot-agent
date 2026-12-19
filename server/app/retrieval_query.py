"""Resolve short paper follow-ups using the latest compatible user turn."""

import re


_SHORT_SUBJECT = re.compile(
    r"^(?:那(?:么)?\s*|and\s+|(?:what|how) about\s+)?"
    r"(?:多数类基线|基线(?:模型|方法)?|(?:主|该)?模型|对照组|消融(?:实验)?|"
    r"(?:the\s+)?(?:majority.class baseline|baseline|model|ablation))"
    r"\s*(?:呢|是多少|怎么样|表现如何|如何)?[?？。！!\s]*$",
    re.I,
)
_REFERENCE = re.compile(
    r"^(?:那(?:么)?\s*)?(?:它(?:们)?|其(?:中|的)?|上述|前面(?:的)?|刚才(?:的)?|"
    r"这(?:个|种|一)(?:方法|模型|指标|结果|数值|设置)|该(?:方法|模型|指标|设置)|"
    r"it(?:s)?\b|(?:this|that|the same)\s+(?:method|model|metric|result|setting)\b|"
    r"(?:what|how) about\s+(?:it|its|that|the same)\b)",
    re.I,
)
_METRIC = re.compile(
    r"\b(?:(?:macro|micro|weighted)[ -]?)?f1(?:[ -]score)?\b|"
    r"\b(?:accuracy|precision|recall|bleu|rouge(?:-\w+)?|auc\b|auroc|rmse|mae|latency)\b|"
    r"宏平均|微平均|准确率|精确率|召回率|均方根误差|延迟",
    re.I,
)
_SUBJECT = re.compile(
    r"多数类(?:基线|分类器)?|逻辑回归|朴素贝叶斯|随机森林|支持向量机|"
    r"\b(?:TF[ -]IDF|SVM|BM25|Logistic Regression|Naive Bayes|Random Forest|"
    r"majority.class(?: baseline)?|[A-Z]{2,}[A-Za-z]*[-\d][A-Za-z0-9.-]*)\b",
)


def _is_followup(question: str) -> bool:
    return len(question) <= 100 and bool(_SHORT_SUBJECT.fullmatch(question) or _REFERENCE.match(question))


def _previous_questions(messages: list[dict], paper_ids: list[str]):
    scope = set(paper_ids)
    answer = {}
    for message in reversed(messages[-12:]):
        if message["role"] == "assistant":
            answer = message["metadata"]
            continue
        if message["role"] != "user":
            continue
        stored = message["metadata"].get("retrieval_scope")
        if stored:
            earlier_scope = set(stored["paper_ids"])
        else:
            # Earlier conversations can be reused when their task explicitly
            # recorded the same papers. Otherwise resolve from the current turn.
            earlier_scope = set(answer.get("task", {}).get("paper_ids", []))
        if earlier_scope != scope or (stored and stored["source_mode"] == "general"):
            break
        question = message["content"].strip()
        yield question
        if not _is_followup(question):
            break
        answer = {}


def retrieval_query(question: str, messages: list[dict], paper_ids: list[str]) -> str:
    """Carry over a metric or the referenced method when the turn omits it."""
    if not paper_ids or not _is_followup(question):
        return question
    previous = list(_previous_questions(messages, paper_ids))
    if _SHORT_SUBJECT.fullmatch(question):
        # The new subject (for example the baseline) replaces the old one.
        context = next((match.group() for text in previous if (match := _METRIC.search(text))), "")
    else:
        if _SUBJECT.search(question):
            return question
        subjects = (match.group() for text in previous for match in _SUBJECT.finditer(text[:1500]))
        context = next((subject for subject in subjects if not _METRIC.fullmatch(subject)), "")
        if not context and not _METRIC.search(question):
            context = next((match.group() for text in previous if (match := _METRIC.search(text))), "")
    if not context or context.casefold() in question.casefold():
        return question
    return f"{question.rstrip('?？。！! ')} {context}"
