"""Rank citable passages and check the evidence requested by a question."""

import re
import unicodedata
from dataclasses import dataclass

from .chunking import readable_window_spans, split_page_texts
from .models import PaperChunk, RetrievalConfidenceLevel
from .retrieval import QueryRoute, informative_terms, query_phrase, query_terms, route_query, tokenize

SEMANTIC_FLOOR = 0.78
QUOTE_CHARACTERS = 700

_NUMERIC_QUESTION = re.compile(
    r"多少|几(?:个|条|轮|次|项|倍|秒|页|年|%)|数值|分数|"
    r"\b(?:how (?:many|much|long)|what (?:was|is) (?:the )?(?:score|value|rate|number))\b",
    re.I,
)
_NUMERIC_TEXT = re.compile(r"(?<![a-z0-9_.])\d+(?:\.\d+)?(?![a-z0-9_]|\.\d)", re.I)
_SENTENCE_BREAK = re.compile(
    r"(?<=[。！？])\s*|(?<=[.!?])\s+(?=[A-Z“])|[;；]|\b(?:but|whereas)\b|\n[ \t]*\n"
)
_NOT_REPORTED = re.compile(
    r"\b(?:not|never)\s+(?:explicitly\s+)?(?:report(?:ed)?|specif(?:y|ied)|provid(?:e|ed)|disclos(?:e|ed)|giv(?:e|en))\b|"
    r"\bno\b.{0,60}\b(?:reported|specified|provided|given|available)\b|"
    r"(?:未|没有|并未)(?:明确)?(?:报告|披露|提供|说明|记录|给出)|(?:不详|未提及)",
    re.I | re.S,
)
_TABLE_LINE = re.compile(r"\S[ \t]{2,}\S|^\s*\|.+\|\s*$")
_MAJORITY_CLASS = re.compile(r"多数类|\bmajority[ -]class\b", re.I)
_BASELINE = re.compile(r"基线|对照组|\bbaselines?\b", re.I)
_MEMORY_UNIT = r"\d+(?:\.\d+)?\s*(?:gib|mib|gb|mb|tb)(?![a-z])"
_GPU = r"\b(?:gpus?|graphics cards?|accelerators?)\b|显卡|图形处理器"
_GPU_MODEL = (
    r"(?<![a-z0-9])(?:(?:rtx|gtx|quadro)\s*[a-z]?\d{3,4}|[abhlmkpvt]\d{2,4}|"
    r"t4|gh\d{3}|mi\s*\d{2,3}[a-z]*|rx\s*\d{4}|arc\s+[ab]\d{3}|"
    r"(?:intel\s+)?iris\s+xe|apple\s+m\d+(?:\s+(?:pro|max|ultra))?)(?![a-z0-9])"
)
_MEMORY = r"(?:gpu|graphics)\s+memory|\bvram\b|显存"
_PEAK_MEMORY = (
    r"(?:peak|max(?:imum)?)\b.{0,40}(?:gpu\s+memory|vram)|"
    r"(?:gpu\s+memory|vram).{0,30}\bpeak\b|峰值显存|显存峰值|最大显存"
)
_EXPLANATORY_QUESTION = re.compile(
    r"为什么|有什么作用|如何(?:降低|减少|优化|估算|计算|测量)|怎么(?:降低|减少|优化|估算|计算|测量)|"
    r"\bwhy\b|\bhow (?:does|do|to|can)\b",
    re.I,
)


@dataclass(frozen=True)
class EvidenceField:
    name: str
    request: re.Pattern
    mention: re.Pattern
    value: re.Pattern

    def in_quote(self, quote: str) -> str | None:
        status = None
        for sentence in _SENTENCE_BREAK.split(quote):
            if not self.mention.search(sentence):
                continue
            if _NOT_REPORTED.search(sentence):
                status = "not_reported"
            elif self.value.search(sentence):
                return "found"
        return status


_FIELDS = (
    EvidenceField(
        "GPU 型号",
        re.compile(
            rf"(?:{_GPU}).{{0,16}}(?:型号|机型|model)|(?:哪(?:种|款|个)|型号).{{0,10}}(?:{_GPU})|"
            rf"\b(?:which|what)\s+(?:{_GPU})(?!\s+(?:memory|usage|utilization|load)\b)",
            re.I | re.S,
        ),
        re.compile(rf"{_GPU}|\b(?:nvidia|amd instinct|geforce|tesla)\b", re.I),
        re.compile(_GPU_MODEL, re.I),
    ),
    EvidenceField("峰值显存", re.compile(_PEAK_MEMORY, re.I | re.S), re.compile(_PEAK_MEMORY, re.I | re.S), re.compile(_MEMORY_UNIT, re.I)),
    EvidenceField("显存", re.compile(_MEMORY, re.I), re.compile(_MEMORY, re.I), re.compile(_MEMORY_UNIT, re.I)),
)


@dataclass(frozen=True)
class EvidenceQuery:
    text: str
    route: QueryRoute
    terms: set[str]
    anchors: set[str]
    literal: set[str]
    phrase: re.Pattern | None
    target: re.Pattern | None
    expects_number: bool
    fields: tuple[EvidenceField, ...]

    @classmethod
    def from_text(cls, text: str) -> "EvidenceQuery":
        normalized = unicodedata.normalize("NFKC", text)
        route = route_query(normalized)
        terms = query_terms(normalized, route)
        fields = ()
        if not _EXPLANATORY_QUESTION.search(normalized):
            fields = tuple(field for field in _FIELDS if field.request.search(normalized))
        if any(field.name == "峰值显存" for field in fields):
            fields = tuple(field for field in fields if field.name != "显存")
        target = next((pattern for pattern in (_MAJORITY_CLASS, _BASELINE) if pattern.search(normalized)), None)
        return cls(
            text, route, terms, informative_terms(terms),
            informative_terms(set(tokenize(normalized))), query_phrase(normalized), target,
            bool(_NUMERIC_QUESTION.search(normalized)), fields,
        )


@dataclass(frozen=True)
class RankedExcerpt:
    page: int
    quote: str
    score: float
    level: RetrievalConfidenceLevel
    fields: dict[str, str]


def _table_spans(text: str) -> list[tuple[int, int]]:
    """Keep a nearby table header and its rows in one exact quotation."""
    tables, rows = [], []
    for line in re.finditer(r"[^\n]+", text):
        if _TABLE_LINE.search(line.group().strip()):
            rows.append((line.start(), line.end()))
            continue
        if line.group().strip():
            if len(rows) >= 2 and rows[-1][1] - rows[0][0] <= QUOTE_CHARACTERS:
                tables.append((rows[0][0], rows[-1][1]))
            rows.clear()
    if len(rows) >= 2 and rows[-1][1] - rows[0][0] <= QUOTE_CHARACTERS:
        tables.append((rows[0][0], rows[-1][1]))
    return tables


def _quote_candidates(text: str) -> list[str]:
    tables = _table_spans(text)
    candidates = [text[start:end].strip() for start, end in tables]
    for paragraph in re.finditer(r"\S.*?(?=\n[ \t]*\n|\Z)", text, re.S):
        if any(start <= paragraph.start() and paragraph.end() <= end for start, end in tables):
            continue
        body = paragraph.group().rstrip()
        for start, end in readable_window_spans(body, QUOTE_CHARACTERS, 160):
            candidates.append(body[start:end].strip())
    return list(dict.fromkeys(quote for quote in candidates if quote))


@dataclass(frozen=True)
class _QuoteMatch:
    anchors: int
    terms: int
    literal: bool
    numeric: bool
    exact: bool
    target: bool
    fields: dict[str, str]


def _match_quote(query: EvidenceQuery, quote: str) -> _QuoteMatch:
    terms = set(tokenize(quote))
    fields = {}
    for field in query.fields:
        if value := field.in_quote(quote):
            fields[field.name] = value
    normalized = " ".join(unicodedata.normalize("NFKC", quote).casefold().split())
    return _QuoteMatch(
        len(query.anchors & terms), len(query.terms & terms), bool(query.literal & terms),
        bool(_NUMERIC_TEXT.search(normalized)), bool(query.phrase and query.phrase.search(normalized)),
        bool(query.target and query.target.search(normalized)), fields,
    )


def rank_excerpts(
    chunk: PaperChunk, query: EvidenceQuery, *, semantic: bool, section_relevant: bool,
) -> list[RankedExcerpt]:
    candidates = [
        (page, quote, _match_quote(query, quote))
        for page, text in split_page_texts(chunk.text).items()
        for quote in _quote_candidates(text)
    ]
    if query.fields:
        candidates = [item for item in candidates if item[2].fields]
    if not candidates:
        return []

    def preliminary(item):
        _, quote, match = item
        return (len(match.fields), match.target, match.exact, match.anchors, match.numeric and query.expects_number, match.terms, -len(quote))

    candidates.sort(key=preliminary, reverse=True)
    dense_scores = {}
    if semantic:
        from .semantic import get_encoder, model_directory, query_vector
        try:
            directory = str(model_directory())
            encoder = get_encoder(directory)
            if encoder:
                shortlist = list(dict.fromkeys(item[1] for item in candidates[:16]))
                scores = encoder.encode(shortlist) @ query_vector(query.text, directory)
                dense_scores = dict(zip(shortlist, map(float, scores)))
        except Exception:
            # Lexical evidence remains available when the local encoder is unavailable.
            pass

    found = []
    for page, quote, match in candidates:
        dense = dense_scores.get(quote, 0.0)
        broad = query.route.broad_question and section_relevant
        if not (match.fields or match.anchors or match.exact or dense >= SEMANTIC_FLOOR or broad):
            continue
        all_fields_found = len(match.fields) == len(query.fields) and all(value == "found" for value in match.fields.values())
        strong_match = (match.exact and match.anchors > 0) or (match.anchors >= 2 and match.literal)
        strong_match = strong_match and (query.target is None or match.target)
        high = all_fields_found if query.fields else strong_match and (not query.expects_number or match.numeric)
        score = (
            2.0 * match.anchors + 0.25 * min(4, match.terms) + 1.5 * match.exact
            + 0.7 * (match.numeric and query.expects_number and bool(match.anchors))
            + 2.0 * (len(match.fields) + match.target) + 2.0 * max(0.0, dense - 0.68)
        )
        found.append(RankedExcerpt(page, quote, score, "high" if high else "medium", match.fields))
    return sorted(found, key=lambda item: (-item.score, len(item.quote)))
