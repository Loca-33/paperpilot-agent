"""Optional local multilingual embeddings for single-paper retrieval."""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from .models import PaperChunk


DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


@dataclass(frozen=True)
class SemanticScoreResult:
    scores: dict[str, float]
    available: bool
    message: str = ""


def _semantic_enabled() -> bool:
    value = os.getenv("PAPERPILOT_SEMANTIC_RETRIEVAL", "true").strip().casefold()
    return value not in {"0", "false", "no", "off"}


@lru_cache(maxsize=2)
def _load_model(model_name: str):
    # Imported lazily so the rest of PaperPilot still works if the optional
    # local semantic dependency has not been installed yet.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


@lru_cache(maxsize=4)
def _encode_passages(model_name: str, passages: tuple[str, ...]):
    model = _load_model(model_name)
    return model.encode(
        list(passages),
        batch_size=16,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def build_semantic_scores(
    chunks: Sequence[PaperChunk],
    query: str,
    model_name: str | None = None,
) -> SemanticScoreResult:
    """Return cosine scores for a Chinese or English query and paper chunks.

    The model and passage matrix are cached in-process.  Failure to load the
    optional model degrades to lexical/intent retrieval instead of breaking
    the paper analysis or question-answering UI.
    """

    if not _semantic_enabled():
        return SemanticScoreResult(
            scores={},
            available=False,
            message="本地语义检索已通过环境变量关闭。",
        )
    if not chunks or not query.strip():
        return SemanticScoreResult(scores={}, available=False)

    selected_model = (
        model_name
        or os.getenv("PAPERPILOT_EMBEDDING_MODEL", "").strip()
        or DEFAULT_EMBEDDING_MODEL
    )
    passages = tuple(f"passage: {chunk.text}" for chunk in chunks)
    try:
        model = _load_model(selected_model)
        passage_vectors = _encode_passages(selected_model, passages)
        query_vector = model.encode(
            [f"query: {query.strip()}"],
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]
        similarities = passage_vectors @ query_vector
    except ImportError:
        return SemanticScoreResult(
            scores={},
            available=False,
            message="未安装 sentence-transformers，已使用关键词与意图检索。",
        )
    except Exception:
        return SemanticScoreResult(
            scores={},
            available=False,
            message=(
                "本地多语言语义模型暂时不可用，已自动退回关键词与意图检索。"
            ),
        )

    return SemanticScoreResult(
        scores={
            chunk.chunk_id: float(score)
            for chunk, score in zip(chunks, similarities)
        },
        available=True,
        message=f"已启用本地多语言语义检索（{selected_model}）。",
    )
