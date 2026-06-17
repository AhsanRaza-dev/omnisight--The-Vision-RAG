"""
Cross-encoder re-ranking.

The vector retriever returns the top-K by embedding cosine similarity, which is
fast but coarse. A cross-encoder reads (query, document) *together* and produces a
far more accurate relevance score. We over-fetch from the vector store, re-rank,
and keep only the best results before they reach the LLM.

Loaded lazily and cached so the model is only downloaded/initialised once.
"""
from typing import List
from functools import lru_cache

from langchain_core.documents import Document

# Small, fast, accurate cross-encoder. ~80MB.
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=2)
def _get_cross_encoder(model_name: str = DEFAULT_RERANK_MODEL):
    """Load (and cache) the cross-encoder model."""
    from sentence_transformers import CrossEncoder
    print(f"Loading cross-encoder re-ranker: {model_name}...")
    return CrossEncoder(model_name)


def rerank(
    query: str,
    documents: List[Document],
    top_n: int = 5,
    model_name: str = DEFAULT_RERANK_MODEL,
) -> List[Document]:
    """
    Re-rank ``documents`` against ``query`` and return the top ``top_n``.

    The relevance score is written to each returned document's metadata under
    ``rerank_score`` so the UI can surface it. Falls back to the original order
    if the model is unavailable for any reason.
    """
    if not documents:
        return documents

    try:
        model = _get_cross_encoder(model_name)
        pairs = [(query, d.page_content) for d in documents]
        scores = model.predict(pairs)

        scored = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)

        ranked: List[Document] = []
        for doc, score in scored[:top_n]:
            doc.metadata = {**doc.metadata, "rerank_score": round(float(score), 4)}
            ranked.append(doc)
        return ranked
    except Exception as e:  # pragma: no cover - defensive
        print(f"⚠️ Re-ranking failed ({e}). Returning original order.")
        return documents[:top_n]
