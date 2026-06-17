from typing import List, Dict, Optional
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

# Configuration (must match ingest.py)
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "omnisight_collection"
HF_EMBEDDING_MODEL = "BAAI/bge-m3"


@lru_cache(maxsize=1)
def _get_embeddings():
    """Load the local embedding model once and reuse it (it is expensive to init)."""
    from src.local_embeddings import LocalHFEmbeddings
    return LocalHFEmbeddings(model_name=HF_EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _get_vectorstore() -> Chroma:
    """Return a cached Chroma vector store bound to the shared client."""
    import chromadb
    from chromadb.config import Settings

    chroma_client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )
    return Chroma(
        client=chroma_client,
        collection_name=COLLECTION_NAME,
        embedding_function=_get_embeddings(),
    )


def get_retriever(
    k: int = 5,
    metadata_filter: Optional[Dict] = None,
    hybrid: bool = False,
):
    """
    Build a retriever over the vector store.

    Args:
        k: number of chunks to return.
        metadata_filter: optional Chroma ``where`` filter, e.g. ``{"source": "NVDA"}``.
        hybrid: if True, blend dense (vector) retrieval with sparse BM25 keyword
            search via an EnsembleRetriever - better recall on exact figures/terms.
    """
    vectorstore = _get_vectorstore()
    search_kwargs: Dict = {"k": k}
    if metadata_filter:
        search_kwargs["filter"] = metadata_filter

    dense = vectorstore.as_retriever(search_kwargs=search_kwargs)

    if not hybrid:
        return dense

    # Sparse keyword retriever built from whatever is currently stored.
    try:
        from langchain_community.retrievers import BM25Retriever
        from langchain.retrievers import EnsembleRetriever

        data = vectorstore.get(include=["documents", "metadatas"])
        texts = data.get("documents", []) or []
        metadatas = data.get("metadatas", []) or []
        if not texts:
            return dense

        docs = [
            Document(page_content=t, metadata=m or {})
            for t, m in zip(texts, metadatas)
        ]
        bm25 = BM25Retriever.from_documents(docs)
        bm25.k = k
        return EnsembleRetriever(retrievers=[dense, bm25], weights=[0.5, 0.5])
    except Exception as e:  # pragma: no cover - defensive
        print(f"⚠️ Hybrid search unavailable ({e}). Using dense retrieval only.")
        return dense


@tool
def retrieve_documents(query: str) -> List[Dict]:
    """
    Retrieve documents relevant to the query from the vector store.
    Use this to find information in the technical manuals.
    """
    retriever = get_retriever()
    docs = retriever.invoke(query)
    return [{"page_content": d.page_content, "metadata": d.metadata} for d in docs]
