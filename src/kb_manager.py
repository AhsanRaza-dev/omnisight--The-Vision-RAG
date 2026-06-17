"""
Knowledge-base management.

Thin helpers over the ChromaDB collection so the UI can show what has been
ingested, delete a single source, or wipe the whole store - without each call
site re-creating a client.
"""
import os
import shutil
from collections import defaultdict
from typing import Dict, List

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "omnisight_collection"


def _get_client():
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(anonymized_telemetry=False, allow_reset=True),
    )


def _get_collection():
    client = _get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def get_stats() -> Dict:
    """Return total chunk count and per-source breakdown."""
    if not os.path.exists(CHROMA_PATH):
        return {"total_chunks": 0, "sources": [], "num_sources": 0}

    try:
        collection = _get_collection()
        total = collection.count()
        if total == 0:
            return {"total_chunks": 0, "sources": [], "num_sources": 0}

        # Pull only metadata - cheaper than dragging documents along.
        data = collection.get(include=["metadatas"])
        metadatas = data.get("metadatas", []) or []

        per_source: Dict[str, int] = defaultdict(int)
        for md in metadatas:
            src = (md or {}).get("source") or (md or {}).get("file_path") or "unknown"
            per_source[os.path.basename(str(src))] += 1

        sources = [
            {"source": name, "chunks": count}
            for name, count in sorted(per_source.items(), key=lambda x: -x[1])
        ]
        return {
            "total_chunks": total,
            "sources": sources,
            "num_sources": len(sources),
        }
    except Exception as e:  # pragma: no cover - defensive
        print(f"⚠️ Could not read KB stats: {e}")
        return {"total_chunks": 0, "sources": [], "num_sources": 0, "error": str(e)}


def list_sources() -> List[str]:
    """Return just the source names currently in the store."""
    return [s["source"] for s in get_stats().get("sources", [])]


def delete_source(source: str) -> int:
    """
    Delete every chunk whose ``source`` basename matches ``source``.
    Returns the number of chunks removed.
    """
    collection = _get_collection()
    before = collection.count()

    # Metadata may store either bare basename or a full path, so match both.
    data = collection.get(include=["metadatas"])
    ids = data.get("ids", []) or []
    metadatas = data.get("metadatas", []) or []

    to_delete = [
        _id
        for _id, md in zip(ids, metadatas)
        if os.path.basename(str((md or {}).get("source", ""))) == source
        or os.path.basename(str((md or {}).get("file_path", ""))) == source
    ]
    if to_delete:
        collection.delete(ids=to_delete)

    return before - collection.count()


def reset_kb() -> bool:
    """Delete the entire vector store. Returns True on success."""
    try:
        # Drop the collection cleanly, then remove the on-disk folder.
        try:
            client = _get_client()
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

        if os.path.exists(CHROMA_PATH):
            shutil.rmtree(CHROMA_PATH, ignore_errors=True)
        return True
    except Exception as e:  # pragma: no cover - defensive
        print(f"⚠️ Could not reset KB: {e}")
        return False
