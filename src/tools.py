from typing import List, Dict
import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpointEmbeddings
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()

# Configuration (must match ingest.py)
CHROMA_PATH = "chroma_db"
HF_EMBEDDING_MODEL = "BAAI/bge-m3"

def get_retriever():
    """
    Returns the VectorStore retriever with LOCAL embeddings.
    """
    from src.local_embeddings import LocalHFEmbeddings
    import chromadb
    from chromadb.config import Settings
    
    embedding_model = LocalHFEmbeddings(model_name="BAAI/bge-m3")

    # Create client with explicit settings for Python 3.13 compatibility
    chroma_client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(
            anonymized_telemetry=False,
            allow_reset=True
        )
    )
    
    vectorstore = Chroma(
        client=chroma_client,
        collection_name="omnisight_collection",
        embedding_function=embedding_model
    )
    # k=5 is a good default
    return vectorstore.as_retriever(search_kwargs={"k": 5})

@tool
def retrieve_documents(query: str) -> List[Dict]:
    """
    Retrieve documents relevant to the query from the vector store.
    Use this to find information in the technical manuals.
    """
    retriever = get_retriever()
    docs = retriever.invoke(query)
    
    # Return list of dicts for the agent state
    return [{"page_content": d.page_content, "metadata": d.metadata} for d in docs]
