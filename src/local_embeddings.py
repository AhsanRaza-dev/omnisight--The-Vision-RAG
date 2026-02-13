import os
from typing import List
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer
import streamlit as st

class LocalHFEmbeddings(Embeddings):
    """
    Local Embeddings class using sentence-transformers.
    Much faster than API calls - no rate limits, instant embeddings!
    """
    def __init__(self, model_name: str = "BAAI/bge-m3"):
        print(f"Loading local embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print(f"✅ Model loaded successfully!")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents - FAST with local model!"""
        total = len(texts)
        print(f"\n📊 Embedding {total} text chunks locally...")
        
        # Use streamlit progress bar if available
        try:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            embeddings = []
            batch_size = 32  # Process in batches for progress tracking
            
            for i in range(0, total, batch_size):
                batch = texts[i:i + batch_size]
                batch_num = i // batch_size + 1
                total_batches = (total + batch_size - 1) // batch_size
                
                status_text.text(f"⚡ Embedding batch {batch_num}/{total_batches} ({len(batch)} chunks)...")
                
                # Embed batch - this is FAST with local model!
                batch_embeddings = self.model.encode(batch, convert_to_tensor=False, show_progress_bar=False)
                embeddings.extend(batch_embeddings.tolist())
                
                # Update progress
                progress = min((i + batch_size) / total, 1.0)
                progress_bar.progress(progress)
            
            status_text.text(f"✅ Embedded {total} chunks successfully!")
            progress_bar.empty()
            status_text.empty()
            
        except:
            # Fallback if not in streamlit context
            embeddings = self.model.encode(texts, convert_to_tensor=False, show_progress_bar=True)
            embeddings = embeddings.tolist()
            print(f"✅ Embedded {total} chunks!")
        
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query - instant with local model!"""
        embedding = self.model.encode([text], convert_to_tensor=False, show_progress_bar=False)
        return embedding[0].tolist()
