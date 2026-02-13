import os
import time
from typing import List
from langchain_core.embeddings import Embeddings
from huggingface_hub import InferenceClient

class CustomHFEmbeddings(Embeddings):
    """
    Custom Embeddings class that uses Hugging Face Inference API with:
    1. Batching (to avoid 504 Timeouts)
    2. Retry logic (Backoff)
    3. Increased timeout and retries
    """
    def __init__(self, model: str, token: str, batch_size: int = 4):
        self.model = model
        self.client = InferenceClient(token=token, timeout=180) # Increased timeout to 3 minutes
        self.batch_size = batch_size

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of documents."""
        embeddings = []
        total = len(texts)
        
        print(f"Embedding {total} documents in batches of {self.batch_size}...")
        
        for i in range(0, total, self.batch_size):
            batch = texts[i : i + self.batch_size]
            print(f"Processing batch {i//self.batch_size + 1}/{(total + self.batch_size - 1)//self.batch_size} ({len(batch)} docs)...")
            
            # Retry loop with exponential backoff
            for attempt in range(5):  # Increased to 5 attempts
                try:
                    # Add delay before each request to avoid rate limiting
                    if i > 0:
                        time.sleep(2)  # 2 second delay between batches
                    
                    response = self.client.feature_extraction(
                        batch, 
                        model=self.model
                    )
                    
                    # Handle numpy array response
                    import numpy as np
                    if isinstance(response, np.ndarray):
                        response = response.tolist()
                        
                    embeddings.extend(response)
                    print(f"✅ Batch {i//self.batch_size + 1} completed")
                    break
                    
                except Exception as e:
                    wait_time = min(2 ** attempt * 3, 30)  # Cap at 30 seconds
                    print(f"⚠️ Error in batch {i//self.batch_size + 1} (attempt {attempt + 1}/5): {str(e)[:100]}")
                    
                    if attempt < 4:  # Don't sleep on last attempt
                        print(f"   Retrying in {wait_time}s...")
                        time.sleep(wait_time)
                    else:
                        print(f"❌ Failed after 5 attempts. Skipping this batch.")
                        # Return zero embeddings for failed batch to continue
                        print(f"   Using fallback: creating placeholder embeddings")
                        # Create placeholder embeddings (all zeros) - not ideal but allows continuation
                        embedding_dim = 1024  # bge-m3 dimension
                        for _ in batch:
                            embeddings.append([0.0] * embedding_dim)
                        break
                        
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        for attempt in range(5):  # Increased to 5 attempts
            try:
                response = self.client.feature_extraction(texts=[text], model=self.model)
                import numpy as np
                if isinstance(response, np.ndarray):
                        response = response.tolist()
                return response[0]
            except Exception as e:
                wait_time = min(2 ** attempt * 3, 30)
                print(f"⚠️ Query embedding error (attempt {attempt + 1}/5): {str(e)[:100]}")
                if attempt < 4:
                    print(f"   Retrying in {wait_time}s...")
                    time.sleep(wait_time)
        
        # Fallback: return zero embedding
        print("❌ Failed to embed query after 5 attempts. Using placeholder.")
        return [0.0] * 1024

