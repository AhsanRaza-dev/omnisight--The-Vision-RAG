import os
from typing import List, Any
import base64
import io
from PIL import Image
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpointEmbeddings
from langchain_core.documents import Document
from huggingface_hub import InferenceClient
from dotenv import load_dotenv
# NOTE: `unstructured.partition.pdf` is imported lazily inside partition_document()
# because it pulls in heavy optional deps (unstructured_inference, etc.). Keeping it
# out of module scope lets the app, chat, and text/SEC ingestion run without them.

load_dotenv()

# Configuration
CHROMA_PATH = "chroma_db"
DATA_PATH = "data"
HF_EMBEDDING_MODEL = "BAAI/bge-m3"
# Vision model for describing charts/tables/images. Override via env to use a
# stronger VLM (e.g. a hosted Qwen2.5-VL endpoint) without code changes.
HF_VLM_MODEL = os.getenv("OMNISIGHT_VLM_MODEL", "Salesforce/blip-image-captioning-large")

def partition_document(pdf_path: str) -> dict:
    """
    Partitions the PDF into text and images/tables.
    Uses unstructured to extract elements.
    """
    print(f"Partitioning {pdf_path}...")

    try:
        from unstructured.partition.pdf import partition_pdf
    except Exception as e:
        raise RuntimeError(
            "PDF parsing needs the 'unstructured' PDF extras. Install them with:\n"
            "    pip install \"unstructured[pdf]\" unstructured_inference\n"
            "Tip: text-based filings (e.g. SEC .txt) ingest without these.\n"
            f"(original import error: {e})"
        )

    try:
        # Try hi_res first (needs poppler/tesseract)
        print("Attempting 'hi_res' strategy for tables/images...")
        elements = partition_pdf(
            filename=pdf_path,
            infer_table_structure=True,
            strategy="hi_res",
            extract_image_block_types=["Image", "Table"],
            extract_image_block_to_payload=True,
        )
        print(f"Successfully partitioned with 'hi_res'. Found {len(elements)} elements.")
    except Exception as e:
        print(f"Warning: 'hi_res' strategy failed ({e}). Falling back to 'fast' strategy.")
        print("Note: Images and Tables will NOT be extracted in 'fast' mode.")
        elements = partition_pdf(
            filename=pdf_path,
            strategy="fast",
        )
        print(f"Successfully partitioned with 'fast'. Found {len(elements)} elements.")
    
    return elements

def summarize_image(base64_image: str) -> str:
    """
    Sends the base64 image to Hugging Face for a description.
    """
    try:
        image_data = base64.b64decode(base64_image)
        image = Image.open(io.BytesIO(image_data))
        
        client = InferenceClient(token=os.getenv("HUGGINGFACEHUB_API_TOKEN"))
        
        # Using BLIP for image captioning
        summary = client.image_to_text(image, model=HF_VLM_MODEL)
        return summary
    except Exception as e:
        print(f"Error summarizing image: {e}")
        return "Error listing image content."

def create_documents(elements: List[Any]) -> List[Document]:
    """
    Processes partitioned elements into LangChain Documents.
    Summarizes images/tables using VLM.
    """
    documents = []
    
    for element in elements:
        element_type = str(type(element))
        
        if "CompositeElement" in element_type or "Table" in element_type:
            # It's a table or text chunk
            text = str(element)
            metadata = element.metadata.to_dict()
            documents.append(Document(page_content=text, metadata=metadata))
            
        if "Image" in element_type:
             if hasattr(element.metadata, "image_base64") and element.metadata.image_base64:
                 summary = summarize_image(element.metadata.image_base64)
                 
                 # Store the summary as text, but keep reference to origin
                 metadata = element.metadata.to_dict()
                 metadata["type"] = "image_summary"
                 documents.append(Document(page_content=summary, metadata=metadata))

    return documents

def ingest_text_file(text_path: str):
    """
    Ingest plain text files (like SEC filings).
    Chunks the text into manageable pieces with detailed logging.
    """
    print(f"\n📄 Reading text file: {os.path.basename(text_path)}")
    
    with open(text_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    file_size_mb = len(content) / (1024 * 1024)
    print(f"📏 File size: {file_size_mb:.2f} MB ({len(content):,} characters)")
    
    # Simple chunking by paragraphs or character limit
    # For SEC filings, we'll chunk by ~1000 characters with overlap
    chunk_size = 1000
    overlap = 200
    chunks = []
    
    print(f"\n✂️ Chunking text (size={chunk_size}, overlap={overlap})...")
    
    for i in range(0, len(content), chunk_size - overlap):
        chunk = content[i:i + chunk_size]
        if chunk.strip():  # Skip empty chunks
            chunks.append(Document(
                page_content=chunk,
                metadata={
                    "source": os.path.basename(text_path),
                    "file_path": text_path,
                    "chunk_index": len(chunks),
                    "file_type": "text",
                    "char_start": i,
                    "char_end": min(i + chunk_size, len(content))
                }
            ))
        
        # Progress logging every 1000 chunks
        if len(chunks) % 1000 == 0 and len(chunks) > 0:
            progress_pct = (i / len(content)) * 100
            print(f"   📦 Created {len(chunks):,} chunks ({progress_pct:.1f}% complete)...")
    
    print(f"✅ Created {len(chunks):,} text chunks from {os.path.basename(text_path)}")
    return chunks

def ingest(file_path: str):
    """
    Main ingestion function.
    Supports both PDF and text files.
    """
    file_ext = os.path.splitext(file_path)[1].lower()
    
    if file_ext == '.txt':
        # Handle text files (SEC filings)
        processed_docs = ingest_text_file(file_path)
    elif file_ext == '.pdf':
        # Handle PDF files (original logic)
        elements = partition_document(file_path)
        
        processed_docs = []
        
        print("Processing elements...")
        for el in elements:
            if el.category == "CompositeElement":
                processed_docs.append(Document(page_content=el.text, metadata=el.metadata.to_dict()))
            elif el.category == "Table":
                processed_docs.append(Document(page_content=el.text, metadata=el.metadata.to_dict()))
            elif el.category == "Image":
                if hasattr(el.metadata, "image_base64") and el.metadata.image_base64:
                     print("Summarizing an image...")
                     try:
                         summary = summarize_image(el.metadata.image_base64)
                         meta = el.metadata.to_dict()
                         meta["is_image_summary"] = True
                         # Remove large base64 from metadata
                         if "image_base64" in meta:
                             del meta["image_base64"]
                         processed_docs.append(Document(page_content=summary, metadata=meta))
                     except Exception as e:
                         print(f"Failed to summarize image: {e}")
    else:
        raise ValueError(f"Unsupported file type: {file_ext}. Supported types: .pdf, .txt")

    # Tag every chunk with a reliable basename source so the KB panel can group
    # and delete by document, regardless of what the partitioner recorded.
    source_name = os.path.basename(file_path)
    image_chunks = 0
    for d in processed_docs:
        if d.metadata is None:
            d.metadata = {}
        d.metadata.setdefault("source", source_name)
        if d.metadata.get("is_image_summary") or d.metadata.get("type") == "image_summary":
            image_chunks += 1

    print(f"\n🔮 Ingesting {len(processed_docs)} documents into ChromaDB...")
    
    # Use LOCAL embeddings - much faster than API!
    from src.local_embeddings import LocalHFEmbeddings
    print("⚡ Using LOCAL embedding model (no API calls, instant speed!)...")
    embedding_model = LocalHFEmbeddings(model_name="BAAI/bge-m3")

    # ChromaDB settings for Python 3.13 compatibility
    import chromadb
    from chromadb.config import Settings
    
    # Create client with explicit settings
    chroma_client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=Settings(
            anonymized_telemetry=False,
            allow_reset=True
        )
    )
    
    # Get or create collection
    collection = chroma_client.get_or_create_collection(
        name="omnisight_collection",
        metadata={"hnsw:space": "cosine"}
    )
    
    # Use Chroma with existing client
    vectorstore = Chroma(
        client=chroma_client,
        collection_name="omnisight_collection",
        embedding_function=embedding_model
    )
    
    # Add documents
    print(f"\n💾 Adding {len(processed_docs)} documents to vector store...")
    vectorstore.add_documents(documents=processed_docs)

    print("✅ Ingestion complete!")

    return {
        "source": source_name,
        "file_type": file_ext.lstrip("."),
        "chunks": len(processed_docs),
        "image_chunks": image_chunks,
        "text_chunks": len(processed_docs) - image_chunks,
    }

if __name__ == "__main__":
    # Test run
    pdfs = [f for f in os.listdir(DATA_PATH) if f.endswith(".pdf")]
    if pdfs:
        ingest(os.path.join(DATA_PATH, pdfs[0]))
    else:
        print("No PDFs found in data/")
