# 🛠️ System Design: OmniSight Multimodal RAG

## 1. Technical Stack Architecture
| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Parsing** | Unstructured.io | Segmenting PDF into Text, Tables, and Images |
| **VLM** | Qwen2.5-VL | Generates semantic descriptions for charts/images |
| **Embeddings** | OpenAI text-embedding-3-large | Converting text/summaries into vectors |
| **Vector Store**| ChromaDB | Hybrid storage for semantic search |
| **Orchestrator**| LangGraph | Managing the Agentic "Self-Correction" loop |
| **Reasoning** | DeepSeek-R1 | Final answer generation and query rewriting |

## 2. The Data Pipeline (Step-by-Step)
### Step A: Multimodal Ingestion
1. PDF is uploaded.
2. `Unstructured` partitions the doc.
3. **Text chunks** are saved directly.
4. **Images/Tables** are sent to the VLM to create "Alt-Text" summaries (e.g., "A bar chart showing a 20% revenue increase in Q3").
5. Both are stored in the Vector DB with cross-linking metadata.



### Step B: The Agentic Query Loop
1. **Input:** User asks: "How did Q3 growth compare to Q2?"
2. **Retrieve:** Agent pulls top 5 text chunks + top 2 image summaries.
3. **Grade:** A "Grader Node" checks if the retrieved data is enough. 
4. **Logic Branch:**
   - *IF ENOUGH:* Move to Generation.
   - *IF NOT ENOUGH:* Move to **Query Rewriter** (e.g., "Search for Q2 financial tables specifically") and repeat retrieval.
5. **Generate:** DeepSeek-R1 synthesizes the final answer with citations.

## 3. Advanced Features to Implement
- **Contextual Compression:** Shrink retrieved chunks so only relevant sentences are sent to the LLM (saves tokens).
- **Reranking:** Use a `Cross-Encoder` model to re-sort the top 10 results to find the absolute best 3.
- **Observability:** Integrated `LangSmith` to track every "thought" the agent has during the loop.

## 4. How to Evaluate Success
Use the **RAG Triad** metrics:
1. **Context Precision:** Was the retrieved information actually useful?
2. **Faithfulness:** Is the answer derived *only* from the retrieved docs?
3. **Answer Relevance:** Does it directly address the user's prompt?
