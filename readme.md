# 👁️ OmniSight-RAG

### *An Agentic, Multimodal RAG System for Technical & Financial Documents*

Standard RAG pipelines are "blind" — they drop the charts, tables, and figures
that carry much of the signal in technical and financial documents. **OmniSight-RAG**
summarizes visual elements with a vision model, stores them alongside text in a
vector database, and answers questions through a **self-correcting LangGraph agent**
that retrieves, grades, re-ranks, optionally rewrites the query, and generates a
**cited** answer.

---

## ✨ Features

- **Agentic, self-correcting loop** (LangGraph): `retrieve → grade → re-rank → generate`,
  with automatic **query rewriting** when retrieved context is weak (capped to avoid loops).
- **Cited answers** — every response shows the source chunks it used (document, page/chunk,
  re-rank score, image-summary flag).
- **Conversation memory** — multi-turn follow-ups via a LangGraph `MemorySaver` checkpointer.
- **Cross-encoder re-ranking** — precision boost over raw vector similarity.
- **Hybrid search** — optional BM25 + dense vector ensemble for exact figures/terms.
- **Scope filtering** — restrict retrieval to a single ingested document.
- **Multimodal ingestion** — PDFs are partitioned with `unstructured`; images/tables are
  summarized by a vision model and indexed as searchable text.
- **SEC EDGAR integration** — enter a ticker (e.g. `NVDA`, `TSLA`) and auto-download +
  ingest 10-K / 10-Q / 8-K / 20-F filings.
- **In-app evaluation** — score the last answer with **RAGAS** (faithfulness, answer relevancy).
- **Knowledge-base manager** — see chunk/document counts, delete a single source, or reset.
- **Polished Streamlit UI** — themed sidebar controls, streaming answers, example prompts,
  and chat export.

---

## 🛠️ Tech Stack (as implemented)

| Layer | Technology |
| :--- | :--- |
| **UI** | Streamlit |
| **Orchestration** | LangGraph (state machine with cycles) |
| **Reasoning LLM** | `HuggingFaceH4/zephyr-7b-beta` via HF Inference *(configurable)* |
| **Vision model** | `Salesforce/blip-image-captioning-large` *(configurable)* |
| **Embeddings** | `BAAI/bge-m3` — run **locally** via `sentence-transformers` |
| **Re-ranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **Vector store** | ChromaDB (persistent, cosine) |
| **PDF parsing** | `unstructured[pdf]` |
| **Evaluation** | RAGAS |
| **Filings** | `sec-edgar-downloader` |

> Models marked *configurable* can be swapped from the sidebar or via environment
> variables (`OMNISIGHT_LLM_REPO`, `OMNISIGHT_VLM_MODEL`) — e.g. point the vision
> model at a stronger hosted VLM without code changes.

---

## 📁 Project Structure

```text
├── .streamlit/
│   └── config.toml            # Brand theme + server config
├── src/
│   ├── main.py                # Streamlit UI (Chat / Add Documents / Evaluate + sidebar)
│   ├── graph.py               # LangGraph agent (retrieve/grade/rerank/rewrite/generate + memory)
│   ├── ingest.py              # PDF & text ingestion + vision summarization
│   ├── tools.py               # Retriever: top-k, metadata filter, hybrid BM25+vector
│   ├── reranker.py            # Cross-encoder re-ranking
│   ├── kb_manager.py          # Knowledge-base stats / delete / reset
│   ├── evaluation.py          # RAGAS faithfulness + answer relevancy
│   ├── local_embeddings.py    # Local bge-m3 embeddings (sentence-transformers)
│   ├── embeddings.py          # Alternative HF Inference API embeddings (batched/retry)
│   └── sec_downloader.py      # SEC EDGAR download wrapper
├── sec-edgar-filings/         # Downloaded filings (auto-generated)
├── chroma_db/                 # Vector store (auto-generated, git-ignored)
├── data/                      # Uploaded documents (git-ignored)
├── requirements.txt
└── .env                       # API keys (git-ignored)
```

---

## 🚀 Quick Start

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set environment variables** — create a `.env` file:
   ```
   HUGGINGFACEHUB_API_TOKEN=your_hf_token_here
   # optional model overrides:
   # OMNISIGHT_LLM_REPO=HuggingFaceH4/zephyr-7b-beta
   # OMNISIGHT_VLM_MODEL=Salesforce/blip-image-captioning-large
   ```

3. **Run the app**
   ```bash
   streamlit run src/main.py
   ```

4. **Add data** (in the **📥 Add Documents** tab):
   - **SEC Filings** — enter a ticker + your email (required by EDGAR) → *Download & Ingest*.
   - **Upload PDF** — drop a PDF and ingest it.

5. **Ask questions** in the **💬 Chat** tab. Use the sidebar to tune top-k, re-ranking,
   hybrid search, and document scope.

> First run downloads the local embedding + cross-encoder models (a few hundred MB).
> Answering requires a valid `HUGGINGFACEHUB_API_TOKEN` (the sidebar shows 🟢/🔴).

---

## 🧠 How the Agent Works

```
question ─▶ retrieve ─▶ grade ──┬─(relevant)─▶ [re-rank] ─▶ generate ─▶ cited answer
                                 └─(weak, < max retries)─▶ rewrite query ─▶ retrieve …
```

- **Retrieve** — pulls top-k chunks (text + image summaries), with optional metadata
  filter and hybrid BM25+vector search.
- **Grade** — an LLM judges each chunk's relevance and filters out the noise.
- **Re-rank** *(optional)* — a cross-encoder re-orders survivors for precision.
- **Rewrite** — if nothing relevant is left, the query is reformulated and retried
  (bounded by `MAX_QUERY_REWRITES`).
- **Generate** — produces a concise, context-grounded answer, with chat history for
  follow-ups.

---

## 📈 Evaluation

The **📈 Evaluate** tab scores the most recent answer with RAGAS:
- **Faithfulness** — is the answer grounded only in the retrieved sources?
- **Answer Relevancy** — does it actually address the question?

---

## ⚠️ Notes & Caveats

- **PDF upload** ingestion needs the `unstructured` PDF extras:
  ```bash
  pip install "unstructured[pdf]" unstructured_inference
  ```
  Text-based filings (SEC `.txt`) ingest without them — the app, chat, and SEC flow
  run fine even if these extras are missing.
- BLIP image captioning is lightweight; for serious chart/table understanding,
  point `OMNISIGHT_VLM_MODEL` at a stronger hosted VLM.

---

## 🗺️ Roadmap

- Visual citations (show the actual chart/image crop used).
- Pluggable LLM/VLM providers beyond HuggingFace.
- Contextual compression and LangSmith observability.
- Persisted conversation threads across sessions.
