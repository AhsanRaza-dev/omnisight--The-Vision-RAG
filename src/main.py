import streamlit as st
import os
import sys
import io
import time
import contextlib

# Fix for module import issues when running from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ingest import ingest
from src.graph import app as agent_app, DEFAULT_LLM_REPO
from src.sec_downloader import SECDownloader
from src import kb_manager
from src.tools import _get_vectorstore

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="OmniSight-RAG",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== STYLING ====================
st.markdown(
    """
    <style>
      /* Hide Streamlit chrome for a cleaner app feel */
      #MainMenu, footer {visibility: hidden;}

      .os-hero {
        background: linear-gradient(120deg, #7C5CFF22 0%, #161B26 60%);
        border: 1px solid #2a3142;
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1.2rem;
      }
      .os-hero h1 { margin: 0; font-size: 2.0rem; }
      .os-hero p  { margin: .25rem 0 0; color: #9aa3b2; font-size: 1.02rem; }

      .os-card {
        background: #161B26;
        border: 1px solid #2a3142;
        border-radius: 12px;
        padding: .8rem 1rem;
        margin-bottom: .6rem;
      }
      .os-badge {
        display: inline-block; padding: 2px 10px; border-radius: 999px;
        background: #7C5CFF22; color: #b8a6ff; font-size: .78rem;
        border: 1px solid #7C5CFF55; margin-right: 6px;
      }
      .os-src-meta { color: #8b93a3; font-size: .8rem; }
      .stChatMessage { border-radius: 12px; }
      div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==================== SESSION STATE ====================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"thread-{int(time.time())}"
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "last_eval" not in st.session_state:
    st.session_state.last_eval = None

STEP_LABELS = {
    "retrieve": "🔍 Retrieving relevant chunks",
    "grade_documents": "⚖️ Grading relevance",
    "transform_query": "✏️ Rewriting the query",
    "rerank": "🎯 Re-ranking with cross-encoder",
    "generate": "✨ Generating the answer",
}


# ==================== HELPERS ====================
def doc_to_source(d):
    """Turn a LangChain Document into a serialisable source dict."""
    md = getattr(d, "metadata", None) or {}
    raw = md.get("source") or md.get("file_path") or "unknown"
    return {
        "source": os.path.basename(str(raw)),
        "page": md.get("page_number"),
        "score": md.get("rerank_score"),
        "is_image": bool(md.get("is_image_summary") or md.get("type") == "image_summary"),
        "snippet": (getattr(d, "page_content", "") or "")[:600],
    }


def render_sources(sources):
    if not sources:
        return
    with st.expander(f"📎 Sources ({len(sources)})", expanded=False):
        for i, s in enumerate(sources, 1):
            bits = [f"**{i}. {s['source']}**"]
            if s.get("page") is not None:
                bits.append(f"p.{s['page']}")
            if s.get("is_image"):
                bits.append("🖼️ image/chart")
            if s.get("score") is not None:
                bits.append(f"score {s['score']}")
            st.markdown(
                f"{bits[0]} &nbsp; <span class='os-src-meta'>{' · '.join(bits[1:])}</span>",
                unsafe_allow_html=True,
            )
            st.caption(s["snippet"] + ("…" if len(s["snippet"]) >= 600 else ""))


def stream_text(text):
    """Word-by-word generator for a lightweight typewriter effect."""
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.006)


def run_ingest_capturing(file_path):
    """Run ingest(), surface logs in the UI, and return its stats dict (or None)."""
    buf = io.StringIO()
    stats = None
    try:
        with contextlib.redirect_stdout(buf):
            stats = ingest(file_path)
        st.code(buf.getvalue(), language="text")
    except Exception as e:
        st.error(f"❌ Error during ingestion: {e}")
        st.code(buf.getvalue(), language="text")
    finally:
        # New data on disk -> drop the cached retriever so queries see it.
        try:
            _get_vectorstore.cache_clear()
        except Exception:
            pass
    return stats


# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("## 👁️ OmniSight-RAG")
    st.caption("Agentic Multimodal RAG")

    if st.button("🆕 New chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = f"thread-{int(time.time())}"
        st.session_state.last_eval = None
        st.rerun()

    st.divider()

    # ---- Knowledge base ----
    st.markdown("### 📚 Knowledge base")
    stats = kb_manager.get_stats()
    c1, c2 = st.columns(2)
    c1.metric("Chunks", f"{stats['total_chunks']:,}")
    c2.metric("Documents", stats["num_sources"])

    source_names = [s["source"] for s in stats["sources"]]
    if stats["sources"]:
        with st.expander("Manage documents", expanded=False):
            for s in stats["sources"]:
                col_a, col_b = st.columns([4, 1])
                col_a.write(f"📄 {s['source']}  \n`{s['chunks']:,} chunks`")
                if col_b.button("🗑️", key=f"del_{s['source']}", help="Delete this document"):
                    removed = kb_manager.delete_source(s["source"])
                    try:
                        _get_vectorstore.cache_clear()
                    except Exception:
                        pass
                    st.toast(f"Removed {removed} chunks from {s['source']}")
                    st.rerun()

        confirm = st.checkbox("Confirm full reset", key="confirm_reset")
        if st.button("🧨 Reset entire KB", disabled=not confirm, use_container_width=True):
            if kb_manager.reset_kb():
                try:
                    _get_vectorstore.cache_clear()
                except Exception:
                    pass
                st.toast("Knowledge base cleared")
                st.rerun()
    else:
        st.info("No documents yet. Add some in the **Add Documents** tab.")

    st.divider()

    # ---- Retrieval settings ----
    st.markdown("### ⚙️ Retrieval")
    top_k = st.slider("Chunks to retrieve (k)", 2, 15, 5)
    use_hybrid = st.toggle("Hybrid search (BM25 + vector)", value=False,
                           help="Better recall on exact figures/terms; slower on large stores.")
    use_rerank = st.toggle("Cross-encoder re-ranking", value=True,
                           help="Re-orders results for higher precision before answering.")
    rerank_top_n = st.slider("Keep after re-rank", 2, 10, 5, disabled=not use_rerank)

    scope = st.selectbox(
        "Scope to a document",
        options=["All documents"] + source_names,
        help="Restrict retrieval to a single source.",
    )
    metadata_filter = None if scope == "All documents" else {"source": scope}

    st.divider()

    # ---- Models ----
    with st.expander("🧠 Models", expanded=False):
        llm_repo = st.text_input("Reasoning LLM (HF repo)",
                                 value=os.getenv("OMNISIGHT_LLM_REPO", DEFAULT_LLM_REPO))
        os.environ["OMNISIGHT_LLM_REPO"] = llm_repo
        vlm_repo = st.text_input("Vision model (HF repo)",
                                 value=os.getenv("OMNISIGHT_VLM_MODEL",
                                                 "Salesforce/blip-image-captioning-large"))
        os.environ["OMNISIGHT_VLM_MODEL"] = vlm_repo

    token_ok = bool(os.getenv("HUGGINGFACEHUB_API_TOKEN"))
    st.caption(("🟢 HF API token detected" if token_ok
                else "🔴 No HUGGINGFACEHUB_API_TOKEN in environment"))


# ==================== HERO ====================
st.markdown(
    """
    <div class="os-hero">
      <h1>👁️ OmniSight-RAG</h1>
      <p>Agentic, multimodal retrieval over technical documents & SEC filings — with
         self-correction, re-ranking, and cited answers.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_chat, tab_docs, tab_eval = st.tabs(["💬 Chat", "📥 Add Documents", "📈 Evaluate"])


# ==================== TAB: ADD DOCUMENTS ====================
with tab_docs:
    sub_pdf, sub_sec = st.tabs(["📄 Upload PDF", "📊 SEC Filings"])

    with sub_pdf:
        st.subheader("Upload a custom document")
        uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"], key="pdf_uploader")
        if uploaded_file:
            os.makedirs("data", exist_ok=True)
            file_path = os.path.join("data", uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.success(f"✅ File saved: {uploaded_file.name}")

            if st.button("Ingest document", key="ingest_pdf", type="primary"):
                with st.status("Ingesting document...", expanded=True):
                    s = run_ingest_capturing(file_path)
                if s:
                    st.success(f"✅ Ingested **{s['source']}** — "
                               f"{s['chunks']:,} chunks ({s['image_chunks']} from images).")
                    st.rerun()

    with sub_sec:
        st.subheader("Download SEC filings")
        st.caption("Automatically download and ingest SEC financial reports from EDGAR.")

        col1, col2, col3 = st.columns(3)
        with col1:
            ticker = st.text_input("Ticker", placeholder="NVDA, TSLA, AAPL",
                                   key="ticker_input").upper()
        with col2:
            filing_type = st.selectbox("Filing type", ["10-K", "10-Q", "8-K", "20-F"],
                                       key="filing_type")
        with col3:
            num_filings = st.slider("How many", 1, 5, 1, key="num_filings")

        with st.expander("⚙️ SEC API identity (required by EDGAR)"):
            email = st.text_input("Email address", value=os.getenv("SEC_EMAIL", ""),
                                  placeholder="you@example.com", key="sec_email")
            company_name = st.text_input("Name / company", value="Individual Researcher",
                                         key="sec_company")

        if st.button("🚀 Download & Ingest", type="primary",
                     disabled=not (ticker and email), key="download_ingest"):
            with st.status(f"Processing {ticker} {filing_type}...", expanded=True) as status:
                try:
                    downloader = SECDownloader(company_name=company_name, email=email)
                    st.write(f"📥 Downloading {num_filings} {filing_type} filing(s) for {ticker}...")
                    file_paths = downloader.download_filing(
                        ticker=ticker, filing_type=filing_type, limit=num_filings,
                        progress_callback=lambda m: st.write(m),
                    )
                    st.write(f"✅ Downloaded {len(file_paths)} filing(s). Ingesting...")
                    for idx, fp in enumerate(file_paths, 1):
                        st.write(f"📄 Ingesting filing {idx}/{len(file_paths)}...")
                        run_ingest_capturing(fp)
                    status.update(label=f"✅ {ticker} {filing_type} ready", state="complete")
                    st.success(f"🎉 Downloaded & ingested {len(file_paths)} {filing_type} "
                               f"filing(s) for {ticker}. Ask away in the Chat tab.")
                    st.rerun()
                except ValueError as e:
                    st.error(f"❌ {e}")
                    st.info("💡 Check the ticker symbol and that filings exist for it.")
                except Exception as e:
                    st.error(f"❌ {e}")
                    st.info("💡 Try again or check your internet connection.")
        elif ticker and not email:
            st.warning("Enter an email under **SEC API identity** — EDGAR requires it.")


# ==================== TAB: EVALUATE ====================
with tab_eval:
    st.subheader("📈 Answer quality (RAGAS)")
    st.caption("Score the most recent answer on faithfulness (is it grounded in the sources?) "
               "and answer relevancy (does it address the question?).")

    last = st.session_state.last_eval
    if not last:
        st.info("Ask a question in the Chat tab first, then come back to evaluate it.")
    else:
        st.markdown(f"**Question:** {last['question']}")
        st.markdown(f"**Answer:** {last['answer']}")
        st.caption(f"{len(last['contexts'])} source chunk(s) used.")
        if st.button("Run RAGAS evaluation", type="primary"):
            with st.spinner("Scoring with RAGAS (this calls the LLM a few times)..."):
                from src.evaluation import evaluate_answer
                result = evaluate_answer(last["question"], last["answer"], last["contexts"])
            if "error" in result:
                st.warning(f"Could not evaluate: {result['error']}")
            else:
                cols = st.columns(len(result))
                for col, (metric, val) in zip(cols, result.items()):
                    col.metric(metric.replace("_", " ").title(), val)


# ==================== TAB: CHAT ====================
with tab_chat:
    # Empty state with clickable example prompts.
    if not st.session_state.messages and not st.session_state.pending_prompt:
        st.markdown("#### 👋 Ask a question about your ingested documents")
        examples = [
            "What were the main risk factors in the latest 10-K?",
            "Summarize the company's revenue trends.",
            "Compare R&D spending across the filings.",
            "What does the latest filing say about competition?",
        ]
        cols = st.columns(2)
        for i, ex in enumerate(examples):
            if cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
                st.session_state.pending_prompt = ex
                st.rerun()

    # Replay history.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))

    typed = st.chat_input("Ask a question about your documents...")
    prompt = typed or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            # Build short rolling history for follow-up context.
            history_turns = st.session_state.messages[-6:-1]
            chat_history = "\n".join(
                f"{m['role'].capitalize()}: {m['content']}" for m in history_turns
            )

            inputs = {
                "question": prompt,
                "original_question": prompt,
                "chat_history": chat_history,
                "k": top_k,
                "metadata_filter": metadata_filter,
                "use_hybrid": use_hybrid,
                "use_rerank": use_rerank,
                "rerank_top_n": rerank_top_n,
                "attempts": 0,
            }
            config = {"configurable": {"thread_id": st.session_state.thread_id}}

            final_answer = None
            source_docs = []
            try:
                with st.status("Thinking...", expanded=True) as status:
                    for output in agent_app.stream(inputs, config=config):
                        for node, value in output.items():
                            status.write(STEP_LABELS.get(node, f"• {node}"))
                            if isinstance(value, dict):
                                # Membership check (not truthiness) so the final
                                # node's actual document set wins, even if empty.
                                if "documents" in value:
                                    source_docs = value["documents"]
                                if "generation" in value:
                                    final_answer = value["generation"]
                    status.update(label="✅ Done", state="complete")

                if final_answer:
                    st.write_stream(stream_text(final_answer))
                    sources = [doc_to_source(d) for d in source_docs]
                    render_sources(sources)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": final_answer,
                        "sources": sources,
                    })
                    st.session_state.last_eval = {
                        "question": prompt,
                        "answer": final_answer,
                        "contexts": [s["snippet"] for s in sources],
                    }
                else:
                    st.error("The agent could not generate an answer.")
            except Exception as e:
                st.error(f"An error occurred: {e}")
