import streamlit as st
import os
import shutil
import sys

# Fix for module import issues when running from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ingest import ingest
from src.graph import app as agent_app
from src.sec_downloader import SECDownloader

# Page Config
st.set_page_config(page_title="OmniSight-RAG", page_icon="👁️", layout="wide")

st.title("👁️ OmniSight-RAG")
st.markdown("### *Agentic Multimodal RAG for Technical Documents*")

# Create tabs for different input methods
tab1, tab2 = st.tabs(["📄 Upload PDF", "📊 SEC Filings"])

# ==================== TAB 1: Upload PDF ====================
with tab1:
    st.header("Upload Custom Document")
    st.markdown("Upload any PDF document for analysis")
    
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"], key="pdf_uploader")
    
    if uploaded_file:
        file_path = os.path.join("data", uploaded_file.name)
        
        # Save file
        if not os.path.exists("data"):
            os.makedirs("data")
            
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        st.success(f"✅ File saved: {uploaded_file.name}")
        
        if st.button("Ingest Document", key="ingest_pdf"):
            import io
            import contextlib
            
            with st.status("Ingesting document...", expanded=True) as status:
                st.write("Starting ingestion process...")
                
                # Capture stdout to show in the UI
                f = io.StringIO()
                try:
                    with contextlib.redirect_stdout(f):
                        # Run ingestion
                        ingest(file_path)
                    
                    # Show logs
                    output = f.getvalue()
                    st.code(output, language="text")
                    
                    if "Ingestion complete" in output:
                        st.success("✅ Ingestion Complete!")
                    else:
                        st.warning("⚠️ Ingestion finished but might be incomplete. Check logs above.")
                        
                except Exception as e:
                    st.error(f"❌ Error during ingestion: {e}")
                    # Show any partial logs
                    st.code(f.getvalue(), language="text")

# ==================== TAB 2: SEC Filings ====================
with tab2:
    st.header("Download SEC Filings")
    st.markdown("Automatically download and ingest SEC financial reports")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        ticker = st.text_input(
            "Ticker Symbol",
            placeholder="e.g., NVDA, TSLA, AAPL",
            help="Enter the stock ticker symbol",
            key="ticker_input"
        ).upper()
    
    with col2:
        filing_type = st.selectbox(
            "Filing Type",
            options=["10-K", "10-Q", "8-K", "20-F"],
            help="10-K: Annual Report | 10-Q: Quarterly Report | 8-K: Current Report",
            key="filing_type"
        )
    
    with col3:
        num_filings = st.slider(
            "Number of Reports",
            min_value=1,
            max_value=5,
            value=1,
            help="How many recent filings to download",
            key="num_filings"
        )
    
    # Email configuration (stored in session state)
    with st.expander("⚙️ Configuration (Optional)"):
        email = st.text_input(
            "Email Address",
            value="ahsanaj695@gmail.com",
            help="Required by SEC for API access",
            key="sec_email"
        )
        company_name = st.text_input(
            "Company/Individual Name",
            value="Individual Researcher",
            help="Your name or company name",
            key="sec_company"
        )
    
    # Download and Ingest button
    if st.button("🚀 Download & Ingest", type="primary", disabled=not ticker, key="download_ingest"):
        if not ticker:
            st.error("❌ Please enter a ticker symbol")
        else:
            with st.status(f"Processing {ticker} {filing_type} filings...", expanded=True) as status:
                try:
                    # Initialize downloader
                    downloader = SECDownloader(company_name=company_name, email=email)
                    
                    # Progress tracking
                    progress_messages = []
                    
                    def update_progress(msg: str):
                        progress_messages.append(msg)
                        st.write(msg)
                    
                    # Download filings
                    st.write(f"📥 Downloading {num_filings} {filing_type} filing(s) for {ticker}...")
                    file_paths = downloader.download_filing(
                        ticker=ticker,
                        filing_type=filing_type,
                        limit=num_filings,
                        progress_callback=update_progress
                    )
                    
                    st.write(f"✅ Downloaded {len(file_paths)} filing(s)")
                    
                    # Ingest each filing
                    st.write("🔄 Starting ingestion pipeline...")
                    
                    import io
                    import contextlib
                    
                    for idx, file_path in enumerate(file_paths, 1):
                        st.write(f"📄 Ingesting filing {idx}/{len(file_paths)}...")
                        
                        # Capture ingestion logs
                        f = io.StringIO()
                        try:
                            with contextlib.redirect_stdout(f):
                                ingest(file_path)
                            
                            output = f.getvalue()
                            if "Ingestion complete" in output:
                                st.write(f"✅ Filing {idx} ingested successfully")
                            else:
                                st.write(f"⚠️ Filing {idx} ingestion may be incomplete")
                        except Exception as e:
                            st.error(f"❌ Error ingesting filing {idx}: {e}")
                    
                    status.update(label=f"✅ Completed! {ticker} filings ready for analysis", state="complete")
                    
                    st.success(f"""
                    🎉 **Success!** 
                    - Downloaded: {len(file_paths)} {filing_type} filing(s)
                    - Ticker: {ticker}
                    - You can now query this data in the chat below
                    """)
                    
                except ValueError as e:
                    st.error(f"❌ {str(e)}")
                    st.info("💡 Tip: Make sure the ticker symbol is correct and the company has filed reports with the SEC")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
                    st.info("💡 Try again or check your internet connection")

# ==================== CHAT INTERFACE (Shared) ====================
st.markdown("---")
st.header("💬 Ask Questions")

# Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your documents..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Agent Response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # Run the agent
        inputs = {"question": prompt}
        
        try:
            # Run the graph
            status_placeholder = st.empty()
            with status_placeholder.status("Thinking...", expanded=False) as s:
                final_output = None
                for output in agent_app.stream(inputs):
                    for key, value in output.items():
                        s.write(f"Finished step: {key}")
                        if "generation" in value:
                             final_output = value["generation"]
            
            if final_output:
                full_response = final_output
                message_placeholder.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            else:
                st.error("Agent could not generate an answer (likely due to no relevant info found).")

        except Exception as e:
            st.error(f"An error occurred: {e}")

