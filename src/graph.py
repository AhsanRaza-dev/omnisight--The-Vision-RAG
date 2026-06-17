import os
from typing import TypedDict, List, Optional, Dict
from functools import lru_cache

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv

from src.tools import get_retriever
from src.reranker import rerank

load_dotenv()

# Default reasoning model. Overridable from the UI via the OMNISIGHT_LLM_REPO env var.
DEFAULT_LLM_REPO = "HuggingFaceH4/zephyr-7b-beta"
# Cap on query-rewrite cycles so a perpetually-irrelevant corpus can't loop forever.
MAX_QUERY_REWRITES = 2


@lru_cache(maxsize=4)
def _build_llm(repo_id: str, max_new_tokens: int, temperature: float):
    llm = HuggingFaceEndpoint(
        repo_id=repo_id,
        task="text-generation",
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0,
        temperature=max(temperature, 0.01),
        repetition_penalty=1.1,
    )
    return ChatHuggingFace(llm=llm)


def get_llm(max_new_tokens: int = 512, temperature: float = 0.01):
    """Return the (cached) HuggingFace chat model. Repo is read from env so the UI can switch it."""
    repo_id = os.getenv("OMNISIGHT_LLM_REPO", DEFAULT_LLM_REPO)
    return _build_llm(repo_id, max_new_tokens, temperature)


# --- State Definition ---
class AgentState(TypedDict, total=False):
    question: str
    original_question: str
    documents: List[Document]
    generation: str
    steps: List[str]
    chat_history: str
    # Runtime knobs supplied by the UI
    k: int
    metadata_filter: Optional[Dict]
    use_hybrid: bool
    use_rerank: bool
    rerank_top_n: int
    attempts: int


# --- Nodes ---

def retrieve(state: AgentState):
    """Retrieve documents based on the question, honouring the UI's retrieval settings."""
    print("---RETRIEVE---")
    question = state["question"]
    retriever = get_retriever(
        k=state.get("k", 5),
        metadata_filter=state.get("metadata_filter"),
        hybrid=state.get("use_hybrid", False),
    )
    documents = retriever.invoke(question)
    return {
        "documents": documents,
        "original_question": state.get("original_question", question),
        "steps": ["retrieve"],
    }


def grade_documents(state: AgentState):
    """Determine which retrieved documents are relevant to the question."""
    print("---CHECK RELEVANCE---")
    question = state["question"]
    documents = state["documents"]
    llm = get_llm()

    prompt = PromptTemplate(
        template="""<|system|>
        You are a grader assessing relevance of a retrieved document to a user question.
        If the document contains keyword(s) or semantic meaning related to the user question, grade it as relevant.
        Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question.
        Output ONLY 'yes' or 'no'.
        </s>
        <|user|>
        Here is the retrieved document: \n\n {context} \n\n
        Here is the user question: {question} \n
        </s>
        <|assistant|>
        """,
        input_variables=["context", "question"],
    )
    chain = prompt | llm | StrOutputParser()

    filtered_docs = []
    for d in documents:
        try:
            score = chain.invoke({"question": question, "context": d.page_content})
            if "yes" in score.lower():
                print("---GRADE: DOCUMENT RELEVANT---")
                filtered_docs.append(d)
            else:
                print("---GRADE: DOCUMENT NOT RELEVANT---")
        except Exception:
            # If grading fails, keep the document to be safe.
            filtered_docs.append(d)

    return {"documents": filtered_docs, "steps": ["grade_documents"]}


def rerank_documents(state: AgentState):
    """Re-rank the surviving documents with a cross-encoder and keep the best."""
    print("---RERANK---")
    documents = state["documents"]
    ranked = rerank(
        query=state.get("original_question", state["question"]),
        documents=documents,
        top_n=state.get("rerank_top_n", 5),
    )
    return {"documents": ranked, "steps": ["rerank"]}


def transform_query(state: AgentState):
    """Rewrite the query to improve retrieval, tracking how many times we've tried."""
    print("---TRANSFORM QUERY---")
    question = state["question"]
    attempts = state.get("attempts", 0) + 1
    llm = get_llm()

    prompt = PromptTemplate(
        template="""<|system|>
        You are generating questions that is well optimized for retrieval.
        Look at the input and try to reason about the underlying semantic intent / meaning.
        </s>
        <|user|>
        Here is the initial question:
        {question}
        Formulate an improved question. Output ONLY the improved question.
        </s>
        <|assistant|>
        """,
        input_variables=["question"],
    )
    chain = prompt | llm | StrOutputParser()
    better_question = chain.invoke({"question": question})

    return {"question": better_question, "attempts": attempts, "steps": ["transform_query"]}


def generate(state: AgentState):
    """Generate the final answer from the retrieved documents (with optional chat history)."""
    print("---GENERATE---")
    question = state.get("original_question", state["question"])
    documents = state["documents"]
    history = state.get("chat_history", "")
    llm = get_llm()

    if not documents:
        msg = (
            "I couldn't find anything relevant in the ingested documents to answer that. "
            "Try rephrasing, or ingest a document that covers this topic."
        )
        return {"generation": msg, "documents": [], "steps": ["generate"]}

    context = "\n\n".join([d.page_content for d in documents])
    history_block = f"\nPrevious conversation:\n{history}\n" if history else ""

    prompt = PromptTemplate(
        template="""<|system|>
        You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Keep the answer concise and grounded in the context.
        </s>
        <|user|>
        {history}
        Question: {question}
        Context: {context}
        </s>
        <|assistant|>
        Answer:""",
        input_variables=["question", "context", "history"],
    )
    chain = prompt | llm | StrOutputParser()
    generation = chain.invoke({"context": context, "question": question, "history": history_block})
    return {"generation": generation, "documents": documents, "steps": ["generate"]}


# --- Conditional Edges ---

def after_grade(state: AgentState):
    """Decide where to go after grading: rewrite, re-rank, or generate."""
    print("---ASSESS GRADED DOCUMENTS---")
    documents = state["documents"]
    attempts = state.get("attempts", 0)

    if not documents and attempts < MAX_QUERY_REWRITES:
        print("---DECISION: TRANSFORM QUERY---")
        return "transform_query"
    if state.get("use_rerank", False) and documents:
        print("---DECISION: RERANK---")
        return "rerank"
    print("---DECISION: GENERATE---")
    return "generate"


# --- Graph Construction ---

workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("rerank", rerank_documents)
workflow.add_node("generate", generate)
workflow.add_node("transform_query", transform_query)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    after_grade,
    {
        "transform_query": "transform_query",
        "rerank": "rerank",
        "generate": "generate",
    },
)
workflow.add_edge("transform_query", "retrieve")
workflow.add_edge("rerank", "generate")
workflow.add_edge("generate", END)

# Compile with a checkpointer so multi-turn threads are persisted in memory.
app = workflow.compile(checkpointer=MemorySaver())
