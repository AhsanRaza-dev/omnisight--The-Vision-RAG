from typing import TypedDict, List, Dict, Any
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv

from src.tools import get_retriever

load_dotenv()

# Configuration
HF_LLM_REPO = "HuggingFaceH4/zephyr-7b-beta"
# Alternative: "mistralai/Mistral-7B-Instruct-v0.3" if accessible

def get_llm():
    """
    Returns the Hugging Face LLM.
    """
    # Use HuggingFaceEndpoint for inference API
    llm = HuggingFaceEndpoint(
        repo_id=HF_LLM_REPO,
        task="text-generation",
        max_new_tokens=512,
        do_sample=False,
        temperature=0.01,
        repetition_penalty=1.1,
    )
    # Wrap in ChatHuggingFace for chat prompt formatting
    return ChatHuggingFace(llm=llm)

# --- State Definition ---
class AgentState(TypedDict):
    question: str
    documents: List[Document]
    generation: str
    steps: List[str]

# --- Nodes ---

def retrieve(state: AgentState):
    """
    Retrieve documents based on the question.
    """
    print("---RETRIEVE---")
    question = state["question"]
    retriever = get_retriever()
    documents = retriever.invoke(question)
    return {"documents": documents, "steps": ["retrieve"]}

def grade_documents(state: AgentState):
    """
    Determines whether the retrieved documents are relevant to the question.
    """
    print("---CHECK RELEVANCE---")
    question = state["question"]
    documents = state["documents"]
    
    llm = get_llm()
    
    # Prompt adapted for open models which might be chatty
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
            grade = score.lower()
            if "yes" in grade:
                print("---GRADE: DOCUMENT RELEVANT---")
                filtered_docs.append(d)
            else:
                print("---GRADE: DOCUMENT NOT RELEVANT---")
        except:
             # If grading fails, assume relevant to be safe
             filtered_docs.append(d)
            
    return {"documents": filtered_docs, "steps": ["grade_documents"]}

def transform_query(state: AgentState):
    """
    Transform the query to produce a better question.
    """
    print("---TRANSFORM QUERY---")
    question = state["question"]
    documents = state["documents"]
    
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
    
    return {"question": better_question, "steps": ["transform_query"]}

def generate(state: AgentState):
    """
    Generate answer using the vector store documents.
    """
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]
    
    llm = get_llm()
    
    # Format documents
    context = "\n\n".join([d.page_content for d in documents])
    
    prompt = PromptTemplate(
        template="""<|system|>
        You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
        </s>
        <|user|>
        Question: {question} 
        Context: {context} 
        </s>
        <|assistant|>
        Answer:""",
        input_variables=["question", "context"],
    )
    
    chain = prompt | llm | StrOutputParser()
    generation = chain.invoke({"context": context, "question": question})
    return {"generation": generation, "steps": ["generate"]}

# --- Conditional Edges ---

def decide_to_generate(state: AgentState):
    """
    Determines whether to generate an answer, or re-generate a question.
    """
    print("---ASSESS GRADED DOCUMENTS---")
    documents = state["documents"]
    
    if not documents:
        # All documents were filtered out
        print("---DECISION: TRANSFORM QUERY---")
        return "transform_query"
    else:
        # We have relevant documents, so generate answer
        print("---DECISION: GENERATE---")
        return "generate"

# --- Graph Construction ---

workflow = StateGraph(AgentState)

# Define the nodes
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("generate", generate)
workflow.add_node("transform_query", transform_query)

# Build graph
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "transform_query": "transform_query",
        "generate": "generate",
    },
)
workflow.add_edge("transform_query", "retrieve")
workflow.add_edge("generate", END)

# Compile
app = workflow.compile()
