import os
from typing import TypedDict, Annotated
import operator

from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

# =========================
# STATE
# =========================
class GraphState(TypedDict):
    question: str
    context: Annotated[list[str], operator.add]
    answer: str


# =========================
# BUILD RETRIEVER
# =========================
def build_retriever(pdf_paths):
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)

    docs = []
    for path in pdf_paths:
        loader = PyPDFLoader(path)
        docs.extend(loader.load())   # flatten

    chunks = splitter.split_documents(docs)

    vectorstore = Chroma.from_documents(
        chunks,
        OpenAIEmbeddings(),
        
    )

    return vectorstore.as_retriever()


# =========================
# PROMPT
# =========================
SYSTEM_PROMPT = """You are a document assistant.

Rules:
1. Answer ONLY from context
2. If answer not found, say: "I don't have enough information in the document to answer this."
3. Do NOT hallucinate

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}")
])

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# =========================
# GRAPH BUILDER
# =========================
def build_graph(retriever):

    def retrieve_node(state: GraphState):
        docs = retriever.invoke(state["question"])
        context = [doc.page_content for doc in docs]
        return {"context": context}

    def generate_node(state: GraphState):
        context = "\n\n".join(state["context"])
        question = state["question"]

        response = llm.invoke(
            prompt.format_messages(context=context, question=question)
        )

        return {"answer": response.content}

    builder = StateGraph(GraphState)

    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    return builder.compile()