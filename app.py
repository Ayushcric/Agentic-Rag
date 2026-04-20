import streamlit as st
import tempfile
import os

from rag import build_retriever, build_graph

st.set_page_config(page_title="📄 RAG Assistant", layout="wide")

st.title("📄 PDF RAG Assistant")

# =========================
# SESSION STATE
# =========================
if "graph" not in st.session_state:
    st.session_state.graph = None

# =========================
# FILE UPLOAD
# =========================
st.sidebar.header("Upload PDFs")
uploaded_files = st.sidebar.file_uploader(
    "Upload one or more PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

if st.sidebar.button("🚀 Process PDFs"):
    if uploaded_files:
        temp_paths = []

        for file in uploaded_files:
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            temp_file.write(file.getvalue())   # ✅ FIX
            temp_file.close()                  # ✅ IMPORTANT
            temp_paths.append(temp_file.name)

        with st.spinner("Indexing PDFs..."):
            retriever = build_retriever(temp_paths)
            graph = build_graph(retriever)

            st.session_state.graph = graph

        st.sidebar.success("✅ PDFs processed successfully!")
    else:
        st.sidebar.warning("⚠️ Please upload PDFs first")

# =========================
# QUESTION INPUT
# =========================
st.subheader("Ask a Question")

question = st.text_input("Enter your question:")

if st.button("🔍 Ask"):
    if st.session_state.graph is None:
        st.warning("⚠️ Please upload and process PDFs first")
    elif question:
        with st.spinner("Thinking..."):
            result = st.session_state.graph.invoke({
                "question": question
            })

        st.success("Answer:")
        st.write(result["answer"])