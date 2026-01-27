# app.py

import streamlit as st

from src.ocr_indexer import ocr_and_index_pdf

import os
import re
from groq import Groq
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# -----------------------------
# Config
# -----------------------------
from pathlib import Path



from pathlib import Path

from src import embeddings

BASE_DIR = Path(__file__).resolve().parent
print(BASE_DIR)
CHROMA_DIR = BASE_DIR / "chroma_db"
print(CHROMA_DIR)


EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

load_dotenv()




# -----------------------------
# 1. Load OCR-backed retriever
# -----------------------------
def load_retriever(k: int = 5):
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    vectordb = Chroma(
        persist_directory=CHROMA_DIR,
        collection_name="biomedical_rag",
        embedding_function=embeddings,
    )

    return vectordb.as_retriever(search_kwargs={"k": k})


# -----------------------------
# 2. Ask Groq for sentence-only answer
# -----------------------------
def ask_groq_sentences(question: str, context: str):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    prompt = f"""
You are a biomedical research assistant.

Answer the question ONLY using the context below.
Write SHORT, FACTUAL sentences.
DO NOT include citations.
DO NOT combine multiple facts in one sentence.

Context:
{context}

Question:
{question}

Answer:
"""

    completion = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_completion_tokens=512,
    )

    return completion.choices[0].message.content.strip()


# -----------------------------
# 3. Split answer into sentences
# -----------------------------
def split_sentences(text: str):
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


# -----------------------------
# 4. Attach inline citations
# -----------------------------
def attach_inline_citations(sentences, retrieved_docs):
    embedder = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    doc_texts = [doc.page_content for doc in retrieved_docs]
    doc_embeddings = embedder.embed_documents(doc_texts)

    cited_sentences = []

    for sentence in sentences:
        sent_embedding = embedder.embed_query(sentence)

        # cosine similarity (dot product because normalized)
        if not doc_embeddings:
            cited_sentences.append(f"{sentence} [No source found]")
            continue

        scores = [
            sum(a * b for a, b in zip(sent_embedding, doc_emb))
            for doc_emb in doc_embeddings
        ]

        if not scores:
            cited_sentences.append(f"{sentence} [No source found]")
            continue

        best_idx = scores.index(max(scores))

        best_doc = retrieved_docs[best_idx]

        citation = (
            f"[{best_doc.metadata.get('filename')}, "
            f"p.{best_doc.metadata.get('page_number')}]"
        )

        cited_sentences.append(f"{sentence} {citation}")

    return cited_sentences


# -----------------------------
# 5. Full INLINE-CITATION RAG
# -----------------------------
def run_rag(question: str, k: int = 5):
    retriever = load_retriever(k=k)
    docs = retriever.invoke(question)

    if not docs:
        return [
            "No relevant information was found in the indexed documents."
        ]

    context = "\n\n---\n\n".join(doc.page_content for doc in docs)

    raw_answer = ask_groq_sentences(question, context)
    sentences = split_sentences(raw_answer)

    final_answer = attach_inline_citations(sentences, docs)
    return final_answer


# -----------------------------
# 6. Test
# -----------------------------




from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Biomedical RAG Assistant",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 Biomedical Research Assistant")
st.caption("OCR-based RAG with inline citations (Groq-powered)")


# -----------------------------
# Sidebar: PDF Upload
# -----------------------------
st.sidebar.header("📄 Upload PubMed PDF")

uploaded_pdf = st.sidebar.file_uploader(
    "Upload a biomedical research PDF",
    type=["pdf"],
)

if uploaded_pdf:
    with st.sidebar.spinner("Running OCR and updating knowledge base..."):
        try:
            num_chunks = ocr_and_index_pdf(uploaded_pdf)
            st.sidebar.success(f"Indexed {num_chunks} new chunks")
        except Exception as e:
            st.sidebar.error(f"Failed to index PDF: {str(e)}")


# -----------------------------
# Session state
# -----------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -----------------------------
# User input
# -----------------------------
query = st.chat_input("Ask a biomedical research question...")

# -----------------------------
# Handle user query
# -----------------------------
if query:
    # Append user message
    st.session_state.chat_history.append(("user", query))

    with st.spinner("Searching literature and generating answer..."):
        answer_lines = run_rag(query, k=6)

    # Force fresh assistant response
    st.session_state.chat_history.append(
        ("assistant", list(answer_lines))
    )
if st.sidebar.button("🧹 Clear chat"):
    st.session_state.chat_history = []


# -----------------------------
# Display chat history
# -----------------------------
for role, content in st.session_state.chat_history:
    if role == "user":
        with st.chat_message("user"):
            st.markdown(content)

    elif role == "assistant":
        with st.chat_message("assistant"):
            for line in content:
                st.markdown(line)

            # Expandable sources
            with st.expander("Sources"):
                for line in content:
                    if "[" in line and "]" in line:
                        st.markdown(f"- {line.split('[')[-1].strip(']')}")
