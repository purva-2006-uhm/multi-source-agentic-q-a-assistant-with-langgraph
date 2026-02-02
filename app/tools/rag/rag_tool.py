# app/tools/rag_tool.py

# =========================
# Imports
# =========================
from pathlib import Path
import tempfile
from typing import List

import pytesseract
from pdf2image import convert_from_path
from unstructured.partition.pdf import partition_pdf
import logging
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from app.observability.logger import get_logger

# =========================
# Config
# =========================
BASE_DIR = Path(__file__).resolve().parents[3]
PDF_DIR = BASE_DIR / "data" / "rag" / "pdfs"
CHROMA_DIR = BASE_DIR / "data" / "rag" / "chroma_db"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


logging.getLogger("transformers").setLevel(logging.ERROR)

# =========================
# OCR Loader (PDF → Documents)
# =========================
def ocr_pdf(pdf_path: Path) -> List[Document]:
    images = convert_from_path(pdf_path)
    documents = []

    for page_number, image in enumerate(images, start=1):
        text = pytesseract.image_to_string(image)

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "filename": pdf_path.name,
                        "page_number": page_number,
                        "source": str(pdf_path),
                        "loader": "ocr",
                    },
                )
            )

    return documents


def load_all_pdfs_ocr() -> List[Document]:
    all_docs = []
    pdf_files = list(PDF_DIR.glob("*.pdf"))

    for pdf in pdf_files:
        docs = ocr_pdf(pdf)
        all_docs.extend(docs)

    return all_docs


# =========================
# Chunking
# =========================
def chunk_ocr_documents() -> List[Document]:
    documents = load_all_pdfs_ocr()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " "],
    )

    chunks = splitter.split_documents(documents)
    return chunks


# =========================
# Metadata Sanitizer
# =========================
def sanitize_metadata(metadata: dict) -> dict:
    allowed = {"filename", "page_number", "source", "loader"}
    return {
        k: metadata[k]
        for k in metadata
        if k in allowed and isinstance(metadata[k], (str, int))
    }


# =========================
# Vector Store Builder (One-time)
# =========================
def build_vector_store():
    chunks = chunk_ocr_documents()

    clean_chunks = [
        Document(
            page_content=chunk.page_content,
            metadata=sanitize_metadata(chunk.metadata),
        )
        for chunk in chunks
    ]

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    vectordb = Chroma.from_documents(
        documents=clean_chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )

    return vectordb


# =========================
# Retriever Loader
# =========================
def load_retriever(k: int = 3):
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    vectordb = Chroma(
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )

    return vectordb.as_retriever(
        search_type="mmr",
        search_kwargs={"k": k, "fetch_k": 20},
    )


# =========================
# 🔥 MAIN RAG AGENT TOOL
# =========================
def run_rag_agent(query: str, k: int = 3) -> dict:
    """
    Public RAG tool used by MCP / Supervisor / LangGraph
    """
    logger = get_logger("RAG_AGENT")
    logger.info(f"Running retrieval for query: {query}")

    try:
        retriever = load_retriever(k=k)
        docs = retriever.invoke(query)
        logger.info(f"Retrieved {len(docs)} document chunks")

        if not docs:
            return {
                "agent": "rag",
                "query": query,
                "result": [],
                "message": "No relevant documents found."
            }

        results = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
            }
            for doc in docs
        ]

        return {
            "agent": "rag",
            "query": query,
            "result": results,
        }

    except Exception as e:
        return {
            "agent": "rag",
            "error": str(e),
            "query": query,
        }
