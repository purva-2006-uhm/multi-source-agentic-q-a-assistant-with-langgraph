import streamlit as st
import asyncio
from datetime import datetime
import os
import sys
import uuid
import json
from pathlib import Path

# Fix for potential import issues when running from root
sys.path.append(os.getcwd())

from app.graph.workflow import build_workflow
from app.tools.rag.rag_tool import build_vector_store, PDF_DIR
from app.memory.session_store import SessionStore
from app.config import get_mcp_server_url

st.set_page_config(page_title="Agentic Q&A Assistant", page_icon="🧠", layout="wide")

# --- Custom Styling ---
st.markdown("""
    <style>
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stChatMessage {
        border-radius: 15px;
        padding: 10px;
        margin-bottom: 10px;
    }
    .source-tag {
        background-color: #262730;
        color: #00d4ff;
        padding: 2px 8px;
        border-radius: 10px;
        font-size: 0.8rem;
        margin-right: 5px;
        border: 1px solid #00d4ff33;
    }
    .route-badge {
        background-color: #ff4b4b22;
        color: #ff4b4b;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------- STATE INITIALIZATION ----------------
if "workflow" not in st.session_state:
    st.session_state.workflow = build_workflow()

if "session_store" not in st.session_state:
    st.session_state.session_store = SessionStore()

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# Core State for Chat and Memory
if "messages" not in st.session_state:
    st.session_state.messages = []

if "memory" not in st.session_state:
    st.session_state.memory = []

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("⚙️ Controls")
    st.caption(f"MCP Endpoint: {get_mcp_server_url()}")
    
    # --- Session Management (Save/Load) ---
    with st.expander("💾 Session Management", expanded=True):
        st.subheader("Save Current Chat")
        session_name = st.text_input("Session Name", placeholder="e.g., Lassa Research")
        
        if st.button("💾 Save Session"):
            if session_name.strip():
                st.session_state.session_store.save_session(
                    session_id=st.session_state.session_id,
                    name=session_name,
                    data={
                        "messages": st.session_state.messages,
                        "memory": st.session_state.memory
                    }
                )
                st.success(f"Saved: {session_name}")
            else:
                st.warning("Please enter a name first.")

        st.divider()
        st.subheader("Load Session")
        sessions = st.session_state.session_store.list_sessions()
        
        if sessions:
            session_options = {f"{s['name']} ({s['created_at'][:10]})": s['session_id'] for s in sessions}
            selected_session_name = st.selectbox("Select Saved Chat", ["— Select —"] + list(session_options.keys()))

            col1, col2 = st.columns([1, 1])
            with col1:
                if selected_session_name != "— Select —" and st.button("📂 Load"):
                    session_id_to_load = session_options[selected_session_name]
                    data = st.session_state.session_store.load_session(session_id_to_load)
                    
                    if data:
                        # Restore State
                        st.session_state.messages = data.get("messages", [])
                        st.session_state.memory = data.get("memory", [])
                        
                        # Generate NEW ID so we don't overwrite the old save unless user explicitly saves again
                        st.session_state.session_id = str(uuid.uuid4())
                        st.rerun()
            
            with col2:
                if selected_session_name != "— Select —" and st.button("🗑️ Delete"):
                    session_id_to_delete = session_options[selected_session_name]
                    st.session_state.session_store.delete_session(session_id_to_delete)
                    st.success("Deleted.")
                    st.rerun()
        else:
            st.info("No saved sessions found.")
            
        if st.button("🧹 New Chat"):
            st.session_state.messages = []
            st.session_state.memory = []
            st.session_state.session_id = str(uuid.uuid4())
            st.rerun()

    # --- RAG Uploads ---
    with st.expander("📚 Knowledge Base", expanded=False):
        uploaded_files = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)
        
        if st.button("🚀 Ingest Docs"):
            if uploaded_files:
                with st.spinner("Processing..."):
                    PDF_DIR.mkdir(parents=True, exist_ok=True)
                    for uploaded_file in uploaded_files:
                        target_path = PDF_DIR / uploaded_file.name
                        with open(target_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                    try:
                        build_vector_store()
                        st.success(f"Ingested {len(uploaded_files)} files!")
                    except Exception as exc:
                        st.error(
                            "Document ingestion failed. Ensure OCR dependencies are installed "
                            "(Tesseract + Poppler) and then retry.\n\n"
                            f"Details: {exc}"
                        )
            else:
                st.warning("Upload files first.")

# ---------------- ASYNC RUNNER ----------------
async def run_graph(question, history):
    return await st.session_state.workflow.ainvoke({
        "question": question,
        "history": history
    })

# ---------------- MAIN UI ----------------
st.title("🧠 Agentic Q&A Assistant")
st.caption("Powered by LangGraph, MCP & Ollama")

# Display chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.markdown("---")
            source_html = " ".join([f'<span class="source-tag">📄 {s}</span>' for s in msg["sources"]])
            st.markdown(source_html, unsafe_allow_html=True)
        if msg.get("route"):
            st.markdown(f'<span class="route-badge">Routing: {msg["route"]}</span>', unsafe_allow_html=True)

# Chat input
if prompt := st.chat_input("Ask about sales or medical research..."):
    # Add user message to UI
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Run graph with current memory
            try:
                result = asyncio.run(run_graph(prompt, st.session_state.memory))
            except Exception as exc:
                result = {
                    "final_answer": (
                        "I could not process your request because backend services are unavailable. "
                        "Please ensure the MCP server is running and Ollama is reachable.\n\n"
                        f"Details: {exc}"
                    ),
                    "citations": [],
                    "route": "ERROR",
                }

            if not isinstance(result, dict):
                result = {
                    "final_answer": str(result),
                    "citations": [],
                    "route": "UNKNOWN",
                }
            
            answer = result.get("final_answer", "I encountered an error processing your request.")
            sources = result.get("citations", [])
            route = result.get("route", "Unknown")

            st.markdown(answer)
            
            # Display metadata
            if sources:
                st.markdown("---")
                source_html = " ".join([f'<span class="source-tag">📄 {s}</span>' for s in sources])
                st.markdown(source_html, unsafe_allow_html=True)
            
            if route:
                st.markdown(f'<span class="route-badge">Routing: {route}</span>', unsafe_allow_html=True)

            # Update Session States
            st.session_state.messages.append({
                "role": "assistant", 
                "content": answer,
                "sources": sources,
                "route": route
            })
            
            st.session_state.memory.extend([
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer}
            ])
