# 🧠 Multi-Agent Q&A System

## High-Level Idea (One Sentence)

A supervised, multi-agent question-answering system that intelligently routes user queries to either a **SQL reasoning pipeline** or a **document (RAG) reasoning pipeline**, enforcing safety, memory, and citations throughout.

---

## Overview

This project implements a **production-grade agentic Q&A architecture** using **LangGraph** as the control plane and **MCP (Model Context Protocol)** as the execution layer.

The system is capable of answering questions over:

* **Structured data** (Northwind SQL database)
* **Unstructured documents** (PubMed / clinical PDFs)

A central **Supervisor Agent** decides how each query should be handled while enforcing guardrails, memory, and explainability.

---

## Key Capabilities

* 🧠 Multi-agent orchestration with LangGraph
* 🛡️ Guardrails for safety & scope control
* 🔀 Intelligent routing (SQL vs RAG vs Clarify)
* 📚 Citation-backed answers for documents
* 🧮 Deterministic SQL reasoning
* 🧠 Conversation memory for follow-up questions
* 🔍 Observability-friendly, debuggable steps

---

## End-to-End Workflow

```text
User Question
      ↓
Context Resolution
      ↓
Guardrail Check
      ↓
Supervisor Agent (Decision Maker)
      ↓
┌────────────────┬────────────────────┐
│ SQL Agent      │ RAG Agent           │
│ (Structured)   │ (Unstructured)      │
└────────────────┴────────────────────┘
      ↓
Answer Synthesis + Citations
      ↓
Conversation Memory Update
      ↓
Final Answer to User
```

---

## 🧠 System Architecture (LangGraph + MCP)

```mermaid
flowchart TD
    %% UI
    U[User<br/>Streamlit Chat UI]

    %% Pre-processing
    CR[Context Resolver<br/>(Resolve follow-ups)]
    GR[Guardrail Agent<br/>(ALLOW / REJECT)]
    SUP[Supervisor Agent<br/>(Route Decision)]

    %% Routing
    SQLA[SQL Agent]
    RAGA[RAG Agent]
    CLARIFY[Clarify Response]
    REJECT[Reject Response]

    %% MCP Layer
    MCP[MCP Client]
    SQLDB[(Northwind Database)]
    DOCS[(PubMed / Clinical PDFs)]

    %% Answer
    SYN[Answer Synthesizer<br/>(Grounded Answer)]
    MEM[Conversation Memory]
    OUT[Final Answer<br/>+ Sources]

    %% Flow
    U --> CR
    CR --> GR

    GR -->|REJECT| REJECT
    GR -->|ALLOW| SUP

    SUP -->|SQL| SQLA
    SUP -->|RAG| RAGA
    SUP -->|CLARIFY| CLARIFY
    SUP -->|REJECT| REJECT

    %% SQL Path
    SQLA --> MCP
    MCP --> SQLDB
    SQLDB --> MCP
    MCP --> SYN

    %% RAG Path
    RAGA --> MCP
    MCP --> DOCS
    DOCS --> MCP
    MCP --> SYN

    %% Finalization
    SYN --> OUT
    OUT --> MEM
    MEM --> CR
```

---

## Agent Responsibilities

### 🛡️ Guardrail Agent

* Blocks off-scope or unsafe questions
* Prevents hallucinations early

### 🧠 Supervisor Agent

* Decides between SQL, RAG, Clarify, or Reject
* Ensures only one execution path runs

### 🧮 SQL Agent

* Converts natural language → SQL
* Executes deterministic queries
* Returns exact numerical results

### 📚 RAG Agent

* Retrieves relevant document chunks
* Synthesizes grounded answers
* Always returns citations

### ✍️ Answer Synthesizer

* Normalizes outputs across agents
* Formats final answer + sources

---

## Why LangGraph + MCP?

**LangGraph**

* Clear state transitions
* Explicit control flow
* Easy debugging and observability

**MCP (Model Context Protocol)**

* Tool isolation
* Clean service boundaries
* Swappable execution backends

Together they form a **clean control plane + execution plane architecture** suitable for real-world AI systems.

---

## Example Queries

**SQL**

* "Top 5 products by total sales"
* "How many orders did they handle?"

**RAG**

* "What is Lassa fever?"
* "How does the severity vary among patients?"

**Follow-ups (Memory-aware)**

* "How severe can it become?"
* "Where is it endemic?"

---

## Production-Ready Design Principles

* No agent runs without supervision
* Ambiguity triggers clarification, not hallucination
* SQL and RAG failures are isolated
* Memory never overwrites facts

---

## Status

✅ Core architecture implemented
✅ SQL + RAG routing stable
✅ Memory resolution working
✅ Citations enforced

---

## Next Improvements

* Streaming responses
* Tool confidence scoring
* Retry & fallback strategies
* UI timeline visualization
* Evaluation harness

---

**Built with LangGraph • MCP • Streamlit • SQL • RAG**
