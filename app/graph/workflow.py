from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END

from app.agents.guardrail_agent import guardrail_check
from app.agents.supervisor_agent import route_query
from app.agents.context_resolver import resolve_question
from app.agents.answer_synthesizer import (
    synthesize_sql_answer,
    synthesize_rag_answer,
)
from app.mcp.client import mcp_client


class AgentState(TypedDict):
    question: str
    history: list
    route: Optional[str]
    response: Optional[dict]
    final_answer: Optional[str]
    citations: Optional[list]


# ---------------- ENTRY ----------------
async def entry_node(state: AgentState) -> AgentState:
    await mcp_client.connect()
    return state


# ---------------- CONTEXT ----------------
def context_node(state: AgentState) -> AgentState:
    resolved = resolve_question(state["question"], state["history"])
    if "[CLARIFY]" in resolved:
        return {
            **state,
            "route": "CLARIFY",
            "final_answer": "I am sorry, but I am not sure who or what you are referring to. Could you please provide more context or clarify your question?",
            "citations": []
        }
    return {**state, "question": resolved, "route": None}


# ---------------- GUARDRAIL ----------------
def guardrail_node(state: AgentState) -> AgentState:
    # If route already set (e.g. by context), skip guardrail
    if state.get("route"):
        return state

    decision = guardrail_check(state["question"])
    if decision == "REJECT":
        return {
            **state,
            "route": "REJECT",
            "final_answer": "Sorry, this question is outside the system scope. I can help with Northwind business data or Lassa fever research.",
            "citations": []
        }
    return {**state, "route": None}


# ---------------- SUPERVISOR ----------------
def supervisor_node(state: AgentState) -> AgentState:
    # If route already set, skip supervisor
    if state.get("route"):
        return state

    route = route_query(state["question"], state["history"])
    if route == "REJECT":
        return {
            **state,
            "route": "REJECT",
            "final_answer": "Sorry, this question is outside the system scope. I can help with Northwind business data or Lassa fever research.",
            "citations": []
        }

    return {**state, "route": route}


# ---------------- SQL ----------------
async def sql_node(state: AgentState) -> AgentState:
    result = await mcp_client.call_tool(
        "sql_query",
        {"question": state["question"]}
    )
    return {**state, "response": result, "route": "SQL"}


# ---------------- RAG ----------------
async def rag_node(state: AgentState) -> AgentState:
    result = await mcp_client.call_tool(
        "document_search",
        {"question": state["question"]}
    )
    return {**state, "response": result, "route": "RAG"}


# ---------------- FINAL ----------------
def final_node(state: AgentState) -> AgentState:
    if state["route"] == "SQL":
        answer = synthesize_sql_answer(state["question"], state["response"])
        return {**state, "final_answer": answer, "citations": ["Northwind Database"]}

    if state["route"] == "RAG":
        answer, sources = synthesize_rag_answer(state["question"], state["response"])
        return {**state, "final_answer": answer, "citations": sources}

    return state


# ---------------- BUILD ----------------
def build_workflow():
    g = StateGraph(AgentState)

    g.add_node("entry", entry_node)
    g.add_node("context", context_node)
    g.add_node("guardrail", guardrail_node)
    g.add_node("supervisor", supervisor_node)
    g.add_node("sql", sql_node)
    g.add_node("rag", rag_node)
    g.add_node("final", final_node)

    g.set_entry_point("entry")
    g.add_edge("entry", "context")
    
    g.add_conditional_edges(
        "context",
        lambda s: s["route"],
        {"CLARIFY": END, None: "guardrail"}
    )

    g.add_conditional_edges(
        "guardrail",
        lambda s: s["route"],
        {"REJECT": END, None: "supervisor"}
    )

    g.add_conditional_edges(
        "supervisor",
        lambda s: s["route"],
        {"SQL": "sql", "RAG": "rag", "REJECT": END}
    )

    g.add_edge("sql", "final")
    g.add_edge("rag", "final")
    g.add_edge("final", END)

    return g.compile()
