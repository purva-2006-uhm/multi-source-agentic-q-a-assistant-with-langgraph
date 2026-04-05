# app/agents/supervisor_agent.py

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import ollama_kwargs


# =========================
# LLM Setup
# =========================
llm = ChatOllama(
    **ollama_kwargs("SUPERVISOR_MODEL", "kimi-k2.5:cloud")
)


# =========================
# Supervisor Prompt
# =========================
SUPERVISOR_SYSTEM_PROMPT = """
You are the UNBREAKABLE SUPERVISOR for a multi-source system.
Your job is to route questions to either SQL or RAG.

DOMAIN 1: BUSINESS (SQL)
- Source: Northwind database.
- Topics: Sales, Orders, Customers, Employees (as staff), Products (inventory), Salaries, Categories.
- Keywords: orders, amount, quantity, price, discount, buyer, country (business context), totals.

DOMAIN 2: MEDICAL/SCIENTIFIC (RAG)
- Source: Biomedical research papers (PDFs).
- Topics: Lassa fever, Virus, Symptoms, Clinical Trials, Patient outcomes, Epidemiology, Severity, Endemicity.
- Keywords: disease, symptoms, clinical, study, trial, CFR, endemic, fatality, outbreak, virus, renal, hemorrhage.

CRITICAL ROUTING RULES:
1. THE UNBREAKABLE WALL: If any medical or disease term is mentioned, ALWAYS choose RAG. SQL has NO medical knowledge.
2. If there is even 1% doubt and the question is about a "disease" or "study", choose RAG.
3. Only use SQL for structured business metrics about the Northwind company.
4. Output ONLY 'SQL' or 'RAG'. No explanation.
"""

MEDICAL_KEYWORDS = {
    "lassa", "fever", "virus", "symptoms", "treatment", "disease",
    "clinical", "trial", "patient", "medical", "endemic", "outcome",
    "complications", "fatality", "rate", "outbreak", "hemorrhage",
    "renal", "sequelae", "severity", "infectious", "transmission", "rodent"
}

def route_query(question: str, history: list | None = None) -> str:
    # 1. Hard domain check
    q_lower = question.lower()
    if any(m in q_lower for m in MEDICAL_KEYWORDS):
        return "RAG"

    messages = [
        SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT)
    ]

    if history:
        for h in history[-4:]:  # last 2 turns only
            messages.append(
                HumanMessage(content=f"{h['role']}: {h['content']}")
            )

    messages.append(HumanMessage(content=question))

    response = llm.invoke(messages)
    decision = response.content.strip().upper()

    final_decision = decision if decision in {"SQL", "RAG", "REJECT"} else "REJECT"
    
    # 2. Safety double check
    if final_decision == "SQL" and any(m in q_lower for m in MEDICAL_KEYWORDS):
        return "RAG"
        
    return final_decision

