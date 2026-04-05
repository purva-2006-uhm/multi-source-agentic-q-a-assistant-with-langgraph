# app/agents/guardrail_agent.py

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import ollama_kwargs


llm = ChatOllama(
    **ollama_kwargs("GUARDRAIL_MODEL", "kimi-k2.5:cloud")
)

ALLOW_TOPICS = [
    "clinical",
    "trial",
    "disease",
    "symptoms",
    "treatment",
    "epidemiology",
    "virus",
    "fever",
    "infection",
]

GUARDRAIL_PROMPT = """
You are a guardrail agent for a domain-specific Q&A system.

Decide whether the user's question is IN SCOPE.

IN SCOPE:
- Business data questions
- Database questions
- Clinical trials
- Research documents

OUT OF SCOPE:
- Chit-chat
- Jokes
- Personal questions
- Programming help
- General knowledge

Rules:
- Output ONLY one word: ALLOW or REJECT
- Do NOT explain
"""




def guardrail_check(question: str) -> str:
    q = question.lower()

    # 1️⃣ Fast allow for domain keywords (medical / research / SQL)
    if any(topic in q for topic in ALLOW_TOPICS):
        return "ALLOW"

    # 2️⃣ Let obvious SQL-style questions through
    if any(word in q for word in ["top", "count", "sum", "most", "highest", "orders", "sales"]):
        return "ALLOW"

    # 3️⃣ Use LLM only for ambiguous cases
    messages = [
        SystemMessage(content=GUARDRAIL_PROMPT),
        HumanMessage(content=question)
    ]

    response = llm.invoke(messages)
    decision = response.content.strip().upper()

    if decision not in {"ALLOW", "REJECT"}:
        return "REJECT"

    return decision

