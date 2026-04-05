from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from app.config import ollama_kwargs

llm = ChatOllama(
    **ollama_kwargs("CONTEXT_RESOLVER_MODEL", "kimi-k2.5:cloud")
)

RESOLVER_PROMPT = """
You are an expert Context Resolution Assistant.

GIVEN:
1. Conversation History (Previous user/assistant turns)
2. Current Follow-up Question

YOUR TASK:
Rewrite the Current Follow-up Question into a self-contained question by resolving any pronouns (it, they, that, this, its) or vague references (the disease, the employee, the study, those orders).

CORE RULES:
- SEARCH: Look back through the most recent history turns. Identify the primary subject being discussed (e.g., Lassa fever, Margaret Peacock, Northwind sales).
- RESOLVE: If you find a subject, replace the vague pronoun/term with that subject.
- CLARIFY: ONLY output "[CLARIFY]" if:
    a) The question uses pronouns/vague terms AND
    b) There is NO subject in the history OR the subject is completely unrelated.
- SPECIFICITY: If the question is already specific and self-contained, return it UNCHANGED.
- OUTPUT: ONLY give the rewritten question or "[CLARIFY]". NO explanation.

EXAMPLE 1 (Successful Resolution):
History:
- user: "What is Lassa fever?"
- assistant: "Lassa fever is a viral hemorrhagic fever..."
Question: "How severe can it become?"
Output: "How severe can Lassa fever become?"

EXAMPLE 2 (Entity Persistence):
History:
- user: "Who handled the most orders?"
- assistant: "Margaret Peacock handled 1908 orders."
Question: "How many did they handle last year?"
Output: "How many orders did Margaret Peacock handle last year?"

EXAMPLE 3 (Clarify Required):
History: (Empty or unrelated business talk)
Question: "How severe is it?"
Output: [CLARIFY]
"""

# Only trigger LLM for actual pronouns or ambiguous follow-up markers
import re

# ... (llm and RESOLVER_PROMPT remain same)

VAGUE_MARKERS = {
    "it", "they", "them", "those", "this", "that", "its", "their",
    "the disease", "the employee", "the study", "the product", "the trial",
    "next one", "explain more", "what about", "continue"
}

def resolve_question(question: str, history: list) -> str:
    q_lower = question.lower().strip()
    
    # Check for vague markers with exact word boundaries to avoid false positives 
    # like "it" in "patients" or "position"
    has_vague_marker = False
    for marker in VAGUE_MARKERS:
        pattern = rf"\b{re.escape(marker)}\b"
        if re.search(pattern, q_lower):
            has_vague_marker = True
            break
    
    # If the question is not vague, just return it
    if not has_vague_marker:
        return question

    # Even with empty history, a vague question SHOULD be clarified
    history_to_send = history if history else []

    messages = [SystemMessage(content=RESOLVER_PROMPT)]

    # Add limited history
    for h in history_to_send[-6:]: 
        messages.append(
            HumanMessage(content=f"{h['role']}: {h['content']}")
        )

    messages.append(
        HumanMessage(content=f"Current question: {question}")
    )

    try:
        response = llm.invoke(messages)
        rewritten = response.content.strip()
        # Clean up any potential markdown or extra text
        rewritten = rewritten.replace("`", "").strip()
        return rewritten if rewritten else question
    except Exception:
        return question
