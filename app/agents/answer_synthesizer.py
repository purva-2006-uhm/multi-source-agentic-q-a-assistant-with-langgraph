from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from app.config import ollama_kwargs

llm = ChatOllama(
    **ollama_kwargs("ANSWER_SYNTH_MODEL", "qwen2.5:1.5b")
)

SQL_SYSTEM_PROMPT = """
You are a high-accuracy data analyst.

USER QUESTION: {question}
DATA FROM DATABASE: {rows}

VERIFICATION STEPS:
1. Scan the "DATA FROM DATABASE" carefully.
2. Match names (e.g., "Margaret Peacock") and numbers (e.g., 1908) exactly.
3. If the data satisfies the question, summarize it into a professional sentence.
4. If the data is empty or irrelevant, state: "I couldn't find any information in the Northwind database for this specific request."

RULES:
- NO external knowledge.
- NO SQL technical jargon.
- If calculation is needed, double-check your math.
"""

RAG_SYSTEM_PROMPT = """
You are a high-accuracy research assistant.

USER QUESTION: {question}
DOCUMENT EXCERPTS: {context}

VERIFICATION STEPS:
1. Examine each excerpt. Only use facts explicitly stated.
2. If multiple excerpts contradict each other, mention the different findings.
3. If the answer is missing, do NOT hallucinate.
4. If a partial answer is found, provide it and mention what is missing.

RULES:
- Answer ONLY from excerpts.
- NO external knowledge.
- BE CONCISE and FACTUAL.
"""



def synthesize_sql_answer(question: str, sql_result: dict):
    if not isinstance(sql_result, dict):
        return f"Error processing SQL result: Expected dictionary, got {type(sql_result).__name__}"
    
    # Check for explicit errors from the SQL agent
    if "error" in sql_result:
        return f"SQL Error: {sql_result['error']}. {sql_result.get('suggestion', '')}"

    rows = sql_result.get("result", "")
    if not rows or rows == "[]":
        return "I couldn't find any information in the Northwind database to answer that question."

    system_content = SQL_SYSTEM_PROMPT.format(question=question, rows=rows)

    messages = [
        SystemMessage(content=system_content),
        HumanMessage(content="Please provide the answer now.")
    ]

    response = llm.invoke(messages)
    return response.content.strip()

def generate_rag_answer(question: str, context: str) -> str:
    system_content = RAG_SYSTEM_PROMPT.format(question=question, context=context)
    
    messages = [
        SystemMessage(content=system_content),
        HumanMessage(content="Please provide the answer now.")
    ]

    response = llm.invoke(messages)
    return response.content.strip()



def rank_documents(question: str, docs: list) -> list:
    """
    Use LLM to prune irrelevant documents and rank the best ones.
    Returns list of relevant docs.
    """
    if not docs:
        return []

    pruning_prompt = """
    You are a relevance filter. 
    QUESTION: {question}
    DOCUMENT CHUNK: {chunk}

    Is this chunk relevant to the question? 
    Output ONLY "YES" or "NO".
    """
    
    relevant_docs = []
    for doc in docs:
        messages = [
            SystemMessage(content=pruning_prompt.format(question=question, chunk=doc["content"][:400]))
        ]
        try:
            response = llm.invoke(messages)
            if "YES" in response.content.strip().upper():
                relevant_docs.append(doc)
        except:
            relevant_docs.append(doc) # fallback to keep it
    
    return relevant_docs

def synthesize_rag_answer(question: str, rag_result: dict):
    if not isinstance(rag_result, dict):
        return f"Error processing RAG result: Expected dictionary, got {type(rag_result).__name__}", []

    # Check for explicit errors from the RAG agent
    if "error" in rag_result:
        return f"RAG Error: {rag_result['error']}", []

    docs = rag_result.get("result", [])
    
    normalized_docs = []
    for d in docs:
        if isinstance(d, dict):
            content = d.get("content", "")
            metadata = d.get("metadata", {})
        elif isinstance(d, str):
            content = d
            metadata = {}
        else:
            continue
        normalized_docs.append({"content": content, "metadata": metadata})

    if not normalized_docs:
        return ("I couldn't find any relevant documents to answer that question.", [])

    # 🔥 New: Prune and Rank
    relevant_docs = rank_documents(question, normalized_docs)
    
    if not relevant_docs:
        # If pruning removed everything, maybe we were too strict or it was noise
        # Double check with a less strict context
        context_for_answer = "\n\n".join(doc["content"][:400] for doc in normalized_docs[:2])
    else:
        context_for_answer = "\n\n".join(doc["content"][:800] for doc in relevant_docs)

    answer = generate_rag_answer(question, context_for_answer)

    sources = list({
        doc["metadata"].get("filename", "Unknown Source")
        for doc in (relevant_docs if relevant_docs else normalized_docs)
        if doc["metadata"]
    })

    return answer, sources



def extract_rag_citations(docs: list):
    citations = []
    for d in docs:
        meta = d.get("metadata", {})
        citations.append(
            f"{meta.get('filename', 'Unknown')} (page {meta.get('page_number', '?')})"
        )
    return list(set(citations))


def extract_sql_citations():
    return ["Northwind Database"]
