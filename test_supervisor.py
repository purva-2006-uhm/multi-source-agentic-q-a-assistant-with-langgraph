from app.agents.supervisor_agent import route_query

queries = [
    "Top 5 products by total sales",
    "What were the outcomes of the clinical trial?",
    "Tell me a joke",
    "Which employee handled the most orders?"
]

for q in queries:
    print(q, "->", route_query(q))
