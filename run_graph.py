from app.graph.workflow import build_workflow

workflow = build_workflow()

queries = [
    "Top 5 products by total sales",
    "What were the outcomes of the clinical trial?",
    "Tell me a joke"
]

for q in queries:
    result = workflow.invoke({
        "question": q,
        "history": []
    })
    print("\nQUESTION:", q)
    print("RESPONSE:", result.get("final_answer", result.get("response")))
