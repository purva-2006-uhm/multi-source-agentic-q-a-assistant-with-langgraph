from fastmcp import FastMCP

from app.config import get_mcp_server_host, get_mcp_server_port
from app.tools.sql.sql_tool import run_sql_agent
from app.tools.rag.rag_tool import run_rag_agent

mcp = FastMCP("multi-source-agentic-qa")


@mcp.tool(
    name="sql_query",
    description="Query structured data from Northwind database"
)
def sql_query(question: str) -> dict:
    return run_sql_agent(question)


@mcp.tool(
    name="document_search",
    description="Search PubMed clinical trial documents"
)
def document_search(question: str) -> dict:
    return run_rag_agent(question)


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host=get_mcp_server_host(),
        port=get_mcp_server_port(),
    )
