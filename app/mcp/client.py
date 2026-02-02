import json
from fastmcp.client import Client

class MCPClient:
    def __init__(self):
        self.url = "http://127.0.0.1:3333/mcp"
        self.client = Client(self.url)

    async def connect(self):
        """Ensure the client is connected with an active session for the current loop."""
        try:
            # FastMCP's session is tied to the event loop.
            # In Streamlit, asyncio.run() creates a new loop per request.
            _ = self.client.session
        except RuntimeError:
            # Recreate the client object to reset internal state (like nesting counters)
            # and to bind it to the current event loop.
            self.client = Client(self.url)
            await self.client.__aenter__()

    async def call_tool(self, tool_name: str, params: dict):
        # Ensure connection is active for the current event loop
        await self.connect()

        result = await self.client.call_tool(tool_name, params)

        # Normalize result to dict
        if hasattr(result, "content") and result.content:
            first_content = result.content[0]
            
            text_data = getattr(first_content, "text", None)
            if text_data is None:
                text_data = str(first_content)
                
            try:
                return json.loads(text_data)
            except (json.JSONDecodeError, TypeError):
                return text_data

        return result


mcp_client = MCPClient()
