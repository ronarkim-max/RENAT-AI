"""Official MCP Python SDK client <-> RENAT stdio server (no model loaded)."""
import asyncio, json, os, sys, tempfile
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

async def main():
    home = tempfile.mkdtemp()
    params = StdioServerParameters(command=sys.executable, args=["-m", "renat.mcp_server", "--home", home], cwd=ROOT)
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            init = await s.initialize()
            tools = [t.name for t in (await s.list_tools()).tools]
            ident = json.loads((await s.call_tool("renat_identity", {})).content[0].text)
            works = json.loads((await s.call_tool("renat_works", {})).content[0].text)
            bad = await s.call_tool("renat_plan", {"brief": "10초짜리"})
    checks = [("handshake", init.server_info.name == "renat-ai"),
              ("4 tools listed", sorted(tools) == ["renat_identity", "renat_plan", "renat_render", "renat_works"]),
              ("identity says no weights", ident["backend"] is None),
              ("works empty", works == []),
              ("plan without model is an error result, not a crash", getattr(bad, "is_error", getattr(bad, "isError", None)))]
    for n, ok in checks: print("PASS" if ok else "FAIL", n)
    return all(ok for _, ok in checks)

sys.exit(0 if asyncio.run(main()) else 1)
