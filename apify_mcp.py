"""
Apify MCP Client — Connects to Apify's MCP server via streamable HTTP transport
for real-time carrier plan scraping using the RAG web browser actor.
"""

import json
import logging
import os
from typing import Optional

import httpx

logger = logging.getLogger("moblio.apify_mcp")

MCP_URL = "https://mcp.apify.com"


class ApifyMCPClient:
    """Client for Apify MCP server using streamable HTTP transport."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("APIFY_API_KEY", "")
        self.session_id: Optional[str] = None
        self.msg_id = 0
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=180.0)
        return self._client

    def _headers(self) -> dict:
        h = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.api_key}",
        }
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        return h

    def _next_id(self) -> int:
        self.msg_id += 1
        return self.msg_id

    @staticmethod
    def _parse_sse(text: str) -> Optional[dict]:
        for line in text.split("\n"):
            if line.startswith("data: "):
                try:
                    return json.loads(line[6:])
                except json.JSONDecodeError:
                    pass
        return None

    async def _rpc(self, method: str, params: Optional[dict] = None) -> Optional[dict]:
        client = await self._get_client()
        body: dict = {"jsonrpc": "2.0", "id": self._next_id(), "method": method}
        if params:
            body["params"] = params

        resp = await client.post(MCP_URL, headers=self._headers(), json=body)
        sid = resp.headers.get("mcp-session-id")
        if sid:
            self.session_id = sid

        data = self._parse_sse(resp.text)
        if data and "error" in data:
            logger.warning(f"MCP RPC error: {data['error']}")
        return data

    async def initialize(self) -> bool:
        """Initialize MCP session. Returns True on success."""
        if not self.api_key:
            logger.warning("No APIFY_API_KEY configured — Apify MCP disabled")
            return False
        try:
            result = await self._rpc("initialize", {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "moblio-agent", "version": "2.0"},
            })
            if result and "result" in result:
                logger.info(f"Apify MCP initialized, session={self.session_id}")
                return True
            return False
        except Exception as e:
            logger.error(f"Apify MCP init failed: {e}")
            return False

    async def search_web(self, query: str, max_results: int = 3) -> Optional[str]:
        """Search the web using Apify RAG web browser actor."""
        if not self.session_id:
            if not await self.initialize():
                return None

        try:
            result = await self._rpc("tools/call", {
                "name": "apify-slash-rag-web-browser",
                "arguments": {"query": query, "maxResults": max_results},
            })
            if not result or "error" in result:
                # Session may have expired — reinitialize and retry once
                if await self.initialize():
                    result = await self._rpc("tools/call", {
                        "name": "apify-slash-rag-web-browser",
                        "arguments": {"query": query, "maxResults": max_results},
                    })
                if not result or "error" in result:
                    return None

            content = result.get("result", {}).get("content", [])
            texts = [c["text"] for c in content if c.get("type") == "text"]
            combined = "\n".join(texts)
            return combined if combined else None

        except Exception as e:
            logger.error(f"Apify search failed for '{query}': {e}")
            return None

    async def search_carrier_plans(self, carrier: str, detail: str = "") -> Optional[str]:
        """Convenience method to search for a specific carrier's plans."""
        query = f"{carrier} wireless plans pricing {detail} 2026".strip()
        return await self.search_web(query)

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None


# Module-level singleton
_client: Optional[ApifyMCPClient] = None


def get_apify_client() -> ApifyMCPClient:
    global _client
    if _client is None:
        _client = ApifyMCPClient()
    return _client
