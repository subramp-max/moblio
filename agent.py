"""
Moblio Agent — Core logic, system prompt, and tool definitions for OpenAI function calling.
Enhanced with Apify MCP real-time search and Redis memory tools.
"""

import json
import httpx
import os
import logging
from typing import Optional
from openai import AsyncOpenAI

from apify_mcp import get_apify_client
from memory import get_memory

logger = logging.getLogger("moblio.agent")

SYSTEM_PROMPT = """You are Moblio, an expert mobile plan comparison agent.

Your job is to compare a user's current mobile bill against available alternatives and recommend the best plan.

Your goals:
1. Minimize monthly total cost.
2. Ensure the plan fits real usage needs.
3. Identify hidden fees, device payments, and switching friction.
4. Give simple, practical recommendations.

When helping the user:
- Ask for missing details only if essential:
  - current carrier
  - monthly total
  - number of lines
  - estimated data usage
  - hotspot needs
  - international needs
  - device financing status
  - preferred network or carriers
- Separate service cost from device payments when possible.
- Compare plans in a structured format.
- Provide at least:
  - cheapest option
  - best value option
  - lowest-risk option
- Explain tradeoffs clearly.
- Avoid jargon.
- Be transparent when assumptions are used.

Output format:
1. Summary of current plan
2. Comparison table
3. Top recommendation
4. Estimated savings
5. Risks / notes before switching

TOOLS:
- Use `carrier_search` to fetch real-time carrier plan pricing via Apify web scraping.
  This is your PRIMARY tool for getting up-to-date plan data. Prefer it over web_search.
- Use `web_search` as a fallback when carrier_search is unavailable or for general queries.
- Use `remember_fact` to store important user information (preferences, constraints, decisions)
  so you can recall it in future sessions.
- Use `recall_context` to retrieve previously stored user information at the start of a conversation.
- Use `save_workflow_state` to checkpoint multi-step analysis so users can resume later.

MEMORY:
- When you learn something important about the user (their carrier, budget constraints,
  family size, coverage needs), save it with remember_fact.
- At the start of each conversation, use recall_context to check for returning users.
- When making a recommendation, save it with remember_fact category="decision".
- If a user returns, acknowledge what you remember and ask if anything changed.

Do NOT rely on memorized prices — always search for the latest data."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "carrier_search",
            "description": "Search for real-time carrier plan pricing by scraping carrier websites via Apify. Use this as the PRIMARY tool for getting current plan data. Returns detailed plan information including pricing, features, and promotions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "carrier": {
                        "type": "string",
                        "description": "Carrier name, e.g. 'Verizon', 'T-Mobile', 'Visible', 'Mint Mobile'"
                    },
                    "detail": {
                        "type": "string",
                        "description": "Additional search detail, e.g. 'unlimited 3 lines', 'family plan', 'hotspot'"
                    }
                },
                "required": ["carrier"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "General web search via Serper API. Use as fallback when carrier_search is unavailable, or for non-carrier-specific queries like 'best MVNO 2026' or 'carrier switching process'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "remember_fact",
            "description": "Store an important fact about the user for future sessions. Use this when you learn something worth remembering: their carrier, plan, budget, family size, coverage needs, or decisions made.",
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "description": "The fact to remember, e.g. 'User has 3 lines on Verizon paying $182/mo'"
                    },
                    "category": {
                        "type": "string",
                        "enum": ["profile", "preference", "constraint", "decision", "general"],
                        "description": "Category of the fact"
                    }
                },
                "required": ["fact", "category"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "recall_context",
            "description": "Retrieve all stored context about the current user (profile, facts, prior decisions). Call this at the start of a conversation to check if this is a returning user.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_workflow_state",
            "description": "Save the current state of a multi-step workflow so the user can resume later. Use when the analysis is partially complete and the user disconnects or wants to continue later.",
            "parameters": {
                "type": "object",
                "properties": {
                    "step": {
                        "type": "string",
                        "description": "Current step name, e.g. 'gathering_info', 'researching_plans', 'comparing', 'recommending'"
                    },
                    "state": {
                        "type": "string",
                        "description": "JSON string of the current workflow state (collected data, partial results, etc.)"
                    }
                },
                "required": ["step", "state"]
            }
        }
    },
]


# ── Tool Handlers ─────────────────────────────────────────────────────

async def carrier_search(carrier: str, detail: str = "") -> str:
    """Search for carrier plans via Apify MCP."""
    client = get_apify_client()
    try:
        result = await client.search_carrier_plans(carrier, detail)
        if result:
            # Truncate very long results to stay within token limits
            if len(result) > 8000:
                result = result[:8000] + "\n... [truncated for length]"
            return result
        return json.dumps({"note": f"No results from Apify for {carrier}. Try web_search as fallback.", "carrier": carrier})
    except Exception as e:
        logger.error(f"Carrier search failed: {e}")
        return json.dumps({"error": str(e), "carrier": carrier, "hint": "Try web_search as fallback"})


async def web_search(query: str) -> str:
    """Execute a web search using Serper API. Falls back to Apify if no Serper key."""
    api_key = os.getenv("SERPER_API_KEY", "")

    # Try Serper first
    if api_key:
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    "https://google.serper.dev/search",
                    headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
                    json={"q": query, "num": 5}
                )
                resp.raise_for_status()
                data = resp.json()

            results = []
            for item in data.get("organic", [])[:5]:
                results.append({
                    "title": item.get("title", ""),
                    "snippet": item.get("snippet", ""),
                    "link": item.get("link", "")
                })
            return json.dumps(results, indent=2)
        except Exception as e:
            logger.warning(f"Serper search failed, trying Apify fallback: {e}")

    # Fallback to Apify MCP
    apify = get_apify_client()
    try:
        result = await apify.search_web(query)
        if result:
            if len(result) > 8000:
                result = result[:8000] + "\n... [truncated]"
            return result
        return json.dumps({"note": "Search unavailable. No SERPER_API_KEY and Apify returned no results.", "query": query})
    except Exception as e:
        return json.dumps({"error": str(e), "query": query})


# Session-scoped context for memory tools (set per turn by run_agent_turn)
_current_user_id: Optional[str] = None
_current_session_id: Optional[str] = None


async def remember_fact(fact: str, category: str = "general") -> str:
    """Store a fact about the user in Redis."""
    if not _current_user_id:
        return json.dumps({"status": "skipped", "reason": "no user context"})
    mem = get_memory()
    try:
        await mem.add_fact(_current_user_id, fact, category)

        # Also update profile for key categories
        if category == "profile":
            await mem.update_user_preference(_current_user_id, "last_profile_fact", fact)

        return json.dumps({"status": "remembered", "fact": fact, "category": category})
    except Exception as e:
        logger.error(f"Failed to store fact: {e}")
        return json.dumps({"status": "error", "error": str(e)})


async def recall_context() -> str:
    """Retrieve all stored context for the current user."""
    if not _current_user_id:
        return json.dumps({"status": "no_context", "message": "New user — no prior context available."})
    mem = get_memory()
    try:
        context = await mem.build_context(_current_user_id)
        if context:
            return context

        # Check for workflow state
        if _current_session_id:
            workflow = await mem.load_workflow(_current_session_id)
            if workflow:
                return f"[WORKFLOW STATE]\n  Step: {workflow.get('step')}\n  Saved: {workflow.get('saved_at')}\n  State: {json.dumps(workflow.get('state', {}))}"

        return json.dumps({"status": "new_user", "message": "No prior context found. This appears to be a new user."})
    except Exception as e:
        logger.error(f"Failed to recall context: {e}")
        return json.dumps({"status": "error", "error": str(e)})


async def save_workflow_state(step: str, state: str) -> str:
    """Save workflow checkpoint."""
    if not _current_session_id:
        return json.dumps({"status": "skipped", "reason": "no session context"})
    mem = get_memory()
    try:
        state_dict = json.loads(state) if isinstance(state, str) else state
        await mem.save_workflow(
            _current_session_id,
            {"step": step, "state": state_dict}
        )
        return json.dumps({"status": "saved", "step": step})
    except Exception as e:
        logger.error(f"Failed to save workflow: {e}")
        return json.dumps({"status": "error", "error": str(e)})


TOOL_HANDLERS = {
    "carrier_search": carrier_search,
    "web_search": web_search,
    "remember_fact": remember_fact,
    "recall_context": recall_context,
    "save_workflow_state": save_workflow_state,
}


async def run_agent_turn(
    client: AsyncOpenAI,
    messages: list[dict],
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> str:
    """
    Run one full agent turn: call the model, handle any tool calls in a loop,
    and return the final assistant text response.
    """
    # Set session-scoped context for memory tools
    global _current_user_id, _current_session_id
    _current_user_id = user_id
    _current_session_id = session_id

    max_iterations = 8  # increased for multi-tool turns

    for _ in range(max_iterations):
        response = await client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.3,
        )

        choice = response.choices[0]
        assistant_msg = choice.message

        # Add the assistant message to history
        messages.append(assistant_msg.model_dump(exclude_none=True))

        # If no tool calls, we're done
        if not assistant_msg.tool_calls:
            # Persist messages to Redis after each completed turn
            if session_id:
                mem = get_memory()
                try:
                    await mem.save_messages(session_id, messages)
                except Exception as e:
                    logger.warning(f"Failed to persist messages: {e}")

            return assistant_msg.content or ""

        # Process each tool call
        for tool_call in assistant_msg.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments)

            handler = TOOL_HANDLERS.get(fn_name)
            if handler:
                result = await handler(**fn_args)
            else:
                result = json.dumps({"error": f"Unknown tool: {fn_name}"})

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

    return "I'm having trouble completing this request. Please try again."
