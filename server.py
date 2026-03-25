"""
Moblio Server — FastAPI app with WebSocket chat, Redis-backed sessions,
Apify MCP integration, and proactive scheduler.
"""

import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from openai import AsyncOpenAI

from agent import SYSTEM_PROMPT, run_agent_turn
from apify_mcp import get_apify_client
from memory import get_memory
from proactive import create_scheduler, get_cached_prices

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")
logger = logging.getLogger("moblio.server")

# In-memory fallback for when Redis is unavailable
sessions_fallback: dict[str, list[dict]] = {}


async def get_or_create_session(
    session_id: str,
    user_id: Optional[str] = None,
) -> list[dict]:
    """
    Return the message history for a session.
    Tries Redis first, falls back to in-memory.
    Injects user context from memory if available.
    """
    mem = get_memory()

    # Try loading from Redis
    try:
        messages = await mem.load_messages(session_id)
        if messages:
            logger.info(f"Restored session {session_id[:8]} from Redis ({len(messages)} messages)")
            return messages
    except Exception as e:
        logger.warning(f"Redis load failed, using in-memory: {e}")

    # Check in-memory fallback
    if session_id in sessions_fallback:
        return sessions_fallback[session_id]

    # New session — build system prompt with context
    system_content = SYSTEM_PROMPT

    # Inject cached prices if available
    cache = get_cached_prices()
    if cache:
        system_content += (
            f"\n\n[PROACTIVE CACHE] Pre-fetched carrier pricing (updated {cache.get('updated_at', 'unknown')}):\n"
            + str(cache.get("carriers", {}))[:3000]
            + "\nUse this as a starting point but still search for specifics as needed."
        )

    # Inject user memory context if returning user
    if user_id:
        try:
            user_context = await mem.build_context(user_id)
            if user_context:
                system_content += f"\n\n[RETURNING USER CONTEXT]\n{user_context}"
                system_content += "\nThis is a returning user. Acknowledge what you remember and ask if anything has changed."
                logger.info(f"Injected memory context for user {user_id[:8]}")
        except Exception as e:
            logger.warning(f"Failed to load user context: {e}")

    # Check for resumable workflow
    try:
        workflow = await mem.load_workflow(session_id)
        if workflow:
            system_content += (
                f"\n\n[RESUMABLE WORKFLOW]\n"
                f"  Step: {workflow.get('step')}\n"
                f"  Saved: {workflow.get('saved_at')}\n"
                f"  State: {str(workflow.get('state', {}))[:1000]}\n"
                "The user is resuming a previous session. Continue from where they left off."
            )
            logger.info(f"Injected workflow state for session {session_id[:8]}")
    except Exception:
        pass

    messages = [{"role": "system", "content": system_content}]
    sessions_fallback[session_id] = messages
    logger.info(f"New session created: {session_id}")
    return messages


# --- App lifecycle ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize Apify MCP client
    apify = get_apify_client()
    await apify.initialize()

    # Initialize Redis connection and verify
    mem = get_memory()
    redis_ok = await mem.ping()
    if redis_ok:
        logger.info("Redis connected — persistent memory enabled")
    else:
        logger.warning("Redis unavailable — using in-memory sessions only")

    # Start proactive scheduler
    scheduler = create_scheduler()
    scheduler.start()
    logger.info("Proactive scheduler started")

    yield

    scheduler.shutdown()
    await apify.close()
    await mem.close()
    logger.info("Shutdown complete")


app = FastAPI(title="Moblio Agent", version="2.0", lifespan=lifespan)

# Serve static files (the chat UI)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/api/health")
async def health():
    mem = get_memory()
    redis_ok = False
    try:
        redis_ok = await mem.ping()
    except Exception:
        pass

    apify = get_apify_client()
    return {
        "status": "ok",
        "sessions_active": len(sessions_fallback),
        "redis_connected": redis_ok,
        "apify_session": apify.session_id is not None,
    }


@app.get("/api/user/{user_id}/context")
async def get_user_context(user_id: str):
    """Retrieve stored context for a user (for debugging/admin)."""
    mem = get_memory()
    try:
        profile = await mem.load_user_profile(user_id)
        facts = await mem.load_facts(user_id)
        decisions = await mem.load_decisions(user_id)
        return {
            "user_id": user_id,
            "profile": profile,
            "facts": facts,
            "decisions": decisions,
        }
    except Exception as e:
        return {"error": str(e)}


@app.websocket("/ws/chat")
async def websocket_chat(
    websocket: WebSocket,
    user_id: Optional[str] = Query(None),
    session_id: Optional[str] = Query(None),
):
    """
    WebSocket endpoint for chat.
    Supports returning users via user_id and session resumption via session_id.

    Connect with: ws://host/ws/chat?user_id=xxx&session_id=yyy
    - user_id: persistent user identifier (stored in browser localStorage)
    - session_id: previous session to resume (optional)
    """
    await websocket.accept()

    # Generate or use provided IDs
    if not user_id:
        user_id = str(uuid.uuid4())
    if not session_id:
        session_id = str(uuid.uuid4())

    messages = await get_or_create_session(session_id, user_id)
    client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Send connection info with IDs for client storage
    await websocket.send_json({
        "type": "system",
        "content": f"Connected. Session: {session_id[:8]}",
        "session_id": session_id,
        "user_id": user_id,
    })

    try:
        while True:
            data = await websocket.receive_json()
            user_text = data.get("message", "").strip()
            if not user_text:
                continue

            messages.append({"role": "user", "content": user_text})

            await websocket.send_json({"type": "status", "content": "Thinking..."})

            try:
                reply = await run_agent_turn(
                    client, messages,
                    user_id=user_id,
                    session_id=session_id,
                )
                await websocket.send_json({"type": "assistant", "content": reply})
            except Exception as e:
                logger.error(f"Agent error in session {session_id[:8]}: {e}")
                await websocket.send_json({
                    "type": "error",
                    "content": "Something went wrong. Please try again.",
                })

    except WebSocketDisconnect:
        logger.info(f"Session {session_id[:8]} disconnected (user {user_id[:8]})")
        # Persist final state to Redis
        mem = get_memory()
        try:
            await mem.save_messages(session_id, messages)
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run("server:app", host=host, port=port, reload=False, log_level="info")
