"""
Memory Module — Redis-backed persistent memory for cross-session user context.

Stores user preferences, facts, prior decisions, conversation history,
and workflow state so the agent can resume without starting over.
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Optional

import redis.asyncio as aioredis

logger = logging.getLogger("moblio.memory")

# Key prefixes
PFX_SESSION = "moblio:session:"        # conversation messages
PFX_USER = "moblio:user:"              # user profile & preferences
PFX_FACTS = "moblio:facts:"            # learned facts about user
PFX_DECISIONS = "moblio:decisions:"    # prior plan recommendations
PFX_WORKFLOW = "moblio:workflow:"      # multi-step workflow state

SESSION_TTL = 60 * 60 * 24 * 30       # 30 days
USER_TTL = 60 * 60 * 24 * 365         # 1 year


class RedisMemory:
    """Persistent memory store backed by Redis."""

    def __init__(self, redis_url: Optional[str] = None):
        self.redis_url = redis_url or os.getenv(
            "REDIS_URL",
            "redis://default:zAkC226T7so0LqRIKZkMSOMp3eaAOCKl@redis-11136.c12.us-east-1-4.ec2.cloud.redislabs.com:11136/0"
        )
        self._pool: Optional[aioredis.Redis] = None

    async def _get_redis(self) -> aioredis.Redis:
        if self._pool is None:
            self._pool = aioredis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_connect_timeout=5,
                retry_on_timeout=True,
            )
        return self._pool

    async def ping(self) -> bool:
        try:
            r = await self._get_redis()
            return await r.ping()
        except Exception as e:
            logger.error(f"Redis ping failed: {e}")
            return False

    # ── Session Messages ─────────────────────────────────────────────

    async def save_messages(self, session_id: str, messages: list[dict]):
        """Persist conversation messages for a session."""
        r = await self._get_redis()
        key = f"{PFX_SESSION}{session_id}"
        # Store as JSON list; only keep last 100 messages
        trimmed = messages[-100:]
        await r.set(key, json.dumps(trimmed, default=str), ex=SESSION_TTL)

    async def load_messages(self, session_id: str) -> Optional[list[dict]]:
        """Load conversation messages for a session."""
        r = await self._get_redis()
        key = f"{PFX_SESSION}{session_id}"
        data = await r.get(key)
        if data:
            return json.loads(data)
        return None

    # ── User Profile & Preferences ───────────────────────────────────

    async def save_user_profile(self, user_id: str, profile: dict):
        """Store user profile (carrier, plan, lines, preferences)."""
        r = await self._get_redis()
        key = f"{PFX_USER}{user_id}"
        profile["updated_at"] = datetime.now(timezone.utc).isoformat()
        await r.set(key, json.dumps(profile), ex=USER_TTL)

    async def load_user_profile(self, user_id: str) -> Optional[dict]:
        """Retrieve user profile."""
        r = await self._get_redis()
        key = f"{PFX_USER}{user_id}"
        data = await r.get(key)
        if data:
            return json.loads(data)
        return None

    async def update_user_preference(self, user_id: str, field: str, value: Any):
        """Update a single field in the user profile."""
        profile = await self.load_user_profile(user_id) or {}
        profile[field] = value
        await self.save_user_profile(user_id, profile)

    # ── Facts ────────────────────────────────────────────────────────

    async def add_fact(self, user_id: str, fact: str, category: str = "general"):
        """Store a learned fact about the user."""
        r = await self._get_redis()
        key = f"{PFX_FACTS}{user_id}"
        facts = await self.load_facts(user_id)
        facts.append({
            "fact": fact,
            "category": category,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        # Keep last 50 facts
        facts = facts[-50:]
        await r.set(key, json.dumps(facts), ex=USER_TTL)

    async def load_facts(self, user_id: str) -> list[dict]:
        """Retrieve all stored facts about the user."""
        r = await self._get_redis()
        key = f"{PFX_FACTS}{user_id}"
        data = await r.get(key)
        if data:
            return json.loads(data)
        return []

    # ── Decisions (Prior Recommendations) ────────────────────────────

    async def save_decision(self, user_id: str, decision: dict):
        """Store a plan recommendation/decision."""
        r = await self._get_redis()
        key = f"{PFX_DECISIONS}{user_id}"
        decisions = await self.load_decisions(user_id)
        decision["timestamp"] = datetime.now(timezone.utc).isoformat()
        decisions.append(decision)
        decisions = decisions[-20:]  # keep last 20
        await r.set(key, json.dumps(decisions), ex=USER_TTL)

    async def load_decisions(self, user_id: str) -> list[dict]:
        """Retrieve prior decisions/recommendations."""
        r = await self._get_redis()
        key = f"{PFX_DECISIONS}{user_id}"
        data = await r.get(key)
        if data:
            return json.loads(data)
        return []

    # ── Workflow State ───────────────────────────────────────────────

    async def save_workflow(self, session_id: str, state: dict):
        """Save multi-step workflow state for resumption."""
        r = await self._get_redis()
        key = f"{PFX_WORKFLOW}{session_id}"
        state["saved_at"] = datetime.now(timezone.utc).isoformat()
        await r.set(key, json.dumps(state, default=str), ex=SESSION_TTL)

    async def load_workflow(self, session_id: str) -> Optional[dict]:
        """Load workflow state for resumption."""
        r = await self._get_redis()
        key = f"{PFX_WORKFLOW}{session_id}"
        data = await r.get(key)
        if data:
            return json.loads(data)
        return None

    # ── Context Builder ──────────────────────────────────────────────

    async def build_context(self, user_id: str) -> str:
        """Build a context string from all stored memory for injection into system prompt."""
        parts = []

        profile = await self.load_user_profile(user_id)
        if profile:
            parts.append("[USER PROFILE]")
            for k, v in profile.items():
                if k != "updated_at":
                    parts.append(f"  {k}: {v}")

        facts = await self.load_facts(user_id)
        if facts:
            parts.append("\n[KNOWN FACTS]")
            for f in facts[-10:]:  # inject last 10 facts
                parts.append(f"  - {f['fact']} ({f.get('category', 'general')})")

        decisions = await self.load_decisions(user_id)
        if decisions:
            parts.append("\n[PRIOR RECOMMENDATIONS]")
            for d in decisions[-3:]:  # inject last 3 decisions
                summary = d.get("summary", json.dumps(d, default=str)[:200])
                ts = d.get("timestamp", "unknown")
                parts.append(f"  - [{ts[:10]}] {summary}")

        if not parts:
            return ""

        return "\n".join(parts)

    # ── Cleanup ──────────────────────────────────────────────────────

    async def close(self):
        if self._pool:
            await self._pool.aclose()
            self._pool = None


# Module-level singleton
_memory: Optional[RedisMemory] = None


def get_memory() -> RedisMemory:
    global _memory
    if _memory is None:
        _memory = RedisMemory()
    return _memory
