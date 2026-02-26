"""GET /threads — active LangGraph conversation threads."""

from __future__ import annotations

from fastapi import APIRouter

from agent.graph import get_active_threads

router = APIRouter()


@router.get("/threads")
async def threads() -> list[dict]:
    active = get_active_threads()
    return list(active.values())