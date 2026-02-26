"""GET /config — current resolved configuration with secrets redacted."""

from __future__ import annotations

from fastapi import APIRouter

from platform.config import get_settings

router = APIRouter()


@router.get("/config")
async def config() -> dict:
    settings = get_settings()
    return settings.redacted()
