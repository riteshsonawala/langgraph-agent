"""GET /ready — deep readiness check."""

from __future__ import annotations

import httpx
import structlog
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from platform.config import get_settings
from platform.registry import is_registered

router = APIRouter()
logger = structlog.get_logger(__name__)


@router.get("/ready")
async def ready() -> JSONResponse:
    settings = get_settings()
    checks: dict[str, bool] = {}
    details: dict[str, str] = {}

    # 1. Registry reachable
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            resp = await client.get(f"{settings.registry_url}/")
            checks["registry_reachable"] = resp.status_code < 500
    except Exception as exc:
        checks["registry_reachable"] = False
        details["registry_reachable"] = str(exc)

    # 2. Secrets loaded (no unresolved sm:// references remain)
    unresolved = [
        f for f in settings.model_fields
        if isinstance(getattr(settings, f), str) and getattr(settings, f).startswith("sm://")
    ]
    checks["secrets_loaded"] = len(unresolved) == 0
    if unresolved:
        details["secrets_loaded"] = f"unresolved fields: {', '.join(unresolved)}"

    # 3. Model endpoint reachable (gateway URL)
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            resp = await client.get(settings.gateway_url)
            # Any non-5xx response counts — the gateway may return 404 for GET.
            checks["model_endpoint_reachable"] = resp.status_code < 500
    except Exception as exc:
        checks["model_endpoint_reachable"] = False
        details["model_endpoint_reachable"] = str(exc)

    all_ok = all(checks.values())
    body = {
        "status": "ready" if all_ok else "not_ready",
        "checks": checks,
    }
    if details:
        body["details"] = details

    return JSONResponse(content=body, status_code=200 if all_ok else 503)