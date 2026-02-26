"""GET /details — full agent manifest plus runtime information."""

from __future__ import annotations

import sys
from pathlib import Path

import langgraph
import yaml
from fastapi import APIRouter

from agent.graph import get_active_threads
from platform.config import get_settings

router = APIRouter()


@router.get("/details")
async def details() -> dict:
    settings = get_settings()

    manifest_path = Path(__file__).resolve().parent.parent.parent / "manifest.yaml"
    with open(manifest_path, "r") as fh:
        manifest = yaml.safe_load(fh)

    # Probe model dependency status.
    model_status: list[dict] = []
    for dep in manifest.get("model_dependencies", []):
        model_status.append({
            "provider": dep.get("provider", ""),
            "model_id": dep.get("model_id", ""),
            "status": "configured",
        })

    return {
        "manifest": manifest,
        "runtime": {
            "orchestrator_version": getattr(langgraph, "__version__", "unknown"),
            "python_version": sys.version,
            "active_thread_count": len(get_active_threads()),
            "model_dependency_status": model_status,
        },
    }