"""GET /capabilities — machine-readable capability descriptors."""

from __future__ import annotations

from pathlib import Path

import yaml
from fastapi import APIRouter

router = APIRouter()


@router.get("/capabilities")
async def capabilities() -> list[dict]:
    manifest_path = Path(__file__).resolve().parent.parent.parent / "manifest.yaml"
    with open(manifest_path, "r") as fh:
        manifest = yaml.safe_load(fh)

    caps = manifest.get("capabilities", [])
    return [
        {
            "slug": cap.get("slug", ""),
            "description": cap.get("description", ""),
            "input_schema": cap.get("input_schema", {}),
            "output_schema": cap.get("output_schema", {}),
        }
        for cap in caps
    ]