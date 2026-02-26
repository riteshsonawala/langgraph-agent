"""Typed configuration with a strict priority chain.

WHY THIS EXISTS
---------------
Every agent in the platform must expose a deterministic, auditable
configuration.  The priority order ensures that infrastructure-level
overrides (AWS Parameter Store) win over developer convenience (.env),
which prevents "works on my machine" drift between environments.

PRIORITY (highest → lowest)
1. AWS Systems Manager Parameter Store  /{env}/{agent_name}/<key>
2. Environment variables
3. .env file (loaded by pydantic-settings)
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import boto3
import structlog
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load .env file early so that Pydantic can see the values as fallback.
load_dotenv()

logger = structlog.get_logger(__name__)


class Settings(BaseSettings):
    """All required runtime configuration for a platform agent.

    Fields are populated from environment variables (case-insensitive).
    After construction call :meth:`overlay_parameter_store` to apply
    the highest-priority AWS overrides.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Agent identity ---
    agent_name: str = Field(description="Unique agent identifier matching manifest.yaml")
    agent_version: str = Field(default="0.1.0", description="Semantic version")
    environment: str = Field(default="dev", description="Deployment tier: dev | uat | prod")

    # --- Platform URLs ---
    registry_url: str = Field(description="Base URL of the agent registry")
    gateway_url: str = Field(description="LLM gateway base URL for proxied model calls")

    # --- Langfuse / Tracing ---
    langfuse_host: str = Field(description="Langfuse server URL for OTLP export")
    langfuse_public_key: str = Field(description="Langfuse public ingestion key")
    langfuse_secret_key: str = Field(description="Langfuse secret ingestion key")

    # --- AWS ---
    aws_region: str = Field(default="us-east-1")
    aws_account_id: str = Field(default="")

    # --- Logging ---
    log_level: str = Field(default="INFO")

    def overlay_parameter_store(self) -> "Settings":
        """Fetch parameters from AWS SSM and overlay them onto self.

        Keys in Parameter Store are expected at the path
        ``/{environment}/{agent_name}/{field_name}``  (lower-case,
        underscores).  Only fields that already exist on ``Settings``
        are accepted; unknown keys are silently ignored.

        If SSM is unreachable (missing credentials, network error) the
        method logs a warning and returns ``self`` unchanged so the
        agent can still start in local-dev mode.
        """
        prefix = f"/{self.environment}/{self.agent_name}/"
        try:
            ssm = boto3.client("ssm", region_name=self.aws_region)
            paginator = ssm.get_paginator("get_parameters_by_path")
            for page in paginator.paginate(Path=prefix, WithDecryption=True):
                for param in page.get("Parameters", []):
                    # Strip the prefix to get the field name.
                    key = param["Name"].removeprefix(prefix).lower()
                    if key in self.model_fields:
                        object.__setattr__(self, key, param["Value"])
                        logger.info(
                            "config.parameter_store.override",
                            key=key,
                            agent_name=self.agent_name,
                            environment=self.environment,
                        )
        except (BotoCoreError, ClientError, Exception) as exc:
            # Graceful degradation: log and continue with env/dotenv values.
            logger.warning(
                "config.parameter_store.unavailable",
                error=str(exc),
                prefix=prefix,
                agent_name=self.agent_name,
                environment=self.environment,
            )
        return self

    def redacted(self) -> dict:
        """Return the full config dict with secret values replaced by ``***``.

        Any field whose name contains ``secret``, ``key``, or ``password``
        is considered sensitive.
        """
        sensitive_fragments = {"secret", "key", "password", "token"}
        out: dict = {}
        for name, value in self:
            if any(frag in name.lower() for frag in sensitive_fragments):
                out[name] = "***"
            else:
                out[name] = value
        return out


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton accessor — builds, overlays Parameter Store, and caches."""
    settings = Settings()  # type: ignore[call-arg]
    settings.overlay_parameter_store()
    return settings