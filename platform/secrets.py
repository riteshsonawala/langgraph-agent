"""Secret resolution via AWS Secrets Manager.

WHY THIS EXISTS
---------------
Secrets such as API keys must never be baked into images or checked
into source control.  This module provides a single function that
resolves any Settings field whose value starts with the ``sm://``
URI scheme by fetching the real value from AWS Secrets Manager at
startup.  In local-dev mode (when Secrets Manager is unreachable)
the placeholder value is left in place and a warning is logged so
the agent can still boot.
"""

from __future__ import annotations

import boto3
import structlog
from botocore.exceptions import BotoCoreError, ClientError

from platform.config import Settings

logger = structlog.get_logger(__name__)

SM_PREFIX = "sm://"


def resolve_secrets(settings: Settings) -> Settings:
    """Walk every Settings field and resolve ``sm://`` references.

    A value like ``sm://prod/langfuse-secret-key`` is looked up in
    AWS Secrets Manager under the secret name
    ``prod/langfuse-secret-key`` and the plain-text value replaces
    the reference on the Settings object.

    If Secrets Manager is unreachable the raw ``sm://`` string is
    left in place and a structured warning is emitted.  This allows
    the agent to start in environments where AWS is not configured
    (e.g. local Docker Compose).
    """
    try:
        client = boto3.client("secretsmanager", region_name=settings.aws_region)
    except (BotoCoreError, ClientError) as exc:
        logger.warning(
            "secrets.client_init_failed",
            error=str(exc),
            agent_name=settings.agent_name,
            environment=settings.environment,
        )
        return settings

    for field_name in settings.model_fields:
        value = getattr(settings, field_name)
        if not isinstance(value, str) or not value.startswith(SM_PREFIX):
            continue
        secret_id = value.removeprefix(SM_PREFIX)
        try:
            resp = client.get_secret_value(SecretId=secret_id)
            resolved = resp["SecretString"]
            object.__setattr__(settings, field_name, resolved)
            logger.info(
                "secrets.resolved",
                field=field_name,
                secret_id=secret_id,
                agent_name=settings.agent_name,
                environment=settings.environment,
            )
        except (BotoCoreError, ClientError, Exception) as exc:
            logger.warning(
                "secrets.resolve_failed",
                field=field_name,
                secret_id=secret_id,
                error=str(exc),
                agent_name=settings.agent_name,
                environment=settings.environment,
            )

    return settings