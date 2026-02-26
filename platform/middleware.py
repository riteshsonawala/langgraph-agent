"""ASGI middleware for cross-cutting HTTP concerns.

WHY THIS EXISTS
---------------
The platform requires every response to carry an ``X-Request-ID`` header
so that support engineers and automated tooling can correlate a user-visible
request with backend traces, logs, and metrics.  A CORS middleware is also
applied so browser-based dashboards can call agent endpoints directly during
development.

Tenant teams should not need to modify this file.
"""

from __future__ import annotations

import uuid

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Inject a unique ``X-Request-ID`` header into every HTTP response.

    If the incoming request already carries the header (e.g. from an
    upstream API gateway), the existing value is preserved and echoed
    back.  Otherwise a new UUID-4 is generated.
    """

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        # Stash on request state so endpoint handlers can access it.
        request.state.request_id = request_id

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response