# ============================================================
# Multi-stage build for the LangGraph agent
# ============================================================

# --------------- builder stage ---------------
FROM python:3.12-slim AS builder

RUN pip install --no-cache-dir poetry==1.8.4

WORKDIR /build
COPY pyproject.toml poetry.lock* ./

# Export dependencies to requirements.txt so the final image
# does not need Poetry at runtime.
RUN poetry export --without-hashes -f requirements.txt -o requirements.txt

COPY . .

# --------------- final stage ---------------
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1

# Run as non-root for security.
RUN groupadd --gid 1000 app && \
    useradd --uid 1000 --gid app --create-home app

WORKDIR /app

COPY --from=builder /build/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --from=builder /build/ ./

RUN chown -R app:app /app
USER app

EXPOSE 8080

CMD ["uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "8080"]
