# Generated with OpenAI Codex; see ATTRIBUTION.md.
FROM python:3.12.12-slim-bookworm

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    POKER_TORCH_THREADS=1 \
    POKER_MAX_SESSIONS=10 \
    POKER_SESSION_TTL_SECONDS=1800 \
    POKER_MODEL_PATH=models/recovery_policy.pt \
    POKER_MODEL_SHA256=817f0a12058742970e98579143626db870dff306dd24d490940e500dc315f8b5

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY models/recovery_policy.pt ./models/recovery_policy.pt
COPY scripts/deployment/build_backend.sh ./scripts/deployment/build_backend.sh
RUN bash scripts/deployment/build_backend.sh

CMD ["python", "-m", "poker_bot.api", "--host", "0.0.0.0"]
