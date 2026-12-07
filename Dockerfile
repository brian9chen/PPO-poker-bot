# Generated with OpenAI Codex; see ATTRIBUTION.md.
FROM python:3.12.12-slim-bookworm

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    POKER_TORCH_THREADS=1 \
    POKER_MAX_SESSIONS=10 \
    POKER_SESSION_TTL_SECONDS=1800 \
    POKER_MODEL_PATH=models/trained_policy.pt \
    POKER_MODEL_SHA256=70301d4776380582276c5f6b1328bf8889ba71f9549c98b0bb480dc5fc7dc67d

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY models/trained_policy.pt ./models/trained_policy.pt
COPY scripts/build_backend.sh ./scripts/build_backend.sh
RUN bash scripts/build_backend.sh

CMD ["python", "-m", "poker_bot.api", "--host", "0.0.0.0"]
