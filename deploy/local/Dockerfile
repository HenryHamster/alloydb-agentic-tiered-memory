# Memory service image. Build context is the repository root (see docker-compose.yml).
FROM python:3.11-slim-bookworm
RUN pip install --no-cache-dir "uv==0.9.7"
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
RUN uv sync --frozen --no-dev --no-install-project --extra service --extra anthropic --extra openai
COPY . .
RUN uv sync --frozen --no-dev --extra service --extra anthropic --extra openai
EXPOSE 8765
CMD ["/app/.venv/bin/python", "-m", "memory_service", "--host", "0.0.0.0", "--port", "8765"]
