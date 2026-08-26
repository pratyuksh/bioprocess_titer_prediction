FROM ghcr.io/astral-sh/uv:python3.9-bookworm-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"


# Install project dependencies from uv.lock file
# exclude dev dependencies and root project package
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy code, model, config and install root project package
COPY src/ ./src/
COPY bin/ ./bin/
COPY config/ ./config/
RUN uv sync --frozen --no-dev

# Expose port for inference service
EXPOSE 8000

# Launch FastAPI app
CMD ["uvicorn", "dhcc_api.app:app", "--host", "0.0.0.0", "--port", "8000"]
