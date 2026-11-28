FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install deps first for better caching
RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

# Code + model
COPY electricity/ ./electricity/
COPY results/rnn_model.keras ./results/rnn_model.keras

RUN useradd -m -u 10001 app && chown -R app /app
USER app

EXPOSE 8080

# Start FastAPI; use Cloud Run's $PORT or 8080 locally
CMD ["sh","-c","uv run --no-sync uvicorn electricity.api:app --host 0.0.0.0 --port ${PORT:-8080}"]
