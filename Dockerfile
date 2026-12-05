# Pinned base image -> reproducible build. The project has ZERO third-party runtime
# dependencies (standard library only), so nothing else can drift.
FROM python:3.11.9-slim-bookworm

ENV PYTHONPATH=/app/src \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY tests ./tests

# Default: full benchmark (~15 s). Override CMD to run tests: docker run <img> python -m unittest discover -s tests -t .
CMD ["python", "-m", "mm", "benchmark", "--out", "results"]
