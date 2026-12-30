# syntax=docker/dockerfile:1.6
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md /app/
COPY src/ /app/src/
RUN pip install --upgrade pip setuptools wheel \
    && pip install -e .

COPY configs/ /app/configs/
COPY data/ /app/data/

ENTRYPOINT ["python", "-m", "machine_failure.cli"]
CMD ["--help"]