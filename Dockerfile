# Multi-arch (Apple Silicon arm64 & Intel/AMD x86_64) isolated sandbox for MAGNETO
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    MPLBACKEND=Agg

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libhdf5-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /workspace/requirements.txt

COPY . /workspace

WORKDIR /workspace/Dataset2Image

# Default command runs the quick synthetic smoke test (Image Encoding -> ACGAN -> 2D CNN)
CMD ["python", "main.py", "--demo"]
