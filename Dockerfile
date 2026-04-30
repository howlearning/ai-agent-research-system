# Dockerfile for AI Agent Research System
FROM python:3.10-slim

LABEL maintainer="AI Agent Research Team"
LABEL description="AI Agent driven research and engineering development system"

# Set working directory
WORKDIR /app

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency files
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source code
COPY src/ ./src/
COPY configs/ ./configs/
COPY setup.py .
COPY README.md .

# Create non-root user
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Create necessary runtime directories
RUN mkdir -p logs generated_code experiments research analysis data

# Expose API port
EXPOSE 8000

# Default command: start API server
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
