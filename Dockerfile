# Multi-stage Docker build for demand forecasting ML application

# Stage 1: Base image with Python and system dependencies
FROM python:3.9-slim as base

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/*

# Stage 2: Dependencies installation
FROM base as dependencies

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Stage 3: Application setup
FROM dependencies as application

# Create non-root user for security
RUN useradd -m -u 1000 mluser && chown -R mluser:mluser /app
USER mluser

# Copy application code
COPY --chown=mluser:mluser . .

# Create necessary directories
RUN mkdir -p data models logs plots

# Set environment variables
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1
ENV TF_CPP_MIN_LOG_LEVEL=2

# Expose port for API
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command - can be overridden
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]

# Stage 4: Training image (optional)
FROM application as training

# Switch back to root for training setup
USER root

# Install additional training dependencies if needed
RUN pip install --no-cache-dir jupyter notebook

# Create training entrypoint
COPY --chown=mluser:mluser scripts/train_entrypoint.sh /app/train_entrypoint.sh
RUN chmod +x /app/train_entrypoint.sh

USER mluser

# Training command
CMD ["/app/train_entrypoint.sh"]
