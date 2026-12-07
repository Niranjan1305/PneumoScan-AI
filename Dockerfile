# Production Dockerfile for PneumoScan AI Backend
FROM python:3.11-slim

WORKDIR /app

# Install essential system libraries for OpenCV and medical imaging
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy backend requirements
COPY requirements-backend.txt /app/

# Install CPU-optimized PyTorch and production dependencies
RUN pip install --no-cache-dir -r requirements-backend.txt

# Copy application codebase and necessary runtime assets
COPY app /app/app
COPY configs /app/configs
COPY demo_samples /app/demo_samples
COPY results /app/results
COPY models /app/models

EXPOSE 8000

# Container healthcheck
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
