# --------- Cats vs Dogs inference service (M2 containerization) ---------
# Build context is the repo root:  docker build -f docker/Dockerfile -t cats-dogs:latest .
FROM python:3.12-slim

# System deps for pillow / torch runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first (small image), then the rest.
COPY requirements.txt .
RUN pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.13.0 torchvision==0.28.0 \
    && pip install --no-cache-dir \
        numpy==2.4.4 pillow==12.1.1 pyyaml==6.0.3 \
        fastapi==0.140.0 "uvicorn[standard]==0.51.0" \
        python-multipart==0.0.32 pydantic==2.13.4 \
        prometheus-client==0.26.0

# Copy source, app and the trained model artifacts.
COPY src ./src
COPY app ./app
COPY models ./models
COPY params.yaml .

ENV MODEL_PATH=models/model.pt \
    METADATA_PATH=models/metadata.json \
    PYTHONUNBUFFERED=1

EXPOSE 8000

# Container-level healthcheck hits the /health endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
