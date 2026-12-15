# ------------------------------------------------------------------
# Step 23 — containerised RAG application (API + web UI)
#   docker compose up --build            (recommended: applies the runtime hardening)
#   docker build -t data-intelligence-rag .
# ------------------------------------------------------------------
# Base image pinned by digest, not just tag, so rebuilds are reproducible (SUP-05).
# Update with:  docker buildx imagetools inspect python:3.12-slim
# BASE_IMAGE lets CI pull the same digest from the ECR Public mirror of Docker
# Official Images (public.ecr.aws/docker/library/...) to avoid Docker Hub rate limits.
ARG BASE_IMAGE=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    XDG_CACHE_HOME=/tmp/.cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    TORCH_HOME=/tmp/torch

# ffmpeg: video/audio ingestion · libgl/glib: image libraries used by torchvision/Pillow
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Every package pinned to an exact version AND hash (pip enforces --require-hashes
# automatically when hashes are present). CPU-only PyTorch keeps the image ~3 GB smaller.
COPY requirements.txt .
RUN pip install --require-hashes --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Bake every Hugging Face model into the image at its pinned commit, so containers
# start without network downloads (HF_HUB_OFFLINE=1 at runtime) and can run on a
# read-only filesystem.
COPY configs ./configs
COPY src/utils ./src/utils
RUN python -c "import sys; sys.path.insert(0, '.'); \
from src.utils.hf_models import hf_revision, pretrained_kwargs as kw; \
from sentence_transformers import CrossEncoder; \
from transformers import AutoImageProcessor, TableTransformerForObjectDetection, BlipProcessor, BlipForConditionalGeneration; \
m = 'cross-encoder/ms-marco-MiniLM-L-6-v2'; CrossEncoder(m, revision=hf_revision(m)); \
[(AutoImageProcessor.from_pretrained(t, **kw(t)), TableTransformerForObjectDetection.from_pretrained(t, **kw(t))) \
 for t in ('microsoft/table-transformer-detection', 'microsoft/table-transformer-structure-recognition')]; \
b = 'Salesforce/blip-image-captioning-base'; BlipProcessor.from_pretrained(b, **kw(b)); \
BlipForConditionalGeneration.from_pretrained(b, **kw(b))"
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY backend ./backend
COPY frontend ./frontend
COPY src ./src
COPY main.py ./

# Models in /app/.cache stay root-owned and world-readable: chown -R would copy the
# whole 2.3 GB model layer again, and nothing writes there at runtime (offline mode).
RUN useradd --create-home --uid 1000 appuser \
 && mkdir -p /app/data /app/logs \
 && chown appuser:appuser /app/data /app/logs
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
