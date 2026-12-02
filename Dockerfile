FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    USE_TF=0 \
    TRANSFORMERS_NO_TF=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    HF_HOME=/app/.cache/huggingface \
    CHROMA_DB_PATH=/app/data/chroma_db \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

# Install CPU-only PyTorch first to avoid multi-GB CUDA dependencies
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

COPY backend /app/backend
COPY frontend /app/frontend

# Pre-download embedding & cross-encoder models so container startup is fast
WORKDIR /app/backend
RUN python -c "from vector_store import get_embeddings, get_reranker; get_embeddings(); get_reranker()" \
    && mkdir -p /app/data/chroma_db

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health', timeout=3)"

CMD ["python", "main.py"]
