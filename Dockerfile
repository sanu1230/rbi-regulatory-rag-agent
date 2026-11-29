# RBI Regulatory RAG Agent - Streamlit app image.
# Self-contained: the image builds its own search index from the corpus PDFs at build time, so it can be
# built anywhere from the repository alone (GitHub Actions, a laptop, a cloud builder). No local cache needed.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf

WORKDIR /app

# CPU-only PyTorch first: a much smaller image than the default CUDA build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt pyproject.toml README.md ./
RUN pip install -r requirements.txt

# Editable install keeps config.py's project-root paths (cache/, regulatory_corpus/) pointing at /app.
COPY src ./src
RUN pip install --no-deps -e .

# Download the embedding model at build time, not on first request.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

# Build the index (ingest -> chunk -> embed -> ChromaDB -> manifest) inside the image.
# No LLM or API key is used here. Intermediate caches are removed afterwards to keep the image smaller.
COPY regulatory_corpus ./regulatory_corpus
RUN python -m rbi_regulatory_rag_agent.indexing_pipeline --force \
    && rm -f cache/ingest_cache.json cache/chunks_cache_*.json cache/embeddings_cache_*.json

COPY app.py ./

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
