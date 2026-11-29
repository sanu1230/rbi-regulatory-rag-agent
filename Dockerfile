# RBI Regulatory RAG Agent - Streamlit app image.
# The prebuilt index (cache/vector_store + manifest), the corpus PDFs and the embedding model are baked in,
# so the container starts without re-indexing or downloading anything.
# Build the index locally first:  python -m rbi_regulatory_rag_agent.indexing_pipeline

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

COPY app.py ./
COPY regulatory_corpus ./regulatory_corpus
COPY cache/vector_store ./cache/vector_store
COPY cache/pipeline_run_manifest.json ./cache/pipeline_run_manifest.json

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
