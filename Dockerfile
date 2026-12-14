# RBI Regulatory RAG Agent - Streamlit app image.
# Azure version: retrieval uses Azure AI Search, so no index is built into the image. Settings and keys
# (VECTOR_BACKEND, AZURE_SEARCH_*, GROQ_API_KEY ...) are passed by Azure Container Apps at runtime.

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

# Azure: index lives in Azure AI Search; only the 6 indexed PDFs are copied for the Documents tab.
# Copied from regulatory_corpus (in git) by prefix 01, 02, 04, 05, 06, 08, so the CI build can find them.
COPY regulatory_corpus/0[124568]_*.pdf ./regulatory_corpus/

COPY app.py ./

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
