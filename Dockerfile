# Image de l'API FastAPI (agent LangGraph + index hybride).
#   docker compose up --build          # API + interface (voir docker-compose.yml)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# PyTorch CPU d'abord : sans ça, sentence-transformers tire la version CUDA (plusieurs Go).
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install torch --index-url ${TORCH_INDEX_URL}

COPY requirements.txt .
RUN pip install -r requirements.txt

# Paquets des fournisseurs LLM (LLM_PROVIDER dans .env) : OpenAI est déjà dans requirements.txt.
ARG LLM_PACKAGES="langchain-groq langchain-mistralai"
RUN pip install ${LLM_PACKAGES}

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/download_financebench.py ./data/download_financebench.py
RUN pip install --no-deps -e .

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "fri.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
