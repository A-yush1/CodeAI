# The CodeAI API: FastAPI, background workers, embedding model, git.
#
#   docker build -f docker/api.Dockerfile -t codeai-api .
#
# Two stages. The builder has pip and compiles wheels; the runtime receives
# only the finished virtualenv. Build tools never reach the image that runs.

ARG PYTHON_IMAGE=python:3.11-slim

# ---------------------------------------------------------------- builder
FROM ${PYTHON_IMAGE} AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# CPU-only PyTorch, installed before everything else. The default wheel on
# PyPI bundles the CUDA runtime — about 2.5 GB of GPU libraries a CPU server
# never loads. Installing the CPU build first means sentence-transformers
# finds torch already satisfied and never pulls the CUDA one.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install torch --index-url ${TORCH_INDEX_URL}

# Dependencies before source code, in separate layers. Docker caches each
# layer and reuses it until its inputs change: editing a .py file then
# rebuilds only the cheap COPY below, not the ten-minute pip install.
COPY requirements.txt .
RUN pip install -r requirements.txt

# ---------------------------------------------------------------- runtime
FROM ${PYTHON_IMAGE} AS runtime

# git: the crawler clones repositories. ca-certificates: HTTPS to GitHub,
# Groq and Hugging Face.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Never run as root. A process that parses code from arbitrary repositories
# should own nothing but its own data directory.
RUN useradd --create-home --uid 10001 codeai \
 && mkdir -p /data /models \
 && chown codeai:codeai /data /models

COPY --from=builder /opt/venv /opt/venv

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DATA_DIR=/data \
    DATABASE_PATH=/data/codeai.db \
    BM25_DIR=/data/bm25 \
    REPOS_DIR=/data/repos \
    HF_HOME=/models

WORKDIR /app
# Owned by root and only readable by the app user. The process can write its
# data and model directories and nothing else: code that parses untrusted
# repositories should not be able to modify itself. (An earlier version used
# --chown here; inspecting the running container showed the app user could
# write into /app/src.)
COPY src/ src/
USER codeai

# Optionally bake the models into the image: bigger image, but a container
# that starts with no network access and no first-request download.
# Otherwise they download on first use into the /models volume, once.
ARG PRELOAD_MODELS=false
RUN if [ "$PRELOAD_MODELS" = "true" ]; then python -c "\
from sentence_transformers import CrossEncoder, SentenceTransformer; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"; fi

EXPOSE 8000

# Liveness only: /health checks nothing external, so a Qdrant blip does not
# make Docker restart a perfectly healthy API. Python, because the slim
# image has no curl.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"]

# One process. The job workers are threads inside it, the rate limiter is
# in its memory, and SQLite wants one writer process. Scaling out means
# Postgres for the queue and Redis for limits first — then more replicas.
CMD ["uvicorn", "codeai.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
