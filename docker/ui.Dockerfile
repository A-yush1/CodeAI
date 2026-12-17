# The Streamlit UI. It is only an HTTP client of the API, so this image has
# no PyTorch, no models and no database: two packages and one directory.
#
#   docker build -f docker/ui.Dockerfile -t codeai-ui .

ARG PYTHON_IMAGE=python:3.11-slim
FROM ${PYTHON_IMAGE}

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 10001 codeai
WORKDIR /app

COPY ui/requirements.txt .
RUN pip install -r requirements.txt

# Root-owned and read-only to the app user, as in the API image.
COPY ui/ .
USER codeai

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).status == 200 else 1)"]

CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
