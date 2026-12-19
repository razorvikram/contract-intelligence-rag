FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE=/opt/fastembed \
    EMBED_BACKEND=onnx \
    LLM_PROVIDER=groq \
    PORT=8000

WORKDIR /app

# No PyTorch: embeddings run on ONNX Runtime (fastembed). The image is ~1 GB smaller than the
# sentence-transformers + CPU-torch build, which is what dominates a scale-to-zero cold start.
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Bake the embedding model into the image: no download on cold start, works offline.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2', cache_dir='/opt/fastembed')"

COPY contract_engine.py llm_client.py app.py ./
COPY static ./static
COPY Apple_contract.pdf google_terms_of_service_en_in.pdf ./samples/

RUN useradd --create-home appuser && chown -R appuser /app /opt/fastembed
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT} --workers 1"]
