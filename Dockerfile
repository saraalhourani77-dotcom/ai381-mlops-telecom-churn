# ---------- Stage 1: train the model and run the promotion gate ----------
FROM python:3.11-slim AS trainer

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so Docker can cache this layer
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/

# If the model fails the promotion gate (f1 < 0.70), train.py exits with
# code 1 and the image build stops here.
RUN python src/train.py


# ---------- Stage 2: small runtime image that only serves the API ----------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Run as a non-root user
RUN useradd --create-home --uid 10001 appuser

COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY --chown=appuser:appuser src/ src/
# Only the promoted model is copied from the training stage
COPY --from=trainer --chown=appuser:appuser /app/models/ models/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)" || exit 1

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
