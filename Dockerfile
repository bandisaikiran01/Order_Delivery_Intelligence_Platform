# Zomato Order Intelligence API. Build from the repository root:  docker build -t zomato-api .
# Match the Python minor version to the one in the requirements header (the models were pickled with it).
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first: this layer is cached until the requirements file changes. The image installs the pinned runtime subset
# (requirements-api.txt, made by scripts/make_requirements.py from the same pins as requirements.txt); the full list adds
# torch and the retrieval stack, which would make the image over 10 GB.
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Code, saved models and the data files the service reads (data/restaurants.csv is used by build_features).
COPY . .

# Run as a non-root user; logs/ is where the prediction log is written.
RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app/logs
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]