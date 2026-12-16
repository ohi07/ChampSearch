FROM python:3.11-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HOME=/home/champsearch XDG_CACHE_HOME=/home/champsearch/.cache \
    HF_HOME=/home/champsearch/.cache/huggingface \
    FASTEMBED_CACHE_PATH=/home/champsearch/.cache/fastembed
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 libxcb1 && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 champsearch \
    && install -d -o champsearch -g champsearch /home/champsearch/.cache
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN python -m pip install --no-cache-dir ".[ml]" && python -m pip check
USER champsearch
EXPOSE 8000
CMD ["uvicorn","champsearch.api.app:app","--host","0.0.0.0","--port","8000","--workers","1"]
