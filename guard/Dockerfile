FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1 MODEL_DIR=/models HF_HOME=/models/hf-cache
WORKDIR /app
# change 0046: docker-compose.gpu.yml builds with REQUIREMENTS=requirements-gpu.txt (onnxruntime-gpu and its CUDA libraries)
ARG REQUIREMENTS=requirements.txt
COPY requirements*.txt ./
RUN pip install -r ${REQUIREMENTS}
# onnxruntime 1.32 reports usage to Microsoft (1DS telemetry) unless this is set (change 0046)
ENV ORT_DISABLE_TELEMETRY=1
COPY . .
RUN useradd --system --uid 10001 guard && mkdir -p /models && chown -R guard /app /models
USER guard
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=40 --start-period=30s \
  CMD python -c "import json, urllib.request; r = json.load(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)); exit(0 if r['status'] == 'ok' else 1)"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
