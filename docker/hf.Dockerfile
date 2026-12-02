# syntax=docker/dockerfile:1
# Hugging Face Hub sync (`make hf-push` / `make hf-pull`): versions the checkpoints, runs and
# data volumes in the Hub repository of python/zai_hub/sync.py.
FROM python:3.12-slim-bookworm
RUN pip install --no-cache-dir "huggingface_hub>=1.0,<2"
COPY python/zai_hub /app/zai_hub
ENV PYTHONPATH=/app PYTHONUNBUFFERED=1
WORKDIR /app
ENTRYPOINT ["python", "-m", "zai_hub.sync"]
