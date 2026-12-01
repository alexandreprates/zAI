# Hugging Face Space image: zai-server in read-only mode with the viewer and the published
# replays, models and metrics baked in. Built from the Space repository root, which
# `space/publish.sh` fills with this file, the Space README and the server/viewer sources.
FROM node:22.12.0-bookworm-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
RUN npm run build

FROM rust:1.88-bookworm AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates crates
COPY proto proto
RUN cargo build --release --locked -p zai-server \
    && cp target/release/zai-server /usr/local/bin/zai-server

# Server data (`data/` of the checkpoints repository), pinned to one revision so a rebuild
# serves the same replays.
FROM python:3.12-slim-bookworm AS data
ARG DATA_REPO=alexandreprates/zAI-checkpoints
ARG DATA_REVISION=f4e094650ebbd12cd014ef80da48fa2ab571cf25
RUN pip install --no-cache-dir "huggingface_hub>=1.0"
RUN hf download "$DATA_REPO" --revision "$DATA_REVISION" --include "data/*" --local-dir /dl

FROM debian:bookworm-slim
# Spaces run the container as UID 1000.
RUN useradd --create-home --uid 1000 zai
COPY --from=builder /usr/local/bin/zai-server /usr/local/bin/zai-server
COPY --from=web /web/dist /app/web
COPY --from=data --chown=zai /dl/data /data
ENV ZAI_DATA_DIR=/data \
    ZAI_WEB_DIR=/app/web \
    ZAI_HTTP_ADDR=0.0.0.0:8080 \
    ZAI_GRPC_ADDR=127.0.0.1:50051 \
    ZAI_READ_ONLY=1
USER zai
EXPOSE 8080
ENTRYPOINT ["zai-server"]
