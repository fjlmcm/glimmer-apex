# syntax=docker/dockerfile:1

ARG CUDA_VERSION=13.0.1
ARG UBUNTU_VERSION=24.04
# BUILD_MODE:
#   - "source"   (default): compile CUDA + Rust from local source (sm_80,86,89,90,120a)
#   - "prebuilt": fetch & SHA-256 verify the official GitHub Release binary (~10s build)
ARG BUILD_MODE=source

FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS source-builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    pkg-config \
 && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

ARG LOOPY_CUDA_ARCHS=80,86,89,90,120a
ENV LOOPY_CUDA_ARCHS=${LOOPY_CUDA_ARCHS}

WORKDIR /src
COPY . .
RUN cargo build --release --locked --features cuda --bin loopy \
 && strip target/release/loopy \
 && install -Dm755 target/release/loopy /out/loopy

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION} AS prebuilt-builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gzip \
 && rm -rf /var/lib/apt/lists/*

ARG PREBUILT_TAG=latest
WORKDIR /tmp/fetch
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN set -euo pipefail; \
    if [ "${PREBUILT_TAG}" = "latest" ]; then \
      BASE_URL="https://github.com/fjlmcm/glimmer-apex/releases/latest/download"; \
    else \
      BASE_URL="https://github.com/fjlmcm/glimmer-apex/releases/download/${PREBUILT_TAG}"; \
    fi; \
    curl -fsSL -H "Cache-Control: no-cache" --retry 4 -o loopy-linux-x64.gz "${BASE_URL}/loopy-linux-x64.gz"; \
    curl -fsSL -H "Cache-Control: no-cache" --retry 4 -o SHA256SUMS.txt "${BASE_URL}/SHA256SUMS.txt"; \
    grep -E "[[:space:]]loopy-linux-x64\.gz$" SHA256SUMS.txt | sha256sum -c -; \
    gzip -dc loopy-linux-x64.gz > loopy-linux-x64; \
    grep -E "[[:space:]]loopy-linux-x64$" SHA256SUMS.txt | sha256sum -c -; \
    install -Dm755 loopy-linux-x64 /out/loopy

FROM ${BUILD_MODE}-builder AS selected-builder

FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}

LABEL org.opencontainers.image.title="glimmer-apex" \
      org.opencontainers.image.description="Native CUDA + Rust inference & decision engine for Meta Muse Glimmer 1.5 (30B) across 16GB-96GB GPUs (sm_80/86/89/90/120a)" \
      org.opencontainers.image.source="https://github.com/fjlmcm/glimmer-apex" \
      org.opencontainers.image.licenses="MIT OR Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --shell /bin/bash loopy \
 && mkdir -p /models \
 && chown -R loopy:loopy /models

COPY --from=selected-builder /out/loopy /usr/local/bin/loopy
COPY --chmod=0755 scripts/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

ENV HOME=/home/loopy \
    LOOPY_MODELS_DIR=/models \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

VOLUME ["/models"]
USER loopy
WORKDIR /home/loopy

EXPOSE 8000 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD curl -fsS http://127.0.0.1:${LOOPY_PORT:-8000}/ready || curl -fsS http://127.0.0.1:8080/ready || exit 1

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
# Default command serves Muse Glimmer 1.5 (30B) at 262,144 context on port 8000.
# Set LOOPY_PULL_MODELS="glimmer-1.5-30b,glimmer-1.5-30b-dflash" (or glimmer-nvfp4,glimmer-dflash-nvfp4 on Blackwell)
# to automatically pull weights into /models on first boot, or mount local GGUFs at /models.
CMD ["serve", "glimmer-1.5-30b", "--ctx-size", "262144", "--host", "0.0.0.0", "--port", "8000"]
