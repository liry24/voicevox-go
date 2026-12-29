# syntax=docker/dockerfile:1

ARG VERSION=0.0.0-dev
ARG VVM_FILES="0.vvm"

# ------------------------------------------------------------------------------
# Stage 1: Open JTalk UTF-8 Dictionary (1.11) & VVM TERMS.txt
# ------------------------------------------------------------------------------
FROM debian:trixie-slim AS dict-downloader

ENV OPEN_JTALK_DIC_URL="https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/open_jtalk_dic_utf_8-1.11.tar.gz"
ENV OPEN_JTALK_DIC_SHA256="fe6ba0e43542cef98339abdffd903e062008ea170b04e7e2a35da805902f382a"
ENV VVM_TERMS_URL="https://github.com/VOICEVOX/voicevox_vvm/releases/download/0.17.1/TERMS.txt"
ENV VVM_TERMS_SHA256="9c0caf98b31ef82e3686e8fca39d53c85965059d2206be3c83efc3751d32c83a"

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /out /out/licenses \
    && curl -fsSL "${OPEN_JTALK_DIC_URL}" -o /tmp/open_jtalk_dic.tar.gz \
    && echo "${OPEN_JTALK_DIC_SHA256}  /tmp/open_jtalk_dic.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/open_jtalk_dic.tar.gz -C /out \
    && rm -f /tmp/open_jtalk_dic.tar.gz \
    && curl -fsSL "${VVM_TERMS_URL}" -o /out/licenses/TERMS.txt \
    && echo "${VVM_TERMS_SHA256}  /out/licenses/TERMS.txt" | sha256sum -c -

# ------------------------------------------------------------------------------
# Stage 2: voicevox_onnxruntime (1.23.2) & liry24/voicevox_core (v0.17.1-liry.7)
# ------------------------------------------------------------------------------
FROM debian:trixie-slim AS libs-downloader

ARG CORE_VERSION=v0.17.1-liry.7
ARG CORE_URL="https://github.com/liry24/voicevox_core/releases/download/v0.17.1-liry.7/voicevox_core-linux-x64-v0.17.1-liry.7.tar.gz"
ARG CORE_SHA256="f5cfae4ae5274ec37c61c67d6fba549fe3081ac2ea02e55db7c1a8821d80f9f1"

ENV ORT_URL="https://github.com/VOICEVOX/onnxruntime-builder/releases/download/voicevox_onnxruntime-1.23.2/voicevox_onnxruntime-linux-x64-1.23.2.tgz"
ENV ORT_SHA256="0860cfbd5a80201b1bf95cae13ca2db8dc01f32f5674cc8193146047a9212fdb"

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /out/include /out/lib /out/licenses /tmp/ort /tmp/core \
    && curl -fsSL "${ORT_URL}" -o /tmp/ort.tgz \
    && echo "${ORT_SHA256}  /tmp/ort.tgz" | sha256sum -c - \
    && tar -xzf /tmp/ort.tgz -C /tmp/ort \
    && cp -a /tmp/ort/voicevox_onnxruntime-linux-x64-1.23.2/lib/libvoicevox_onnxruntime.so* /out/lib/ \
    && cp /tmp/ort/voicevox_onnxruntime-linux-x64-1.23.2/TERMS.txt /out/licenses/ONNXRUNTIME_TERMS.txt \
    && curl -fsSL "${CORE_URL}" -o /tmp/core.tar.gz \
    && echo "${CORE_SHA256}  /tmp/core.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/core.tar.gz -C /tmp/core \
    && cp /tmp/core/voicevox_core-linux-x64-${CORE_VERSION}/include/voicevox_core.h /out/include/voicevox_core.h \
    && cp -a /tmp/core/voicevox_core-linux-x64-${CORE_VERSION}/lib/libvoicevox_core.so /out/lib/libvoicevox_core.so \
    && cp /tmp/core/voicevox_core-linux-x64-${CORE_VERSION}/LICENSE /out/licenses/VOICEVOX_CORE_LICENSE \
    && rm -rf /tmp/ort.tgz /tmp/core.tar.gz /tmp/ort /tmp/core

# ------------------------------------------------------------------------------
# Stage 3: voicevox_vvm (0.17.1) selective download + SHA-256 verification
# ------------------------------------------------------------------------------
FROM debian:trixie-slim AS vvm-downloader

ARG VVM_FILES="0.vvm"

COPY checksums/vvm-0.17.1.sha256 /tmp/vvm-0.17.1.sha256

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /out/models \
    && set -eu; \
       for f in ${VVM_FILES}; do \
         line=$(awk -v target="${f}" '$2 == target { print; found=1 } END { exit !found }' /tmp/vvm-0.17.1.sha256); \
         echo "Downloading ${f}..."; \
         curl -fsSL "https://github.com/VOICEVOX/voicevox_vvm/releases/download/0.17.1/${f}" -o "/out/models/${f}"; \
         (cd /out/models && echo "${line}" | sha256sum -c -); \
       done

# ------------------------------------------------------------------------------
# Stage 4: Go CGO Builder (Debian 13 / trixie)
# ------------------------------------------------------------------------------
FROM golang:1.27.5-trixie AS builder

ARG VERSION=0.0.0-dev

RUN apt-get update && apt-get install -y --no-install-recommends build-essential pkg-config libopus-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=libs-downloader /out/include/voicevox_core.h /usr/local/include/voicevox_core.h
COPY --from=libs-downloader /out/lib/ /usr/local/lib/
RUN ldconfig

WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download

COPY cmd/ ./cmd/
COPY internal/ ./internal/

RUN CGO_ENABLED=1 GOOS=linux GOARCH=amd64 \
    go build -trimpath -ldflags="-s -w -X github.com/liry24/voicevox-go/internal/version.Version=${VERSION}" \
    -o /out/voicevox-go ./cmd/voicevox-go

# ------------------------------------------------------------------------------
# Stage 5: Runtime (5-layer cache order for incremental Go binary updates)
# ------------------------------------------------------------------------------
FROM debian:trixie-slim AS runtime

LABEL org.opencontainers.image.title="voicevox-go" \
      org.opencontainers.image.description="Lightweight Go CGO VOICEVOX inference server with elastic VVM slot pooling and native 24kHz/Opus API" \
      org.opencontainers.image.source="https://github.com/liry24/voicevox-go" \
      org.opencontainers.image.licenses="LicenseRef-VOICEVOX-Composite"

# Layer 1: Base OS runtime libs + jemalloc + non-root user + lazy cache dir
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      libstdc++6 \
      libgomp1 \
      libopus0 \
      libjemalloc2 \
    && rm -rf /var/lib/apt/lists/* \
    && JEMALLOC_PATH="$(find /usr/lib -maxdepth 2 -name 'libjemalloc.so.2' | head -n 1)" \
    && test -n "${JEMALLOC_PATH}" \
    && ln -sf "${JEMALLOC_PATH}" /usr/local/lib/libjemalloc.so.2 \
    && useradd -r -u 10001 -s /usr/sbin/nologin voicevox \
    && mkdir -p /var/cache/voicevox/models \
    && chown -R voicevox:voicevox /var/cache/voicevox \
    && chmod 0750 /var/cache/voicevox/models

# Layer 2: Open JTalk dictionary + license notices
COPY --from=dict-downloader /out/open_jtalk_dic_utf_8-1.11 /usr/local/share/open_jtalk_dic_utf_8-1.11
COPY --from=dict-downloader /out/licenses/TERMS.txt /usr/share/licenses/voicevox-go/TERMS.txt
COPY --from=dict-downloader /out/open_jtalk_dic_utf_8-1.11/COPYING /usr/share/licenses/voicevox-go/OPEN_JTALK_COPYING
COPY --from=libs-downloader /out/licenses/ONNXRUNTIME_TERMS.txt /usr/share/licenses/voicevox-go/ONNXRUNTIME_TERMS.txt
COPY --from=libs-downloader /out/licenses/VOICEVOX_CORE_LICENSE /usr/share/licenses/voicevox-go/VOICEVOX_CORE_LICENSE
COPY LICENSE THIRD_PARTY_NOTICES.md /usr/share/licenses/voicevox-go/

# Layer 3: Native VOICEVOX ONNX Runtime (1.23.2) & liry24/voicevox_core (v0.17.1-liry.7)
COPY --from=libs-downloader /out/lib/ /usr/local/lib/
RUN ldconfig

# Layer 4: Selected .vvm voice models
COPY --from=vvm-downloader /out/models/ /var/lib/voicevox/models/

# Layer 5 (topmost): Go binary (~12 MB)
COPY --from=builder /out/voicevox-go /usr/local/bin/voicevox-go

ENV LD_PRELOAD=/usr/local/lib/libjemalloc.so.2 \
    MALLOC_CONF="background_thread:true,dirty_decay_ms:500,muzzy_decay_ms:0,narenas:2" \
    GOMEMLIMIT=128MiB \
    VV_ONNXRUNTIME_PATH=/usr/local/lib/libvoicevox_onnxruntime.so.1.23.2 \
    VV_OPEN_JTALK_DIC_DIR=/usr/local/share/open_jtalk_dic_utf_8-1.11 \
    VV_MODELS_DIR=/var/lib/voicevox/models \
    VV_CPU_NUM_THREADS=2 \
    VV_HOST="" \
    VV_CORE_ORT_ARENA=shared \
    VV_CORE_ARENA_SHRINK=true \
    VV_CORE_GLOBAL_THREADS=2 \
    VV_CORE_TALK_ONLY=true \
    VV_CORE_LAZY_JTALK=true \
    VV_CORE_PURGE_JTALK_ON_EMPTY=true \
    VV_CORE_JTALK_MADV_RANDOM=true \
    VV_CORE_DECODE_CHUNK_FRAMES=250 \
    VV_CORE_PURGE_ALLOCATOR=false \
    VV_CORE_MMAP_VVM=true \
    VV_CORE_ORT_MEM_PATTERN=true \
    VV_CORE_ORT_FLUSH_TO_ZERO=true

USER voicevox
EXPOSE 50021

ENTRYPOINT ["/usr/local/bin/voicevox-go"]
