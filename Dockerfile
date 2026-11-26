# syntax=docker/dockerfile:1

ARG PYTHON_VERSION=3.12

# =============================================================================
# Stage 1: Builder (compiles C extensions such as jieba_fast into /opt/venv)
# =============================================================================
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

ARG APT_MIRROR=""
ARG PIP_INDEX_URL=""
ARG INSTALL_TORCH=false

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Optional APT mirror replacement (supports Debian Bookworm DEB822 & legacy sources.list)
RUN if [ -n "${APT_MIRROR}" ]; then \
        [ -f /etc/apt/sources.list.d/debian.sources ] && \
            sed -i "s|deb.debian.org|${APT_MIRROR}|g; s|security.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources || true; \
        [ -f /etc/apt/sources.list ] && \
            sed -i "s|deb.debian.org|${APT_MIRROR}|g; s|security.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list || true; \
    fi && \
    apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install Python dependencies first for better Docker layer caching
COPY requirements.txt ./
RUN if [ -n "${PIP_INDEX_URL}" ]; then \
        export PIP_INDEX_URL="${PIP_INDEX_URL}"; \
    fi && \
    pip install --upgrade pip setuptools wheel && \
    pip install -r requirements.txt && \
    if [ "${INSTALL_TORCH}" = "true" ]; then \
        if [ -n "${PIP_INDEX_URL}" ]; then \
            pip install torch; \
        else \
            pip install torch --index-url https://download.pytorch.org/whl/cpu; \
        fi; \
    fi

# Install genie-tts package itself
COPY pyproject.toml LICENSE README.md ./
COPY src/ ./src/
RUN pip install --no-deps .

# Best-effort pre-download of NLTK cmudict used by g2pk2 (Korean G2P)
RUN mkdir -p /opt/nltk_data && \
    python -c "import nltk; nltk.download('cmudict', download_dir='/opt/nltk_data', quiet=True)" || true

# =============================================================================
# Stage 2: Minimal CPU Runtime Image
# =============================================================================
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

ARG APT_MIRROR=""

RUN if [ -n "${APT_MIRROR}" ]; then \
        [ -f /etc/apt/sources.list.d/debian.sources ] && \
            sed -i "s|deb.debian.org|${APT_MIRROR}|g; s|security.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list.d/debian.sources || true; \
        [ -f /etc/apt/sources.list ] && \
            sed -i "s|deb.debian.org|${APT_MIRROR}|g; s|security.debian.org|${APT_MIRROR}|g" /etc/apt/sources.list || true; \
    fi && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        libsndfile1 \
        libgomp1 \
        ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/nltk_data /opt/nltk_data

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NLTK_DATA=/opt/nltk_data \
    GENIE_HOST=0.0.0.0 \
    GENIE_PORT=8000 \
    GENIE_WORKERS=1 \
    GENIE_DATA_DIR=/app/GenieData \
    GENIE_CHARACTER_MODELS_DIR=/app/CharacterModels \
    GENIE_REFERENCE_AUDIOS_DIR=/app/ReferenceAudios \
    GENIE_AUTO_DOWNLOAD=1 \
    GENIE_DOWNLOAD_ROBERTA=1 \
    GENIE_NO_SYMLINKS=1 \
    HF_HOME=/app/hf_cache \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    Max_Cached_Character_Models=3 \
    Max_Cached_Reference_Audio=10

WORKDIR /app

RUN mkdir -p /app/GenieData /app/CharacterModels /app/ReferenceAudios /app/Output /app/hf_cache

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.getenv('GENIE_PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)" || exit 1

ENTRYPOINT ["python", "-m", "genie_tts.Server"]
