# syntax=docker/dockerfile:1

ARG PYTHON_VERSION=3.12

# =============================================================================
# Stage 1: Builder (installs slim server deps + selected G2P language packs)
# =============================================================================
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

ARG APT_MIRROR=""
ARG PIP_INDEX_URL=""
ARG INSTALL_TORCH=false
# Language packs to install: "all" (zh,en,ja,ko) or comma-separated subset e.g. "zh,en"
ARG GENIE_LANGS=all

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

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

# Install lean headless server dependencies (excludes sounddevice/PortAudio, hf_xet, watchfiles)
# plus only the requested G2P language packs (GENIE_LANGS=all or subset like zh,en)
RUN set -eux; \
    if [ -n "${PIP_INDEX_URL}" ]; then \
        export PIP_INDEX_URL="${PIP_INDEX_URL}"; \
    fi; \
    pip install --no-compile --upgrade pip setuptools wheel; \
    CORE_PKGS="onnx onnxruntime==1.22.1 tokenizers numpy soundfile soxr pyyaml pydantic huggingface_hub fastapi python-multipart uvicorn websockets httptools"; \
    LANGS=",$(echo "${GENIE_LANGS}" | tr '[:upper:]' '[:lower:]' | tr -d ' '),"; \
    EXTRA_PKGS=""; \
    case "${LANGS}" in *,all,*|*,zh,*|*,chinese,*) EXTRA_PKGS="${EXTRA_PKGS} pypinyin g2pM jieba_fast" ;; esac; \
    case "${LANGS}" in *,all,*|*,en,*|*,english,*) EXTRA_PKGS="${EXTRA_PKGS} nltk" ;; esac; \
    case "${LANGS}" in *,all,*|*,ja,*|*,jp,*|*,japanese,*) EXTRA_PKGS="${EXTRA_PKGS} pyopenjtalk-plus" ;; esac; \
    case "${LANGS}" in *,all,*|*,ko,*|*,kr,*|*,korean,*) EXTRA_PKGS="${EXTRA_PKGS} jamo ko_pron g2pk2 python-mecab-ko nltk" ;; esac; \
    pip install --no-compile ${CORE_PKGS} ${EXTRA_PKGS}; \
    if [ "${INSTALL_TORCH}" = "true" ]; then \
        if [ -n "${PIP_INDEX_URL}" ]; then \
            pip install --no-compile torch; \
        else \
            pip install --no-compile torch --index-url https://download.pytorch.org/whl/cpu; \
        fi; \
    fi

# Install genie-tts package itself
COPY pyproject.toml LICENSE README.md ./
COPY src/ ./src/
RUN pip install --no-deps --no-compile .

# Best-effort pre-download of NLTK data into root-owned /opt/nltk_data:
# - averaged_perceptron_tagger_eng (when en/all enabled): avoids NLTK >=3.9 pathsec
#   refusing bind-mounted non-root GenieData/G2P/EnglishG2P directories.
# - cmudict (when ko/all enabled): required by g2pk2.
RUN mkdir -p /opt/nltk_data && \
    LANGS=",$(echo "${GENIE_LANGS}" | tr '[:upper:]' '[:lower:]' | tr -d ' '),"; \
    case "${LANGS}" in \
        *,all,*|*,en,*|*,english,*) \
            python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng', download_dir='/opt/nltk_data', quiet=True)" || true ;; \
    esac; \
    case "${LANGS}" in \
        *,all,*|*,ko,*|*,kr,*|*,korean,*) \
            python -c "import nltk; nltk.download('cmudict', download_dir='/opt/nltk_data', quiet=True)" || true ;; \
    esac; \
    chmod -R a+rX,go-w /opt/nltk_data

# Strip build-only tools, test fixtures (~11MB onnx/backend/test), static libs, headers, and bytecode
RUN pip uninstall -y pip wheel && \
    SITE_DIR="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" && \
    rm -rf \
        "${SITE_DIR}/onnx/backend/test" \
        "${SITE_DIR}/onnx/test" \
        "${SITE_DIR}/numpy/f2py" \
        "${SITE_DIR}/numpy/doc" \
        "${SITE_DIR}/numpy/_core/include" \
        "${SITE_DIR}/numpy/_core/lib" \
        "${SITE_DIR}/nltk/test" && \
    find /opt/venv -type d -name "__pycache__" -prune -exec rm -rf {} + && \
    find "${SITE_DIR}/numpy" -type d -name "tests" -prune -exec rm -rf {} + 2>/dev/null || true && \
    find /opt/venv -type f \( -name "*.pyc" -o -name "*.pyo" -o -name "*.pyi" -o -name "*.a" -o -name "*.h" \) -delete && \
    python -c "import importlib.util, os, onnx, onnxruntime, numpy, soundfile, soxr, fastapi, uvicorn, websockets, tokenizers, huggingface_hub; spec = importlib.util.find_spec('genie_tts'); assert spec and os.path.isfile(os.path.join(spec.submodule_search_locations[0], 'Server.py'))"

# =============================================================================
# Stage 2: Minimal CPU Runtime Image (Low-Memory Resident Server Defaults)
# =============================================================================
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

ARG APT_MIRROR=""
ARG DEFAULT_DOWNLOAD_ROBERTA=1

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
    rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/nltk_data /opt/nltk_data

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MALLOC_ARENA_MAX=2 \
    NLTK_DATA=/opt/nltk_data \
    GENIE_HOST=0.0.0.0 \
    GENIE_PORT=8000 \
    GENIE_WORKERS=1 \
    GENIE_DATA_DIR=/app/GenieData \
    GENIE_CHARACTER_MODELS_DIR=/app/CharacterModels \
    GENIE_REFERENCE_AUDIOS_DIR=/app/ReferenceAudios \
    GENIE_AUTO_DOWNLOAD=1 \
    GENIE_DOWNLOAD_ROBERTA=${DEFAULT_DOWNLOAD_ROBERTA} \
    GENIE_ROBERTA_VARIANT=fp16 \
    GENIE_ROBERTA_PRECISION=int8 \
    GENIE_NO_SYMLINKS=1 \
    HF_HOME=/app/hf_cache \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    GENIE_MEMORY_PROFILE=low \
    GENIE_ORT_ALLOW_SPINNING=0 \
    GENIE_RELEASE_AUX_MODELS=1 \
    GENIE_IDLE_UNLOAD_SECONDS=300 \
    Max_Cached_Character_Models=1 \
    Max_Cached_Reference_Audio=4

WORKDIR /app

RUN mkdir -p /app/GenieData /app/CharacterModels /app/ReferenceAudios /app/Output /app/hf_cache

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.getenv('GENIE_PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)" || exit 1

ENTRYPOINT ["python", "-m", "genie_tts.Server"]
