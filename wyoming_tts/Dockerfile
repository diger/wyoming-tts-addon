ARG BUILD_FROM=ghcr.io/home-assistant/base-debian:trixie-2026.11.1
FROM ${BUILD_FROM}

# Копируем requirements заранее, чтобы слой кэшировался отдельно от кода
COPY requirements.txt /tmp/requirements.txt

WORKDIR /usr/src
ARG TORCH_VERSION=2.7.1

RUN \
    apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
        libsndfile1 \
        netcat-traditional \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
    \
    && python3 -m venv .venv \
    && .venv/bin/pip3 install --no-cache-dir -U setuptools wheel \
    && .venv/bin/pip3 install --no-cache-dir -r /tmp/requirements.txt \
    \
    # PyTorch из CPU-индекса (легче и без CUDA-библиотек).
    # Для CUDA: уберите --index-url и поставьте сборку под ваш драйвер.
    && .venv/bin/pip3 install --no-cache-dir \
        --index-url 'https://download.pytorch.org/whl/cpu' \
        "torch==${TORCH_VERSION}" \
        "torchaudio==${TORCH_VERSION}" \
    \
    && apt-get purge -y --auto-remove build-essential python3-dev \
    && rm -rf /var/lib/apt/lists/* /tmp/requirements.txt

ENV PATH="/usr/src/.venv/bin:$PATH"

# Исходный код сервера: wyoming_tts.py + ваш libs/
COPY src /usr/src/wyoming_tts
WORKDIR /usr/src/wyoming_tts

# Файловая система add-on (s6-сервис запуска)
COPY rootfs /

HEALTHCHECK --start-period=10m --start-interval=5s --interval=30s \
    CMD echo '{ "type": "describe" }' \
        | nc -w 1 localhost 10200 \
        | grep -q "tts" \
        || exit 1

LABEL \
    org.opencontainers.image.title="Home Assistant Add-on: Wyoming TTS" \
    org.opencontainers.image.description="Local TTS server via Wyoming protocol" \
    org.opencontainers.image.licenses="Apache License 2.0"
