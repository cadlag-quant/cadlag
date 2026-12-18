# Base image reference is supplied by docker-compose.yml from the digest-pinned
# CADLAG_PYTHON_BASE_IMAGE value in the environment file.
ARG PYTHON_BASE_IMAGE
FROM ${PYTHON_BASE_IMAGE}

ARG CADLAG_VERSION=1.1.0
ARG CADLAG_SOURCE_COMMIT=unknown

LABEL org.opencontainers.image.title="Cadlag CE" \
      org.opencontainers.image.version="${CADLAG_VERSION}" \
      org.opencontainers.image.revision="${CADLAG_SOURCE_COMMIT}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/cadlag/cadlag-ce

WORKDIR /opt/cadlag
COPY cadlag-sdk ./cadlag-sdk
COPY cadlag-ce ./cadlag-ce
COPY cadlag-starter ./cadlag-starter
COPY cadlag-docker/configs/platform.yaml ./configs/platform.yaml
COPY cadlag-docker/requirements.lock ./requirements.lock

# The overlay installs a user's packages under a constraints file: the lock without its hashes, plus a
# tensorflow line that no release satisfies, because the image's TensorFlow is tensorflow-cpu.
# The three data directories are mode 0777, so a first mount copies that mode into each empty named
# volume and the container's user (the host's UID) can write to it.
RUN python -m pip install --no-cache-dir --find-links https://download.pytorch.org/whl/cpu/torch/ \
        --require-hashes --only-binary=:all: -r requirements.lock \
    && python -m pip install --no-cache-dir --no-deps --no-build-isolation \
        ./cadlag-sdk ./cadlag-ce ./cadlag-starter \
    && python -m pip check \
    && python -c "import cadlag_ce, cadlag_sdk, cadlag_starter" \
    && sed -E 's/ --hash=sha256:[0-9a-f]{64}$//' requirements.lock > /opt/cadlag/constraints.txt \
    && echo 'tensorflow<0' >> /opt/cadlag/constraints.txt \
    && useradd --system --uid 10001 --create-home --home-dir /home/cadlag cadlag \
    && mkdir -p /var/lib/cadlag/lakehouse /var/lib/cadlag/overlay/home \
    && chmod 0777 /var/lib/cadlag/lakehouse /var/lib/cadlag/overlay /var/lib/cadlag/overlay/home

USER cadlag

# There is no EXPOSE line on purpose: BuildKit writes a heap address into the image history for it, so every
# rebuild of an unchanged image got a new image ID and `./cadlag up` recreated a running instance. Compose
# publishes the API port.

# Healthy only while the API reports "healthy": a 503 or a "degraded" answer fails the check. The long
# start period leaves room for a first overlay install, which resolves and downloads user packages.
HEALTHCHECK --interval=5s --timeout=3s --start-period=600s --retries=12 \
    CMD python -c "import json, urllib.request; raise SystemExit(json.load(urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=2)).get('status') != 'healthy')"

CMD ["cadlag", "instance", "start"]
