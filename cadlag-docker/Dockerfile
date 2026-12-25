# Base image reference is supplied by docker-compose.yml from the digest-pinned
# CADLAG_PYTHON_BASE_IMAGE value in the environment file.
ARG PYTHON_BASE_IMAGE
# The default is empty. Certification supplies a named BuildKit context of verified wheels.
ARG CADLAG_WHEEL_SOURCE=scratch
FROM ${CADLAG_WHEEL_SOURCE} AS wheelhouse

FROM ${PYTHON_BASE_IMAGE}

ARG CADLAG_VERSION=1.1.2
ARG CADLAG_SOURCE_COMMIT=unknown

LABEL org.opencontainers.image.title="Cadlag CE" \
      org.opencontainers.image.version="${CADLAG_VERSION}" \
      org.opencontainers.image.revision="${CADLAG_SOURCE_COMMIT}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CADLAG_CONFIG_FILE=/opt/cadlag/configs/platform.yaml

WORKDIR /opt/cadlag
COPY requirements.lock ./requirements.lock
RUN python -m pip install --no-cache-dir --find-links https://download.pytorch.org/whl/cpu/torch/ \
        --require-hashes --only-binary=:all: -r requirements.lock

COPY wheels.lock ./wheels.lock
ARG CADLAG_WHEEL_SOURCE
# The overlay installs a user's packages under a constraints file: the lock without its hashes, plus a
# tensorflow line that no release satisfies, because the image's TensorFlow is tensorflow-cpu.
# The three data directories are mode 0777, so a first mount copies that mode into each empty named
# volume and the container's user (the host's UID) can write to it.
RUN --mount=type=bind,from=wheelhouse,target=/wheels \
    case "$CADLAG_WHEEL_SOURCE" in \
        scratch) set -- ;; \
        local) set -- --no-index --find-links /wheels ;; \
        *) exit 1 ;; \
    esac; \
    python -m pip install --no-cache-dir "$@" --no-deps --only-binary=:all: --require-hashes -r wheels.lock \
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
