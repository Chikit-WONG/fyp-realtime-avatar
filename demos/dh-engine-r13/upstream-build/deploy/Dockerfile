# Application image: the core runtime (deploy/core/Dockerfile — CUDA, every
# dependency venv including /opt/qwen, TensorRT and the CosyVoice source) plus
# this repository's code. Build the core first with deploy/build-core.sh: nothing
# in this file installs a dependency, so everything below is a handful of small
# COPY layers on top of it.
ARG DEPS_STAMP=unknown
# APP_BASE is the image the application stage is layered on. deploy/build.sh
# passes the core tag for a full build (DH_CORE_BASE/DH_CORE_TAG, default
# dh-engine-core:<VERSION>) or the previous application image when the dependency
# fingerprint still matches, and then only the steps below run. It has no default
# on purpose: a bare `docker build` must fail instead of silently layering on a
# stale `dh-engine-core:local` from an earlier layout.
ARG APP_BASE
FROM ${APP_BASE} AS app
ARG DEPS_STAMP
LABEL dh.deps=${DEPS_STAMP}

USER root
# Agora server SDK: staged by agora/stage.sh (the wrapper plus the native .so).
# Its own setup.py downloads the native library at install time, which an offline
# build cannot do, so the staged package is copied in directly.
ARG AGORA_SITE_PACKAGES=/opt/gateway-site
COPY agora/stage/agora ${AGORA_SITE_PACKAGES}/agora
ENV LD_LIBRARY_PATH=${AGORA_SITE_PACKAGES}/agora/agora_sdk
RUN /opt/engine/bin/python - <<'PY'
from importlib.metadata import distribution
from pathlib import Path
import shutil

target = Path("/opt/gateway-site")
site = Path("/opt/engine/lib/python3.10/site-packages").resolve()
target.mkdir(parents=True, exist_ok=True)
for name in ("aiortc", "aioice", "av", "pylibsrtp", "pyOpenSSL", "google-crc32c", "pyee", "Pillow", "dnspython", "ifaddr"):
    for entry in distribution(name).files or ():
        source = Path(distribution(name).locate_file(entry)).resolve()
        if not source.is_file() or site not in source.parents:
            continue
        relative = source.relative_to(site)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
PY
RUN PYTHONPATH=/opt/gateway-site /opt/engine/bin/python -c "from agora.rtc.agora_service import agora_lib; import aiortc, PIL; print('gateway extras ready:', agora_lib)"

# TRTC Transport SDK: a compiled cp310 manylinux wheel staged by liteav/stage.sh.
# It is installed from the staged wheel into the gateway extras path (the runtime
# service already has /opt/gateway-site on PYTHONPATH), so the build needs no
# network and the model venv stays untouched (AGENTS.md rule 10).
ARG TRTC_SDK_WHEEL_DIR=/tmp/trtc-sdk
COPY liteav/stage/ ${TRTC_SDK_WHEEL_DIR}/
RUN /opt/engine/bin/pip install --no-deps --upgrade --no-warn-script-location --target ${AGORA_SITE_PACKAGES} ${TRTC_SDK_WHEEL_DIR}/liteav-*.whl \
    && rm -rf ${TRTC_SDK_WHEEL_DIR}
RUN PYTHONPATH=${AGORA_SITE_PACKAGES} /opt/engine/bin/python -c "import liteav; print('trtc sdk ready:', liteav.TRTCCloud)"

# Python's zoneinfo needs an IANA database. The runtime image has no apt
# tzdata, so install the pure-Python tzdata wheel (staged by deploy/tzdata.sh)
# into the gateway extras path: zoneinfo falls back to that package whenever
# /usr/share/zoneinfo has no matching zone. This keeps ~500 zone files out of
# the repository and out of the image's copied layers.
ARG TZDATA_WHEEL_DIR=/tmp/tzdata-wheel
COPY deploy/tzdata-stage/ ${TZDATA_WHEEL_DIR}/
RUN /opt/engine/bin/pip install --no-deps --upgrade --no-warn-script-location --target ${AGORA_SITE_PACKAGES} ${TZDATA_WHEEL_DIR}/tzdata-*.whl \
    && rm -rf ${TZDATA_WHEEL_DIR}
# Force the package fallback even when a base image still carries a system
# zoneinfo tree, so an unusable wheel fails the build here rather than at the
# first session that reports a timezone.
RUN PYTHONTZPATH=/nonexistent PYTHONPATH=${AGORA_SITE_PACKAGES} /opt/engine/bin/python -c "from zoneinfo import ZoneInfo; print('tzdata ready:', ZoneInfo('Asia/Kolkata'), ZoneInfo('America/New_York'))"

# Images built from the old Roadmap working tree still carry a dh_engine/
# generation; drop it so the application image only ships engine/.
RUN rm -rf /app/dh_engine

WORKDIR /app

# The Roadmap submodule lands at the application root, exactly as it sits in the
# Roadmap repository, so `server`, `web` and `scripts` keep their relative layout.
COPY third_party/Roadmap /app
COPY engine /app/engine
COPY VERSION /app/VERSION

# Default to the gateway; every service in compose.split.yaml overrides this.
ENTRYPOINT ["/opt/engine/bin/python", "-m", "uvicorn", "engine.app:app", "--host", "0.0.0.0", "--port", "8080", "--log-level", "info"]
