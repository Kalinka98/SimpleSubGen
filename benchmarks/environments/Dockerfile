# Build each candidate independently. No media or model weights are copied here.
FROM python:3.12.3-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HOME=/tmp \
    HF_HOME=/tmp/huggingface \
    HF_HUB_CACHE=/tmp/huggingface/hub \
    HF_XET_CACHE=/tmp/huggingface/xet

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 libgomp1 build-essential git \
    && rm -rf /var/lib/apt/lists/*

COPY benchmarks/environments/common.requirements.txt /opt/requirements/common.requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/requirements/common.requirements.txt

ARG CANDIDATE
LABEL org.simplesubgen.purpose="Isolated Phase 1 experiment"
LABEL org.simplesubgen.candidate="${CANDIDATE}"

COPY benchmarks/environments/*.requirements.txt /opt/requirements/
RUN test -n "${CANDIDATE}" \
    && python -m pip install --no-cache-dir -r "/opt/requirements/${CANDIDATE}.requirements.txt" \
    && python -m pip check \
    && python -m pip freeze --all > /opt/requirements/resolved.freeze.txt \
    && python -m pip inspect > /opt/requirements/resolved.inspect.json

WORKDIR /app
COPY benchmarks /app/benchmarks
COPY core /app/core

ENTRYPOINT ["python", "-m", "benchmarks"]
