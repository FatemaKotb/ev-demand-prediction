# One image for the master, the workers and the driver, so they all have the same packages.
FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless libgomp1 procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# A new pip can resume a broken download, and the cache keeps finished ones for the next try.
RUN pip install --no-cache-dir --upgrade pip
RUN --mount=type=cache,target=/root/.cache/pip pip install --timeout 120 --resume-retries 20 -r requirements.txt
