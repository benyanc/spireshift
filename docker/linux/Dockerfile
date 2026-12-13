# Linux image for SpireShift entity training (see docs/linux-cloud-v1.md).
# The repository and the frozen game archive are mounted at the same absolute paths
# as on the Mac, so every pinned path and hash check runs unchanged; only the tools
# that execute (dotnet runtime, node, python, torch) are Linux builds, pinned in
# configs/entity-learning/linux-platform-v1.json.
FROM debian:bookworm-slim
ARG TARGETARCH
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl xz-utils libicu72 libssl3 zlib1g procps git tini \
    && rm -rf /var/lib/apt/lists/*
# .NET runtime 9.0.7 (same version as the Mac's pinned osx-arm64 runtime).
RUN set -eu; case "$TARGETARCH" in arm64) RID=linux-arm64;; amd64) RID=linux-x64;; *) exit 1;; esac; \
    mkdir -p /opt/spireshift/dotnet; \
    curl -fsSL "https://builds.dotnet.microsoft.com/dotnet/Runtime/9.0.7/dotnet-runtime-9.0.7-$RID.tar.gz" -o /tmp/dotnet.tgz; \
    tar -xzf /tmp/dotnet.tgz -C /opt/spireshift/dotnet; rm /tmp/dotnet.tgz
# Node 24.22.1 (same version as the Mac's frozen node).
RUN set -eu; case "$TARGETARCH" in arm64) A=arm64;; amd64) A=x64;; *) exit 1;; esac; \
    curl -fsSL "https://nodejs.org/dist/v24.22.1/node-v24.22.1-linux-$A.tar.xz" -o /tmp/node.txz; \
    mkdir -p /opt/spireshift/node; tar -xJf /tmp/node.txz -C /opt/spireshift/node --strip-components=1; rm /tmp/node.txz
# uv and Python 3.11.14 (the Mac's interpreter version).
COPY --from=ghcr.io/astral-sh/uv:0.10.6 /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/spireshift/python UV_PROJECT_ENVIRONMENT=/opt/spireshift/venv UV_LINK_MODE=copy
RUN uv python install 3.11.14
COPY pyproject.toml uv.lock /opt/spireshift/project/
RUN cd /opt/spireshift/project && uv venv --python 3.11.14 /opt/spireshift/venv \
    && uv sync --frozen --no-install-project --extra neural \
    && uv pip install --python /opt/spireshift/venv/bin/python torch==2.15.0 --index-url "$TORCH_INDEX"
COPY docker/linux/sandbox-exec /usr/bin/sandbox-exec
ENV PATH=/opt/spireshift/venv/bin:/opt/spireshift/node/bin:$PATH \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    SPIRESHIFT_PLATFORM=linux-platform-v1
ENTRYPOINT ["/usr/bin/tini", "--"]
# Optional open-file tracing for packing lists (off unless SPIRESHIFT_TRACE_OPENS is set).
COPY docker/linux/trace/sitecustomize.py /opt/spireshift/venv/lib/python3.11/site-packages/sitecustomize.py
