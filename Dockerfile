# syntax=docker/dockerfile:1

ARG BASE_IMAGE=python:3.12-slim

FROM ${BASE_IMAGE} AS builder

ARG INSTALL_EXTRAS=""

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && if [ -n "$INSTALL_EXTRAS" ]; then \
         /opt/venv/bin/pip install ".[$INSTALL_EXTRAS]"; \
       else \
         /opt/venv/bin/pip install .; \
       fi


FROM ${BASE_IMAGE} AS runtime

LABEL org.opencontainers.image.title="cookidough-mcp" \
      org.opencontainers.image.description="Unofficial MCP server (Streamable HTTP) for the Thermomix Cookidoo platform" \
      org.opencontainers.image.source="https://github.com/tobilektri/cookidough-mcp" \
      org.opencontainers.image.licenses="MIT"

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    COOKIDOUGH_MCP_MODE=http \
    COOKIDOUGH_MCP_HOST=0.0.0.0 \
    COOKIDOUGH_MCP_PORT=8765

RUN groupadd --gid 1000 cookidough \
    && useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin cookidough \
    && mkdir -p /data \
    && chown cookidough:cookidough /data

COPY --from=builder /opt/venv /opt/venv

WORKDIR /data
USER cookidough

EXPOSE 8765

ENTRYPOINT ["cookidough-mcp"]
