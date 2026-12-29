# Custom Dockerfile to put upstream uv into image

FROM ghcr.io/astral-sh/uv:latest AS uv
FROM mcr.microsoft.com/vscode/devcontainers/base:trixie

ENV UV_MANAGED_PYTHON=1
ENV PYTHONDONTWRITEBYTECODE=True

COPY --from=uv /uv /uvx /usr/local/bin/
