# The project's run environment: every just recipe runs in this image, locally and in CI.
# It holds Python, the locked dependencies, the C++ toolchain and a built CmdStan. The repo
# itself is mounted at /workspace at run time (see compose.yaml), so code changes need no rebuild.
# Rebuild (`just image`) after changing uv.lock or the versions below.

FROM python:3.13.18-slim-trixie

ARG CMDSTAN_VERSION=2.40.0

# g++ and make compile CmdStan and each Stan model; git is for pre-commit; curl fetches CmdStan;
# Node runs the site's JavaScript simulator in the tests that check it against Python's.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl g++ git make nodejs \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.25 /uv /uvx /usr/local/bin/

# Build CmdStan once, in the image. cmdstanpy finds it through CMDSTAN.
ENV CMDSTAN=/opt/cmdstan/cmdstan-${CMDSTAN_VERSION}
RUN mkdir -p /opt/cmdstan \
    && curl -fsSL "https://github.com/stan-dev/cmdstan/releases/download/v${CMDSTAN_VERSION}/cmdstan-${CMDSTAN_VERSION}.tar.gz" \
    | tar -xz -C /opt/cmdstan \
    && make -C "${CMDSTAN}" build -j"$(nproc)"

# The virtual environment lives outside /workspace, so it never clashes with the Windows
# .venv in the mounted repo. Dependencies are installed here from uv.lock; `uv run` adds the
# project itself (editable, from /workspace/src) when a container starts.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LOCKED=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    MYPY_CACHE_DIR=/root/.cache/mypy \
    PATH=/opt/venv/bin:${PATH} \
    BAYES_FOOTBALL_CONTAINER=1
WORKDIR /workspace
COPY pyproject.toml uv.lock ./
RUN uv sync --no-install-project && rm pyproject.toml uv.lock

# The mounted repo belongs to another user; let git (and so pre-commit) work in it.
RUN git config --system --add safe.directory /workspace
