# Hardened sandbox image for Evolver's benchmark harness (default isolation: EVOLVER_SANDBOX=docker).
#
#   docker build -t evolver-sandbox .
#   uv run evolver run --task kb_l1_softmax --backend stub        # runs isolated by default
#
# The evolver package + the candidate's solution.py are MOUNTED read-only at runtime (PYTHONPATH),
# so only the scientific runtime lives in the image. At runtime the container is locked down by
# src/evolver/sandbox.py::_maybe_docker: --network none, --cap-drop ALL, --security-opt
# no-new-privileges, --read-only rootfs + tmpfs /tmp, memory + pid caps, and a single writable
# mount (/sandbox-out) for the nonce-authenticated result file.
#
# This image covers the CPU tasks (example_vecops, kernel_*, crunch_model). For real HF LM tasks
# add `transformers`; for CUDA, base off an nvidia/cuda image with a matching torch build and pass
# EVOLVER_SANDBOX_GPUS=all.
FROM python:3.12-slim

# OpenMP runtime (libgomp.so.1) — scikit-learn / xgboost / lightgbm link it at import, and it's
# absent from -slim. A crunch_model candidate is torch-free, so it can't fall back on torch's bundled
# copy; without this the candidate fails to load ("libgomp.so.1: cannot open shared object file").
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

# Pin the scientific runtime to the EXACT versions in uv.lock, so a worker built on any day or host
# runs candidates against the same libraries the host/pyproject target (e.g. pandas 3.x, xgboost
# 3.x) — keeping benchmark scores comparable across the swarm.
#
# `uv export` reads uv.lock directly (no re-resolution) into a fully-pinned constraints file; we then
# install only the curated CPU-task subset into the SYSTEM interpreter — the harness runs the
# container's `python` (sandbox.py rewrites argv[0] to "python"), not a project venv.
COPY pyproject.toml uv.lock /build/
WORKDIR /build
RUN pip install --no-cache-dir uv \
 && uv export --frozen --no-emit-project --no-hashes --extra crunch --extra gpu -o constraints.txt \
 && uv pip install --system --no-cache --constraint constraints.txt \
        numpy torch scikit-learn pandas pyarrow lightgbm xgboost \
 && cd / && rm -rf /build /root/.cache
WORKDIR /
# The harness reads its inputs and writes ONLY the result file on the /sandbox-out mount.
