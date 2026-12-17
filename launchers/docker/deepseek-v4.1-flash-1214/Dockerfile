# syntax=docker/dockerfile:1
#
# Unsloth llama.cpp engine image for DeepSeek-V4.1-Flash-1214
# (deepseek41 + DSpark speculative decoding + vision/mtmd).
#
# Incremental-build contract
# --------------------------
# This directory is the ENTIRE Docker build context and holds only this file.
# The engine is cloned at the pinned LLAMA_REF/LLAMA_COMMIT below, so the
# clone + compile layers are invalidated ONLY by (base image, LLAMA_REF,
# LLAMA_COMMIT, CUDA_ARCH). Editing the launcher script, the registry, or any
# other repo file never touches this context and cannot trigger a rebuild of
# llama.cpp. Weights are never copied here; they live in models/ and are
# bind-mounted read-only at launch.

ARG CUDA_BUILDER=nvidia/cuda:13.0.0-devel-ubuntu24.04
ARG CUDA_RUNTIME=nvidia/cuda:13.0.0-runtime-ubuntu24.04

FROM ${CUDA_BUILDER} AS builder

# Pinned engine. b13171-mix-b01aa90 = upstream b13171 + the deepseek41
# (DeepSeek-V4.1) pin + DSpark + vision. Bump these together to rebuild.
ARG LLAMA_REF=b13171-mix-b01aa90
ARG LLAMA_COMMIT=f2b957af64f30e889054fd4a9ac17c483b821a54
# RTX 3090 = sm_86. Change only when the target GPU architecture changes.
ARG CUDA_ARCH=86

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        git ca-certificates build-essential cmake curl libcurl4-openssl-dev pciutils ccache \
    && rm -rf /var/lib/apt/lists/*

# Clone at the pinned tag, then assert the exact commit so a moving tag cannot
# silently swap the engine out from under us.
RUN git clone --quiet --depth 1 --branch "${LLAMA_REF}" \
        https://github.com/unslothai/llama.cpp /src \
    && test "$(git -C /src rev-parse HEAD)" = "${LLAMA_COMMIT}"

# Static-ish build (no shared libs) so the runtime stage needs only CUDA libs.
# The embedded web UI is not needed for the OpenAI-compatible API, and the
# default HF-bucket UI fetch can pull a dist that fails asset validation, so
# both UI provisioning paths are disabled to get a clean headless build.
# ccache lives in a BuildKit cache mount so engine rebuilds stay incremental.
RUN --mount=type=cache,target=/root/.ccache \
    cmake -S /src -B /src/build -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
        -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    && cmake --build /src/build --config Release -j "$(nproc)" \
        --target llama-server llama-cli

FROM ${CUDA_RUNTIME} AS runtime

# llama-server links OpenMP; libgomp.so.1 is not in the CUDA runtime base.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/build/bin/llama-server /usr/local/bin/llama-server
COPY --from=builder /src/build/bin/llama-cli    /usr/local/bin/llama-cli

# A CUDA binary links the driver API (libcuda.so.1), which exists only at run
# time via --gpus, so it is expected to be absent here. Fail only if a
# non-driver runtime library is missing (e.g. libgomp), not at launch time.
RUN misses=$(ldd /usr/local/bin/llama-server 2>/dev/null | awk '/not found/{print $1}'); \
    unexpected=$(printf '%s\n' "$misses" | grep -vE '^(libcuda\.so|libnvidia-)' | grep -v '^$' || true); \
    if [ -n "$unexpected" ]; then echo "Unexpected missing runtime libs:"; printf '%s\n' "$unexpected"; exit 1; fi; \
    echo "runtime lib check passed (driver libs injected at run time via --gpus)"