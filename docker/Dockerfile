# syntax=docker/dockerfile:1.7
ARG BASE_IMAGE=intel/vllm:0.21.0-ubuntu24.04-20260625@sha256:7576b5ef5b63076567fc56231525db34193ed6103654d45cd95f3f5448d2d0e1
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG XPU_KERNEL_WHEEL_URL=https://github.com/vllm-project/vllm-xpu-kernels/releases/download/v0.1.9/vllm_xpu_kernels-0.1.9-cp38-abi3-manylinux_2_28_x86_64.whl
ARG XPU_KERNEL_WHEEL_SHA256=78751824e5cf115384cca43c288b4e4669690fbcb4e950a6c6de1a3e8d9d85fd
ARG VCS_REF=unknown
ARG VERSION=dev
ARG SOURCE_URL=local

COPY docker/patches/vllm-xpu-gdn-spec-state.patch /tmp/patches/
COPY docker/patches/xpu-compressed-tensors-wna16-moe.patch /tmp/patches/
COPY docker/patches/xpu-compressed-tensors-wna16-moe-native.patch /tmp/patches/
COPY docker/patches/qwen3_5-ct-checkpoint-compat.patch /tmp/patches/
COPY docker/patches/qwen3_5-quantized-lm-head.patch /tmp/patches/
COPY docker/tests/check_quantized_lm_head_patch.py /tmp/tests/

RUN --mount=type=bind,source=.build-cache,target=/build-cache,ro \
    if [[ -r /build-cache/vllm_xpu_kernels-0.1.9.whl ]]; then \
      cp /build-cache/vllm_xpu_kernels-0.1.9.whl /tmp/vllm_xpu_kernels-0.1.9-cp38-abi3-manylinux_2_28_x86_64.whl; \
    else \
      curl --fail --location --retry 5 --output /tmp/vllm_xpu_kernels-0.1.9-cp38-abi3-manylinux_2_28_x86_64.whl \
        "${XPU_KERNEL_WHEEL_URL}"; \
    fi \
    && echo "${XPU_KERNEL_WHEEL_SHA256}  /tmp/vllm_xpu_kernels-0.1.9-cp38-abi3-manylinux_2_28_x86_64.whl" | sha256sum --check --strict \
    && python3 -m pip install --no-cache-dir --no-deps --force-reinstall /tmp/vllm_xpu_kernels-0.1.9-cp38-abi3-manylinux_2_28_x86_64.whl \
    && cd /opt/vllm \
    && for patch in \
         /tmp/patches/vllm-xpu-gdn-spec-state.patch \
         /tmp/patches/xpu-compressed-tensors-wna16-moe.patch \
         /tmp/patches/xpu-compressed-tensors-wna16-moe-native.patch \
         /tmp/patches/qwen3_5-ct-checkpoint-compat.patch \
         /tmp/patches/qwen3_5-quantized-lm-head.patch; do \
         git apply --check "${patch}"; \
         git apply --verbose "${patch}"; \
       done \
    && python3 -m py_compile \
       vllm/_xpu_ops.py \
       vllm/model_executor/layers/fused_moe/experts/xpu_moe.py \
       vllm/model_executor/layers/quantization/compressed_tensors/compressed_tensors_moe/compressed_tensors_moe_wna16.py \
       vllm/model_executor/models/qwen3_5.py \
       vllm/model_executor/models/qwen3_5_mtp.py \
       vllm/model_executor/models/utils.py \
       vllm/model_executor/layers/vocab_parallel_embedding.py \
    && python3 /tmp/tests/check_quantized_lm_head_patch.py \
    && python3 -c 'from importlib.metadata import version; assert version("vllm-xpu-kernels") == "0.1.9"' \
    && rm -rf /tmp/patches /tmp/tests /tmp/vllm_xpu_kernels-0.1.9-cp38-abi3-manylinux_2_28_x86_64.whl

COPY --chmod=0755 docker/serve-release.sh /usr/local/bin/serve-release

LABEL org.opencontainers.image.title="Intel XPU vLLM W4G32 MTP2 runtime" \
      org.opencontainers.image.description="Pinned vLLM XPU runtime for Qwen3.6-35B-A3B compressed-tensors W4G32 lm_head and MTP2" \
      org.opencontainers.image.source="${SOURCE_URL}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.licenses="NOASSERTION" \
      io.github.intel-xpu-vllm.base-digest="sha256:7576b5ef5b63076567fc56231525db34193ed6103654d45cd95f3f5448d2d0e1" \
      io.github.intel-xpu-vllm.xpu-kernels="0.1.9" \
      io.github.intel-xpu-vllm.profile="qwen35-w4g32-mtp2"

CMD ["serve-release"]
