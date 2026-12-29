FROM vllm/vllm-openai:v0.35.0@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56 AS base

# Compile against the runtime base for matching architecture and libc.
FROM base AS torchspec-builder
COPY . /tmp/torchspec
RUN bash /tmp/torchspec/bindings/smg-tokenizer/build-wheel.sh

FROM base AS runtime

# Without this, Kimi K3 captures the plain residual instead of the AttnRes
# stream, which gives wrong training targets.
ENV VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=1

ARG TORCHSPEC_SOURCE_REV=unknown
# The commit the base image reports as VLLM_BUILD_COMMIT. It is ahead of the
# v0.35.0 tag, with the same vllm package source.
ARG VLLM_SOURCE_REV=e16080dbffc222034c85eb8cc0bcce00a2ef0463

LABEL org.opencontainers.image.title="TorchSpec vLLM image" \
      org.opencontainers.image.description="vLLM with TorchSpec and Qwen3.5 pipeline-parallel hidden-state support" \
      org.opencontainers.image.base.name="vllm/vllm-openai:v0.35.0" \
      org.opencontainers.image.base.digest="sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56" \
      org.opencontainers.image.vllm.revision="${VLLM_SOURCE_REV}" \
      org.opencontainers.image.torchspec.revision="${TORCHSPEC_SOURCE_REV}"

WORKDIR /root/

RUN apt-get update && \
    apt-get install -y --no-install-recommends nvtop patch rsync dnsutils && \
    rm -rf /var/lib/apt/lists/*

COPY patches/vllm/v0.35.0/series patches/vllm/v0.35.0/*.patch /tmp/patches/
RUN cd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')" && \
    while read -r p; do \
      case "$p" in ''|'#'*) continue;; esac; \
      echo "applying $p"; \
      patch -p1 --batch --forward --fuzz=0 < "/tmp/patches/$p" || exit 1; \
    done < /tmp/patches/series && \
    python3 -m compileall -q \
      vllm/config/vllm.py \
      vllm/model_executor/models/qwen3_5.py \
      vllm/model_executor/models/qwen3_next.py \
      vllm/models/deepseek_v41/nvidia/model.py \
      vllm/models/deepseek_v41/nvidia/vl_model.py \
      vllm/models/qwen3_5/nvidia/model.py \
      vllm/v1/core/sched/async_scheduler.py \
      vllm/v1/core/sched/scheduler.py \
      vllm/v1/engine/input_processor.py \
      vllm/v1/worker/gpu/async_utils.py \
      vllm/v1/worker/gpu/model_runner.py \
      vllm/v1/worker/gpu/spec_decode/extract_hidden_states_config.py && \
    rm -rf /tmp/patches

# Install this checkout as one wheel, then resolve its Python dependencies.
COPY --from=torchspec-builder /opt/torchspec-wheels/ /tmp/torchspec-wheels/
RUN python3 -m pip install --no-cache-dir --no-deps --force-reinstall /tmp/torchspec-wheels/*.whl && \
    python3 -c "from torchspec_smg import Tokenizer, build_features; assert build_features == 'default'" && \
    rm -rf /tmp/torchspec-wheels

# vLLM pins apache-tvm-ffi exactly, and some flash-attn-4 releases need a newer
# one. Hold the base version so pip picks a compatible flash-attn-4. torch pins an
# older NCCL than the one vLLM built DeepEP against, and pip downgrades to it here,
# so put the base image's version back.
COPY . /root/torchspec
RUN NCCL_VERSION="$(python3 -c 'from importlib.metadata import version; print(version("nvidia-nccl-cu13"))')" && \
    python3 -m pip install --no-cache-dir \
      "torchspec[fa]==$(python3 -c 'from importlib.metadata import version; print(version("torchspec"))')" \
      "apache-tvm-ffi==$(python3 -c 'from importlib.metadata import version; print(version("apache-tvm-ffi"))')" && \
    python3 -m pip install --no-cache-dir --no-deps "nvidia-nccl-cu13==${NCCL_VERSION}"

# The base ships Mooncake as mooncake-transfer-engine-cuda13, which does not
# satisfy TorchSpec's mooncake-transfer-engine requirement, so the step above
# installs the CUDA 12 wheel over it. Restore the base version and verify it.
RUN MOONCAKE_VERSION="$(python3 -c 'from importlib.metadata import version; print(version("mooncake-transfer-engine-cuda13"))')" && \
    python3 -m pip uninstall -y \
      mooncake-transfer-engine mooncake-transfer-engine-cuda13 && \
    python3 -m pip install --no-cache-dir --no-deps \
      "mooncake-transfer-engine-cuda13==${MOONCAKE_VERSION}" && \
    ldd "$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')/mooncake/engine.so" \
      | grep -q 'libcudart.so.13'

# Import from outside the checkout, so this fails if the wheel is missing modules.
RUN cd / && python3 -c "import torchspec.models.target, torchspec.train_entry"

WORKDIR /root/torchspec
