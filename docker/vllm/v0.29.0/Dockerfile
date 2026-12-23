FROM vllm/vllm-openai:v0.29.0@sha256:c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1 AS base

# Compile against the runtime base for matching architecture and libc.
FROM base AS torchspec-builder
COPY . /tmp/torchspec
RUN bash /tmp/torchspec/bindings/smg-tokenizer/build-wheel.sh

FROM base AS runtime

WORKDIR /root/

RUN apt-get update && \
    apt-get install -y --no-install-recommends nvtop rsync dnsutils && \
    rm -rf /var/lib/apt/lists/*

# Install this checkout as one wheel, then resolve its Python dependencies.
COPY --from=torchspec-builder /opt/torchspec-wheels/ /tmp/torchspec-wheels/
RUN python3 -m pip install --no-cache-dir --no-deps --force-reinstall /tmp/torchspec-wheels/*.whl && \
    python3 -c "from torchspec_smg import Tokenizer, build_features; assert build_features == 'default'" && \
    rm -rf /tmp/torchspec-wheels

# vLLM pins apache-tvm-ffi exactly, and some flash-attn-4 releases need a newer
# one. Hold the base version so pip picks a compatible flash-attn-4.
COPY . /root/torchspec
RUN python3 -m pip install --no-cache-dir \
      "torchspec[fa]==$(python3 -c 'from importlib.metadata import version; print(version("torchspec"))')" \
      "apache-tvm-ffi==$(python3 -c 'from importlib.metadata import version; print(version("apache-tvm-ffi"))')"

# The base ships Mooncake as mooncake-transfer-engine-cuda13, which does not
# satisfy TorchSpec's mooncake-transfer-engine requirement, so the step above
# installs the CUDA 12 wheel over it. Restore the base version and verify it.
RUN MOONCAKE_VERSION="$(python3 -c 'from importlib.metadata import version; print(version("mooncake-transfer-engine-cuda13"))')" && \
    python3 -m pip uninstall -y \
      mooncake-transfer-engine mooncake-transfer-engine-cuda13 && \
    python3 -m pip install --no-cache-dir --no-deps \
      "mooncake-transfer-engine-cuda13==${MOONCAKE_VERSION}" && \
    ldd /usr/local/lib/python3.12/dist-packages/mooncake/engine.so \
      | grep -q 'libcudart.so.13'

WORKDIR /root/torchspec
