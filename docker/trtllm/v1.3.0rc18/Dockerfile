ARG TRTLLM_IMAGE=nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc18
FROM ${TRTLLM_IMAGE} AS trtllm

WORKDIR /root/

RUN apt-get update && \
    apt-get install -y --no-install-recommends nvtop rsync dnsutils && \
    rm -rf /var/lib/apt/lists/*

# Patch the installed tensorrt_llm (dist-packages) for Mooncake hidden-state
# capture. Don't import tensorrt_llm at build time to locate it — its __init__
# loads libcuda.so.1, absent until container runtime; patch the path directly.
COPY patches/trtllm/v1.3.0rc18/*.patch /tmp/patches/
RUN cd /usr/local/lib/python3.12/dist-packages && \
    for p in /tmp/patches/*.patch; do patch -p1 < "$p"; done && \
    rm -rf /tmp/patches

COPY . /root/torchspec
# Install the checkout as a regular package; its dependencies include SMG's
# tokenizer. SMG needs grpcio-health-checking, whose newest release would upgrade
# the base image's grpcio and protobuf: hold both at the image's versions.
RUN python3 -m pip freeze | grep -iE '^(grpcio|protobuf)==' > /tmp/base-pins.txt; \
    python3 -m pip install --no-cache-dir -c /tmp/base-pins.txt "/root/torchspec[fa]" && \
    rm -f /tmp/base-pins.txt && \
    rm -rf /root/torchspec/build /root/torchspec/torchspec.egg-info && \
    python3 -c "import smg.tokenizer"

RUN pip uninstall -y mooncake-transfer-engine || true && \
    pip install --no-cache-dir --no-deps --force-reinstall \
        mooncake-transfer-engine-cuda13==0.3.11.post1

RUN chmod 755 /usr/local/lib/python3.12/dist-packages/mooncake/mooncake_master || true
RUN if [ -f /usr/local/lib/python3.12/dist-packages/mooncake/cli.py ]; then \
      sed -i 's/os.chmod(bin_path, 0o755)/pass/' /usr/local/lib/python3.12/dist-packages/mooncake/cli.py; \
    fi

# Import from outside the checkout, so this fails if the wheel is missing modules.
RUN cd / && python3 -c "import torchspec.models.target, torchspec.train_entry"

WORKDIR /root/torchspec
