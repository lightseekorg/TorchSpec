# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import argparse
import os
import socket
from pathlib import Path
from typing import List

import ray
from transformers import AutoConfig, PretrainedConfig

from torchspec.utils.logging import logger


def get_current_node_ip():
    address = ray._private.services.get_node_ip_address()
    # strip ipv6 address
    address = address.strip("[]")
    return address


def _is_port_available(port):
    """Return whether a port is available."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("", port))
            s.listen(1)
            return True
        except OSError:
            return False
        except OverflowError:
            return False


def get_free_port(start_port=10000, consecutive=1):
    # find the port where port, port + 1, port + 2, ... port + consecutive - 1 are all available
    port = start_port
    while not all(_is_port_available(port + i) for i in range(consecutive)):
        port += 1
    return port


def _to_local_gpu_id(physical_gpu_id: int) -> int:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not cvd:
        return physical_gpu_id  # no remapping
    # CUDA_VISIBLE_DEVICES can be like "4,5,6,7"
    visible = [int(x) for x in cvd.split(",") if x.strip() != ""]
    # In a remapped process, valid torch device indices are 0..len(visible)-1
    if physical_gpu_id in visible:
        return visible.index(physical_gpu_id)
    # If we're already getting local IDs, allow them
    if 0 <= physical_gpu_id < len(visible):
        return physical_gpu_id
    raise RuntimeError(
        f"GPU id {physical_gpu_id} is not valid under CUDA_VISIBLE_DEVICES={cvd}. "
        f"Expected one of {visible} (physical) or 0..{len(visible) - 1} (local)."
    )


def get_default_eagle3_aux_layer_ids(model_path: str) -> List[int]:
    """Get default auxiliary hidden state layer IDs for EAGLE3.

    Args:
        model_path: Path to the HuggingFace model checkpoint.

    Returns:
        List of 3 layer IDs: [1, num_layers // 2 - 1, num_layers - 4]
    """
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config = getattr(config, "text_config", config)
    return default_eagle3_aux_layer_ids(config.num_hidden_layers)


def default_eagle3_aux_layer_ids(num_layers: int) -> List[int]:
    return [1, num_layers // 2 - 1, num_layers - 4]


def eagle3_num_aux_layers(draft_config) -> int:
    """How many captured layers an EAGLE3 draft takes as input."""
    count = getattr(draft_config, "num_aux_hidden_states", None)
    if count is None:
        eagle_config = getattr(draft_config, "eagle_config", None) or {}
        count = len(eagle_config.get("eagle_aux_hidden_state_layer_ids") or []) or 3
    return count


def resolve_target_num_hidden_layers(
    args: argparse.Namespace, *, local_files_only: bool = True
) -> int | None:
    """Read target depth from configuration data without loading model code."""
    target_model_path = getattr(args, "target_model_path", None)
    if not target_model_path or not isinstance(target_model_path, str):
        return None

    try:
        target_config, _ = PretrainedConfig.get_config_dict(
            str(Path(target_model_path).expanduser()),
            local_files_only=local_files_only,
            cache_dir=getattr(args, "model_download_dir", None),
        )
        text_config = target_config.get("text_config")
        depth = text_config.get("num_hidden_layers") if isinstance(text_config, dict) else None
        if depth is None:
            depth = target_config.get("num_hidden_layers")
        return int(depth) if depth is not None else None
    except (OSError, TypeError, ValueError):
        return None


def get_target_num_hidden_layers(args, *, local_files_only: bool = False) -> int | None:
    """Read target depth, through the config class if the config data does not state it."""
    depth = resolve_target_num_hidden_layers(args, local_files_only=local_files_only)
    target_model_path = getattr(args, "target_model_path", None)
    if depth or not target_model_path:
        return depth
    # A config may leave the depth to its class, or name it differently. Most engines also read it
    # from the default cache, not from model_download_dir.
    try:
        config = AutoConfig.from_pretrained(
            str(Path(target_model_path).expanduser()),
            local_files_only=local_files_only,
            trust_remote_code=bool(getattr(args, "trust_remote_code", False)),
        )
    except Exception as error:  # The model's own config code can raise anything.
        logger.warning("Could not read the config of %s: %s", target_model_path, error)
        return None
    return getattr(getattr(config, "text_config", config), "num_hidden_layers", None)
