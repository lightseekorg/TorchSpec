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

import copy
from typing import Optional


def _copy_config_value(value):
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return copy.deepcopy(value)


def _normalize_rope_scaling(rope_scaling):
    if rope_scaling is None:
        return None

    normalized = _copy_config_value(rope_scaling)
    if not isinstance(normalized, dict):
        return normalized

    scaling_type = normalized.get("rope_type", normalized.get("type"))
    if scaling_type == "yarn":
        yarn_defaults = {
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 0.0,
        }
        for key, default in yarn_defaults.items():
            if normalized.get(key) is None:
                normalized[key] = default

    return normalized


def resolve_rope_theta(config, default: Optional[float] = 10000.0) -> Optional[float]:
    """Return the RoPE base a config asks for, wherever it happens to be stored.

    transformers 5.x keeps `rope_theta` inside `rope_parameters` instead of as a
    top-level attribute, so reading the attribute alone silently yields `default`
    for any config loaded from such a checkpoint — a draft then trains against
    frequencies for 10000 while its config declares something else entirely.

    Configs written by this repo (`DFlashConfig` and friends) declare the
    attribute themselves and have no `rope_parameters`, so the attribute is
    preferred and those paths are unaffected. The two disagree only if a stale
    legacy value was left behind next to an updated block, which is ambiguous
    enough to refuse rather than silently resolve.

    Pass `default=None` to distinguish "declared nowhere" from a real value.
    """
    top_level = getattr(config, "rope_theta", None)
    params = getattr(config, "rope_parameters", None)
    nested = params.get("rope_theta") if isinstance(params, dict) else None

    if top_level is not None and nested is not None and float(top_level) != float(nested):
        raise ValueError(
            f"Conflicting rope_theta: attribute is {top_level} but rope_parameters "
            f"carries {nested}. Remove the stale top-level value, or set both to the "
            "base the checkpoint was trained with."
        )
    if top_level is not None:
        return float(top_level)
    if nested is not None:
        return float(nested)
    return None if default is None else float(default)
