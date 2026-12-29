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


"""Config of the DSpark draft that ships inside DeepSeek V4.1 Flash.

The network is in ``torchspec.models.deepseek_v41``. Its weights come from the target's checkpoint.
"""

from __future__ import annotations

from dataclasses import fields

from torchspec.models.deepseek_v41.config import DeepseekV41DSparkConfig
from torchspec.models.draft.dspark import DSparkConfig

# Names in ``DeepseekV41DSparkConfig`` that a DSpark config has another name for.
_DSPARK_NAMES = {
    "num_layers": "num_hidden_layers",
    "num_heads": "num_attention_heads",
    "target_num_layers": "target_num_hidden_layers",
    "noise_token_id": "mask_token_id",
}


class DeepseekV41DraftConfig(DSparkConfig):
    """A DSpark config whose defaults are the released draft.

    ``target_layer_ids`` follows TorchSpec: a layer id is the output of that layer. DeepSeek names
    the layer that takes it as its input, so its ids are higher by one.
    """

    model_type = "deepseek_v41_dspark"

    def __init__(self, **kwargs):
        released = DeepseekV41DSparkConfig()
        for field in fields(released):
            if field.name != "target_layer_ids":
                name = _DSPARK_NAMES.get(field.name, field.name)
                kwargs.setdefault(name, getattr(released, field.name))
        if kwargs.get("target_layer_ids") is None:
            kwargs["target_layer_ids"] = [layer - 1 for layer in released.target_layer_ids]
        kwargs.setdefault("num_target_layers", len(kwargs["target_layer_ids"]))
        kwargs.setdefault("num_key_value_heads", kwargs["num_attention_heads"])
        kwargs.setdefault("intermediate_size", kwargs["moe_inter_dim"])
        kwargs.setdefault("target_hidden_size", kwargs["hidden_size"])
        super().__init__(**kwargs)

    @property
    def shape(self) -> DeepseekV41DSparkConfig:
        """The same settings as the network takes them."""
        values = {
            field.name: getattr(self, _DSPARK_NAMES.get(field.name, field.name))
            for field in fields(DeepseekV41DSparkConfig)
        }
        values["target_layer_ids"] = tuple(layer + 1 for layer in self.target_layer_ids)
        return DeepseekV41DSparkConfig(**values)
