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

"""The DSpark draft of DeepSeek V4.1 Flash: model, loader, training objective and export.

The objective is not exported here, because it imports the other drafts, whose registry imports
this package.
"""

from torchspec.models.deepseek_v41.config import (
    MODEL_ID,
    MODEL_REVISION,
    DeepseekV41DSparkConfig,
)
from torchspec.models.deepseek_v41.export import export_draft
from torchspec.models.deepseek_v41.loader import (
    FrozenAssets,
    attach_quant_scales,
    load_draft_weights,
    load_frozen_assets,
)
from torchspec.models.deepseek_v41.model import V41DSparkDraft

__all__ = [
    "MODEL_ID",
    "MODEL_REVISION",
    "DeepseekV41DSparkConfig",
    "FrozenAssets",
    "V41DSparkDraft",
    "attach_quant_scales",
    "export_draft",
    "load_draft_weights",
    "load_frozen_assets",
]
