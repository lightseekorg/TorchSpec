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

"""TorchSpec - Torch native spec decode training framework."""

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Eagle3Model": ("torchspec.models", "Eagle3Model"),
    "DFlashModel": ("torchspec.models.dflash", "DFlashModel"),
    "DFlashConfig": ("torchspec.models.draft.dflash", "DFlashConfig"),
    "DFlashDraftModel": ("torchspec.models.draft.dflash", "DFlashDraftModel"),
    "DFlash2Model": ("torchspec.models.dflash2", "DFlash2Model"),
    "DFlash2Config": ("torchspec.models.draft.dflash2", "DFlash2Config"),
    "DFlash2DraftModel": ("torchspec.models.draft.dflash2", "DFlash2DraftModel"),
    "DSparkModel": ("torchspec.models.dspark", "DSparkModel"),
    "DSparkConfig": ("torchspec.models.draft.dspark", "DSparkConfig"),
    "DSparkDraftModel": ("torchspec.models.draft.dspark", "DSparkDraftModel"),
    "AutoDraftModelConfig": ("torchspec.models.draft", "AutoDraftModelConfig"),
    "AutoEagle3DraftModel": ("torchspec.models.draft", "AutoEagle3DraftModel"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        value = getattr(import_module(module_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_LAZY_EXPORTS)
