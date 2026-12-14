# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The Triton non-overlapping-mask kernel is bit-identical to the eager formula."""

import pytest
import torch

from vllm_omni.diffusion.models.sam3.sam3_non_overlap_kernel import can_use_non_overlap_kernel, non_overlapping


def _eager(pred_masks):
    owner = torch.argmax(pred_masks, dim=0, keepdim=True)
    keep = owner == torch.arange(pred_masks.size(0), device=pred_masks.device)[:, None, None, None]
    return torch.where(keep, pred_masks, torch.clamp(pred_masks, max=-10.0))


def test_cpu_tensors_use_the_eager_path():
    from vllm_omni.diffusion.models.sam3.sam3_video import _non_overlapping

    x = torch.randn(4, 1, 5, 5) * 8
    assert not can_use_non_overlap_kernel(x)
    assert torch.equal(_non_overlapping(x), _eager(x))
    assert _non_overlapping(x[:1]) is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU and Triton")
@pytest.mark.parametrize("objects", [2, 5, 32, 33, 100])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("side", [7, 33])
def test_kernel_is_bit_identical_including_ties(objects, dtype, side):
    torch.manual_seed(0)
    x = (torch.randn(objects, 1, side, side, device="cuda") * 8).round().to(dtype)  # rounding makes many ties
    x[:, :, :2] = 0  # all-equal columns: the lowest index must win
    assert can_use_non_overlap_kernel(x)
    out = non_overlapping(x)
    assert out.dtype == dtype and torch.equal(out, _eager(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU and Triton")
def test_kernel_declines_non_contiguous_and_integer_inputs():
    x = torch.randn(3, 1, 8, 8, device="cuda")
    assert not can_use_non_overlap_kernel(x.transpose(2, 3))
    assert not can_use_non_overlap_kernel(x.long())
    assert not can_use_non_overlap_kernel(x[:0])
