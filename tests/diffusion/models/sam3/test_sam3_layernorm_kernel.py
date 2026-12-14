# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The Triton channels-first LayerNorm against the eager module and an fp64 reference."""

import pytest
import torch

from vllm_omni.diffusion.models.sam3.sam3_layernorm_kernel import can_use_layernorm2d_kernel, layernorm2d
from vllm_omni.diffusion.models.sam3.sam3_multiplex_tracker import Sam3MultiplexLayerNorm2d


def _module(channels, device):
    torch.manual_seed(0)
    module = Sam3MultiplexLayerNorm2d(channels).to(device)
    module.weight.data.uniform_(0.5, 1.5)
    module.bias.data.normal_()
    return module


def _reference(x, module):
    x = x.double()
    mean = x.mean(1, keepdim=True)
    normalized = (x - mean) / torch.sqrt((x - mean).pow(2).mean(1, keepdim=True) + module.eps)
    return module.weight.double()[:, None, None] * normalized + module.bias.double()[:, None, None]


def test_cpu_inputs_use_the_eager_module():
    module = _module(8, "cpu")
    x = torch.randn(2, 8, 5, 5)
    assert not can_use_layernorm2d_kernel(x)
    torch.testing.assert_close(module(x).double(), _reference(x, module), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU and Triton")
@pytest.mark.parametrize("channels", [3, 16, 64, 100, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 7, 9), (2, 24, 24)])
def test_kernel_is_accurate_and_returns_the_eager_dtype(channels, dtype, shape):
    module = _module(channels, "cuda")
    x = (torch.randn(shape[0], channels, *shape[1:], device="cuda") * 3 + 1).to(dtype)
    assert can_use_layernorm2d_kernel(x)
    out = layernorm2d(x, module.weight, module.bias, module.eps)
    assert out.dtype == torch.float32 and out.shape == x.shape and out.is_contiguous()
    torch.testing.assert_close(out.double(), _reference(x, module), atol=2e-5, rtol=2e-5)
    assert module(x).dtype == out.dtype


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU and Triton")
def test_kernel_declines_non_contiguous_and_empty_inputs():
    x = torch.randn(2, 8, 5, 5, device="cuda")
    assert not can_use_layernorm2d_kernel(x.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2))
    assert not can_use_layernorm2d_kernel(x[:, :4])
    assert not can_use_layernorm2d_kernel(x[:0])
    module = _module(8, "cuda")
    channels_last = x.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    torch.testing.assert_close(module(channels_last).double(), _reference(channels_last, module), atol=1e-4, rtol=1e-4)
