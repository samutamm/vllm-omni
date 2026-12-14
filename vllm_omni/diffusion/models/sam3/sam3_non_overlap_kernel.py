# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One-pass Triton version of the SAM 3 non-overlapping-mask constraint.

Eager ``argmax(dim=0)``, an equality against ``arange`` and ``where``/``clamp`` read the [N, H*W] score tensor several
times with a strided reduction. The kernel finds each pixel's best object (lowest index on ties, like ``torch.argmax``)
and writes the result in a second read of the same column. Results are bit-identical to eager for non-NaN scores.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - triton ships with the GPU builds of torch
    triton = None

_OBJECTS_PER_STEP = 32
_PIXELS_PER_PROGRAM = 64

if triton is not None:

    @triton.jit
    def _non_overlap_kernel(x_ptr, out_ptr, objects, pixels, object_step: tl.constexpr, pixel_block: tl.constexpr):
        pix = tl.program_id(0) * pixel_block + tl.arange(0, pixel_block)
        pix_ok = pix < pixels
        best = tl.full([pixel_block], float("-inf"), dtype=tl.float32)
        owner = tl.zeros([pixel_block], dtype=tl.int32)
        for n0 in range(0, objects, object_step):
            n = n0 + tl.arange(0, object_step)[:, None]
            ok = (n < objects) & pix_ok[None, :]
            v = tl.load(x_ptr + n * pixels + pix[None, :], mask=ok, other=float("-inf")).to(tl.float32)
            chunk_best = tl.max(v, axis=0)
            chunk_owner = tl.argmax(v, axis=0).to(tl.int32) + n0
            better = chunk_best > best  # strict: an earlier object keeps a tie
            owner = tl.where(better, chunk_owner, owner)
            best = tl.where(better, chunk_best, best)
        for n0 in range(0, objects, object_step):
            n = n0 + tl.arange(0, object_step)[:, None]
            ok = (n < objects) & pix_ok[None, :]
            v = tl.load(x_ptr + n * pixels + pix[None, :], mask=ok, other=0.0)
            kept = tl.where(n == owner[None, :], v, tl.minimum(v, -10.0))
            tl.store(out_ptr + n * pixels + pix[None, :], kept, mask=ok)


def can_use_non_overlap_kernel(pred_masks: torch.Tensor) -> bool:
    return (
        triton is not None
        and pred_masks.is_cuda
        and pred_masks.is_floating_point()
        and pred_masks.is_contiguous()
        and pred_masks.dim() == 4
        and pred_masks.numel() > 0
    )


def non_overlapping(pred_masks: torch.Tensor) -> torch.Tensor:
    """Keep only the highest-scoring object at every pixel of [N, 1, H, W] scores; others are clamped to <= -10."""
    objects = pred_masks.size(0)
    pixels = pred_masks.numel() // objects
    out = torch.empty_like(pred_masks)
    grid = (triton.cdiv(pixels, _PIXELS_PER_PROGRAM),)
    _non_overlap_kernel[grid](
        pred_masks, out, objects, pixels, object_step=_OBJECTS_PER_STEP, pixel_block=_PIXELS_PER_PROGRAM, num_warps=4
    )
    return out
