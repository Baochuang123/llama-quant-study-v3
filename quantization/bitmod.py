"""Standalone BitMoD W4 weight QDQ, evaluated independently of AWQ.

Reference: bitmod_quant/quant_utils/quant_weight.py, search_datatype("mixed_bitmod")
in abdelfattah-lab/BitMoD-HPCA-25 at e445a5f31100a5057b4c5c4373da223ce95f1c3b.
See LICENSE-BitMoD for the reference implementation's license.
"""
import torch


REFERENCE_COMMIT = "e445a5f31100a5057b4c5c4373da223ce95f1c3b"

# Each extended FP4 format uses the same 15 values plus one extra signed level.
_BASE_LEVELS = (-12, -8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8, 12)
_EXTRA_LEVELS = (10, -10, 16, -16)  # ER+, ER-, EA+, EA-; first wins MSE ties.


@torch.no_grad()
def bitmod_w4(weight: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Select one of four FP4 formats per contiguous group of a projection row."""
    if weight.ndim != 2 or weight.dtype != torch.float16:
        raise ValueError("BitMoD W4 expects a 2D FP16 projection weight")
    if group_size < 1 or weight.size(1) % group_size:
        raise ValueError("group_size must be positive and divide the input dimension")

    formats = []
    for extra in _EXTRA_LEVELS:
        levels = weight.new_tensor(sorted((*_BASE_LEVELS, extra)))
        boundaries = (levels[:-1] + levels[1:]) * 0.5
        formats.append((levels, boundaries, max(12, abs(extra))))

    groups = weight.reshape(-1, group_size)
    result = torch.empty_like(groups, memory_format=torch.contiguous_format)
    groups_per_chunk = max(1, (1 << 20) // group_size)
    for start in range(0, groups.size(0), groups_per_chunk):
        values = groups[start:start + groups_per_chunk].contiguous()
        absmax = values.abs().amax(dim=-1, keepdim=True)
        # Match the reference's FP16 candidate MSE, initial bound and strict update.
        best_error = torch.full_like(absmax, 1e3)
        selected = torch.zeros_like(values)
        for levels, boundaries, qmax in formats:
            scale = (absmax / qmax).clamp(min=1e-5, max=1e4)
            # The reference chooses the lower level at an exact midpoint.
            index = torch.bucketize(values / scale, boundaries, right=False, out_int32=True)
            candidate = levels[index] * scale
            error = (candidate - values).square().mean(dim=-1, keepdim=True)
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            selected = torch.where(better, candidate, selected)
        result[start:start + len(values)].copy_(selected)
    return result.reshape_as(weight)
