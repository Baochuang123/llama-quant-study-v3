"""BitMoD W4/G128 QDQ for AWQ AutoScale, AutoClip and final weight export.

Matches AWQ-BitMoD/awq/quantize/auto_dtype.py (BitMoD commit e445a5f3).
The AWQ fork uses unclamped FP16 scales and nearest FP16 squared distance.
"""
from functools import lru_cache

import numpy as np
import torch

if __package__:
    from .bitmod import _BASE_LEVELS, _EXTRA_LEVELS
else:  # Called from the standalone AWQ worker.
    from bitmod import _BASE_LEVELS, _EXTRA_LEVELS

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


@lru_cache(maxsize=8)
def _level_table(device):
    # All normalized weights are FP16. Tabulating the literal distance test once
    # preserves its first-level tie rule while avoiding a 16 x weight expansion.
    x = np.arange(65536, dtype=np.uint16).view(np.float16)
    table = np.empty((4, x.size), dtype=np.float16)
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        for index, extra in enumerate(_EXTRA_LEVELS):
            levels = np.array(sorted((*_BASE_LEVELS, extra)), dtype=np.float16)
            distances = np.square(x[:, None] - levels[None, :])
            table[index] = levels[distances.argmin(axis=1)]
    return torch.from_numpy(table).to(device)


if triton is not None:
    @triton.jit
    def _choose_formats(weights, table, result, scales_out, groups, ROWS: tl.constexpr,
                        RETURN_SCALES: tl.constexpr):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        offsets = rows[:, None] * 128 + tl.arange(0, 128)[None, :]
        values = tl.load(weights + offsets, mask=rows[:, None] < groups, other=0).to(tl.float32)
        peak = tl.max(tl.abs(values), 1)
        best_error = tl.full((ROWS,), 1000., tl.float32)
        selected = tl.full((ROWS, 128), 0., tl.float32)
        best_scale = tl.full((ROWS,), 0., tl.float32)
        for fmt in tl.static_range(4):
            qmax = 12. if fmt < 2 else 16.
            step = (peak / qmax).to(tl.float16).to(tl.float32)
            normalized = tl.div_rn(values, step[:, None]).to(tl.float16)
            bits = normalized.to(tl.uint16, bitcast=True).to(tl.int32)
            level = tl.load(table + fmt * 65536 + bits).to(tl.float32)
            candidate = (level * step[:, None]).to(tl.float16).to(tl.float32)
            difference = (candidate - values).to(tl.float16).to(tl.float32)
            squared = (difference * difference).to(tl.float16).to(tl.float32)
            mse = (tl.sum(squared, 1) / 128.).to(tl.float16).to(tl.float32)
            better = mse < best_error
            selected = tl.where(better[:, None], candidate, selected)
            best_scale = tl.where(better, step, best_scale)
            best_error = tl.where(better, mse, best_error)
        tl.store(result + offsets, selected, mask=rows[:, None] < groups)
        if RETURN_SCALES:
            tl.store(scales_out + rows, best_scale, mask=rows < groups)


def _torch_groups(groups, table, output, scale_output):
    for start in range(0, len(groups), 8192):
        values = groups[start:start + 8192]
        peak = values.abs().amax(dim=1, keepdim=True)
        best_error = torch.full_like(peak, 1000.)
        best_scale = torch.zeros_like(peak)
        selected = torch.zeros_like(values)
        for fmt, qmax in enumerate((12, 12, 16, 16)):
            step = peak / qmax
            bits = (values / step).view(torch.int16).int() & 65535
            candidate = table[fmt][bits] * step
            mse = (candidate - values).square().mean(dim=1, keepdim=True)
            better = mse < best_error
            selected = torch.where(better, candidate, selected)
            best_scale = torch.where(better, step, best_scale)
            best_error = torch.where(better, mse, best_error)
        output[start:start + len(values)].copy_(selected)
        if scale_output is not None:
            scale_output[start:start + len(values)].copy_(best_scale.flatten())


@torch.no_grad()
def pseudo_quantize_tensor(w, n_bit=8, zero_point=True, q_group_size=-1, inplace=False, get_scale_zp=False):
    """Select an FP4 format per input group; preserve the AWQ caller's tensor shape."""
    if n_bit != 4 or q_group_size != 128 or w.shape[-1] % 128 or w.dtype != torch.float16:
        raise ValueError("AWQ + BitMoD expects FP16 weights with complete W4/G128 groups")
    groups = w.contiguous().view(-1, 128)
    output = torch.empty_like(groups)
    scales = groups.new_empty(len(groups)) if get_scale_zp else None
    table = _level_table(groups.device)
    if groups.is_cuda and triton is not None:
        rows = 16
        _choose_formats[(triton.cdiv(len(groups), rows),)](
            groups, table, output, scales if get_scale_zp else output, len(groups),
            ROWS=rows, RETURN_SCALES=get_scale_zp, num_warps=4, enable_fp_fusion=False,
        )
    else:
        _torch_groups(groups, table, output, scales)
    weight = output.reshape_as(w)
    if inplace:
        w.copy_(weight)
        weight = w
    if get_scale_zp:
        scales = scales.view(w.shape[0], -1)
        return weight, scales, torch.zeros_like(scales)
    return weight
