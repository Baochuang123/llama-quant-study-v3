"""Fake quantizers used at the explicit Llama projection and cache inputs."""
import torch


def activation_qdq(x, mode):
    """One dynamic FP32 scale per token, reducing over all projection inputs."""
    if mode == "fp16":
        return x
    values = x.float()
    if mode == "int8":
        bound = 127.0
    elif mode == "fp8_e4m3":
        bound = torch.finfo(torch.float8_e4m3fn).max  # 448
    else:
        raise ValueError(f"Unknown activation format: {mode}")

    peak = values.abs().amax(dim=-1, keepdim=True)
    step = torch.where(peak > 0, peak / bound, 1.0)
    normalized = (values / step).clamp_(-bound, bound)
    if mode == "int8":
        codes = normalized.round_()
    else:
        codes = normalized.to(torch.float8_e4m3fn).float()
    return (codes * step).to(x.dtype)


def qserve_kv4_qdq(x):
    """QServe fine-grained UINT4 with FP16 scale and fractional zero point.

    Input shape is [batch, native KV head, token, head_dim]. Model the cache
    store and load numerics for every token in a causal accuracy evaluation.
    OmniServe 02b2925aa6fa: fine_grained_common/applyBiasRopeUpdateKVCache.h
    and common/decoderMaskedMultiheadAttentionUtils.h (store/load_4bit path).
    """
    values = x.float()
    low, high = torch.aminmax(values, dim=-1, keepdim=True)
    span = high - low
    step = (span / 15).half().float()
    # A constant vector is exactly representable by one offset. For a nonzero
    # span too small for an FP16 step, choose the closest positive FP16 step.
    min_step = 2.0 ** -24
    underflow = step == 0
    denom = torch.where(underflow, 15 * min_step, span)
    step = torch.where(underflow, min_step, step)
    zero = (-15.0 * torch.where(span == 0, 0.0, low) / denom).half().float()
    # CUDA rounds to a saturated uint8, then packs its low four bits.
    encoded = torch.addcmul(zero, values, step.reciprocal())
    nibble = encoded.round_().clamp_(0, 255).to(torch.uint8).bitwise_and_(15)
    # The cache load uses half2 FMA with a pre-rounded half bias.
    offset = (-step * zero).half().float()
    restored = torch.addcmul(offset, nibble.float(), step)
    return torch.where(span == 0, values, restored).to(x.dtype)
