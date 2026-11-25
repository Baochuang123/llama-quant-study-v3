"""Fuse half-split RoPE pair scales into the FP16 rows of Llama Q/K projections."""
import torch


def row_factors(attn, pairs):
    """HF GQA maps consecutive query heads to the same KV head."""
    scale = torch.cat((pairs, pairs), dim=-1).to(attn.k_proj.weight.device)
    repeats = attn.q_proj.out_features // attn.k_proj.out_features
    return scale.repeat_interleave(repeats, dim=0), scale.reciprocal()


def scaled_params(linear, factor):
    rows = factor.reshape(-1)
    weight = (linear.weight.float() * rows[:, None]).to(linear.weight.dtype)
    bias = None if linear.bias is None else (linear.bias.float() * rows).to(linear.bias.dtype)
    return weight, bias


@torch.inference_mode()
def fuse_paired_qk_rows(model, pairs):
    """Fold one [layer, KV head, half head dimension] scale array into a fresh model."""
    if model.training or getattr(model, "_paired_smoothing_fused", False):
        raise ValueError("Paired Q/K weight fusion requires a fresh model in evaluation mode")
    layers = model.model.layers
    if (pairs.ndim != 3 or pairs.shape[0] != len(layers) or pairs.dtype != torch.float32
            or not torch.isfinite(pairs).all() or not (pairs > 0).all()):
        raise ValueError("Expected finite positive FP32 scales for every layer, KV head and RoPE pair")
    for layer in layers:
        attn = layer.self_attn
        if (attn.head_dim != pairs.shape[2] * 2 or attn.k_proj.out_features != pairs.shape[1] * attn.head_dim
                or attn.q_proj.out_features % attn.k_proj.out_features
                or any(p.is_meta or p.dtype != torch.float16 for proj in (attn.q_proj, attn.k_proj)
                       for p in proj.parameters())):
            raise ValueError("Q/K rows must be materialized FP16 weights with the expected GQA geometry")

    for layer, pair in zip(layers, pairs):
        attn = layer.self_attn
        for linear, factor in zip((attn.q_proj, attn.k_proj), row_factors(attn, pair)):
            weight, bias = scaled_params(linear, factor)
            linear.weight.copy_(weight)
            if bias is not None:
                linear.bias.copy_(bias)
    model._paired_smoothing_fused = True
