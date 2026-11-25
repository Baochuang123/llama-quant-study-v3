"""Calibrate half-split RoPE pairs and fold static smoothing into Llama Q/K rows."""
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import transformers
from filelock import FileLock
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from .paired_weights import fuse_paired_qk_rows, row_factors, scaled_params
from .weights import CALIBRATION_SHA, base_signature


DEFAULT_ALPHA = 0.5
EPSILON = 1e-6
WINDOW = 2048


def _pair_scales(maxima, alpha):
    first, second = maxima.chunk(2, dim=-1)
    return torch.maximum(first, second).clamp_min(EPSILON).pow(alpha)


def _calibrate(model, windows, alpha):
    """The native HF cache exposes K after RoPE and before any KV4 conversion."""
    device = model.get_input_embeddings().weight.device
    maxima = None
    for window in windows:
        cache = model.model(input_ids=window[None].to(device), use_cache=True).past_key_values
        batch_peaks = torch.stack([layer.keys.abs().amax(dim=(0, 2)).float() for layer in cache.layers])
        maxima = batch_peaks if maxima is None else torch.maximum(maxima, batch_peaks)
        del cache
    return _pair_scales(maxima, alpha).cpu().numpy()


def _scale_digest(scales):
    return hashlib.sha256(scales.astype("<f4", copy=False).tobytes()).hexdigest()


def _load_scales(model, windows, directory, recipe):
    directory.mkdir(parents=True, exist_ok=True)
    recipe_text = json.dumps(recipe, sort_keys=True)
    name = hashlib.sha256(recipe_text.encode()).hexdigest()
    path = directory / (name + ".npz")
    cfg = model.config
    attn = model.model.layers[0].self_attn
    shape = (cfg.num_hidden_layers, cfg.num_key_value_heads, attn.head_dim // 2)
    with FileLock(str(path) + ".lock"):
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                scales = archive["pair_scales"]
                if archive["recipe"].item() != recipe_text or archive["sha256"].item() != _scale_digest(scales):
                    raise ValueError(f"Paired smoothing calibration checksum or recipe mismatch: {path}")
        else:
            print(f"Calibrating FP16 post-RoPE K on {len(windows)} Pile windows of {WINDOW} tokens", flush=True)
            scales = _calibrate(model, windows, recipe["alpha"])
        if (scales.shape != shape or scales.dtype != np.float32 or not np.isfinite(scales).all()
                or np.any(scales <= 0)):
            raise ValueError("Invalid per-layer, per-KV-head, per-RoPE-pair scale array")
        digest = _scale_digest(scales)
        if not path.exists():
            with TemporaryDirectory(dir=directory) as temporary:
                pending = Path(temporary) / path.name
                np.savez(pending, pair_scales=scales, recipe=recipe_text, sha256=digest)
                pending.replace(path)
    return torch.from_numpy(scales), path.name, digest


def _head_view(x, head_dim):
    return x.unflatten(-1, (-1, head_dim)).transpose(1, 2)


def _relative_rms(actual, expected):
    """Relative L2 across sampled tokens/features, measured for the worst head."""
    actual, expected = actual.float().flatten(2), expected.float().flatten(2)
    return ((actual - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-8)).max().item()


def _check_fusion(model, pairs, window):
    device = model.get_input_embeddings().weight.device
    # Real token inputs at different positions exercise cross-position RoPE and native GQA.
    index = torch.linspace(0, len(window) - 1, 8, device=device).round().long()
    states = model.model(input_ids=window[None].to(device), use_cache=False, output_hidden_states=True).hidden_states
    reference_inputs = [h.index_select(1, index) for h in states[:-1]]
    del states
    cos, sin = model.model.rotary_emb(reference_inputs[0], index[None])
    metrics = {"post_rope_q_relative_rms": 0.0, "post_rope_k_relative_rms": 0.0,
               "attention_score_relative_rms": 0.0}
    if len(reference_inputs) != len(pairs):
        raise ValueError("Calibration samples do not cover each layer")
    for layer, sample, pair in zip(model.model.layers, reference_inputs, pairs):
        attn = layer.self_attn
        x = layer.input_layernorm(sample)
        q_ref = _head_view(attn.q_proj(x), attn.head_dim)
        k_ref = _head_view(attn.k_proj(x), attn.head_dim)
        q_ref, k_ref = apply_rotary_pos_emb(q_ref, k_ref, cos, sin)
        q_factor, k_factor = row_factors(attn, pair)
        q = _head_view(F.linear(x, *scaled_params(attn.q_proj, q_factor)), attn.head_dim)
        k = _head_view(F.linear(x, *scaled_params(attn.k_proj, k_factor)), attn.head_dim)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        repeats = q.shape[1] // k.shape[1]
        scores = q.float() @ k.float().repeat_interleave(repeats, dim=1).transpose(-1, -2)
        ref_scores = q_ref.float() @ k_ref.float().repeat_interleave(repeats, dim=1).transpose(-1, -2)
        errors = (_relative_rms(q, q_ref.float() * q_factor[:, None, :]),
                  _relative_rms(k, k_ref.float() * k_factor[:, None, :]),
                  _relative_rms(scores.tril(), ref_scores.tril()))
        for key, error in zip(metrics, errors):
            if not np.isfinite(error) or error > 0.01:
                raise ValueError(f"FP16 paired fusion check failed at layer {attn.layer_idx}: {key}={error}")
            metrics[key] = max(metrics[key], error)
    # Up to 1% relative RMS allows for FP16 weight, projection and RoPE rounding.
    return {**metrics, "worst_over": "all layers and heads", "tolerance": 0.01,
            "position_ids": index.tolist(), "reference": "same layer input, unsmoothed KV16"}


@torch.inference_mode()
def prepare_paired_smoothing(model, calibration_path, artifact_dir, *, alpha=DEFAULT_ALPHA):
    """Apply once to the fresh FP16 baseline. Return JSON-safe calibration and validation details."""
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Paired smoothing alpha must be finite and nonnegative")
    if model.training or getattr(model, "_paired_smoothing_fused", False):
        raise ValueError("Paired smoothing requires a fresh FP16 model in evaluation mode")
    for block in model.model.layers:
        attn = block.self_attn
        if (attn.head_dim % 2 or attn.q_proj.out_features % attn.k_proj.out_features
                or attn.k_proj.weight.dtype != torch.float16 or attn.q_proj.weight.dtype != torch.float16
                or getattr(attn, "kv_format", "fp16") != "fp16"):
            raise ValueError("Expected unquantized FP16 Llama GQA projections with full half-split RoPE")
    source = np.load(calibration_path, allow_pickle=False)
    digest = hashlib.sha256(source.astype("<i8", copy=False).tobytes()).hexdigest()
    if source.shape != (124, 512) or source.dtype != np.int64 or digest != CALIBRATION_SHA:
        raise ValueError("Expected the locked 124 x 512 Pile calibration token archive")
    windows = torch.from_numpy(source.reshape(-1, WINDOW))
    recipe = {
        "method": "post_rope_pair_max_qk_weight_fusion_v1", "alpha": alpha, "epsilon": EPSILON,
        "dataset": "mit-han-lab/pile-val-backup", "calibration_token_sha256": digest,
        "source_shape": list(source.shape), "window_shape": list(windows.shape), "position_reset": "per window",
        "model_id": "meta-llama/Llama-3.1-8B", "revision": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
        "base_signature": base_signature(model.config._name_or_path), "calibration_precision": "W16A16KV16/float16",
        "transformers": str(transformers.__version__), "torch": str(torch.__version__),
        "attention_backend": model.config._attn_implementation,
    }
    pairs, filename, checksum = _load_scales(model, windows, Path(artifact_dir), recipe)
    checks = _check_fusion(model, pairs, windows[0])
    fuse_paired_qk_rows(model, pairs)
    return {**recipe, "scale_file": filename, "pair_scale_sha256": checksum, "pair_scale_shape": list(pairs.shape),
            "fusion_validation": checks}
