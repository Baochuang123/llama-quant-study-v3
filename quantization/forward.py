# Adapted from Hugging Face Transformers modeling_llama.py (Apache-2.0).
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
"""Install explicit activation and KV fake quantization on native HF Llama layers."""
from transformers.models.llama.modeling_llama import (
    ALL_ATTENTION_FUNCTIONS, LlamaAttention, LlamaDecoderLayer, LlamaMLP,
    apply_rotary_pos_emb, eager_attention_forward,
)

from .precision import activation_qdq, qserve_kv4_qdq


_NEW_ATTENTION_API = hasattr(ALL_ATTENTION_FUNCTIONS, "get_interface")


class QuantizedDecoderLayer(LlamaDecoderLayer):
    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_values=None, use_cache=False, position_embeddings=None, **kwargs):
        residual = hidden_states
        x = activation_qdq(self.input_layernorm(hidden_states), self.activation_format)
        x, _ = self.self_attn(
            hidden_states=x, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, use_cache=use_cache,
            position_embeddings=position_embeddings, **kwargs,
        )
        residual = residual + x
        x = activation_qdq(self.post_attention_layernorm(residual), self.activation_format)
        return residual + self.mlp(x)


class QuantizedAttention(LlamaAttention):
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None,
                past_key_values=None, **kwargs):
        shape = hidden_states.shape[:-1]
        heads = (*shape, -1, self.head_dim)
        q = self.q_proj(hidden_states).view(heads).transpose(1, 2)
        k = self.k_proj(hidden_states).view(heads).transpose(1, 2)
        v = self.v_proj(hidden_states).view(heads).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        if self.kv_format == "qserve_kv4":
            k, v = qserve_kv4_qdq(k), qserve_kv4_qdq(v)

        backend = self.config._attn_implementation
        if _NEW_ATTENTION_API:  # Transformers 5.x
            attention = ALL_ATTENTION_FUNCTIONS.get_interface(backend, eager_attention_forward)
            if past_key_values is not None:
                k, v = past_key_values.update(k, v, self.layer_idx)
        else:  # Transformers 4.57
            cache_position = kwargs.pop("cache_position", None)
            attention = eager_attention_forward if backend == "eager" else ALL_ATTENTION_FUNCTIONS[backend]
            if past_key_values is not None:
                cache_args = {"cos": cos, "sin": sin, "cache_position": cache_position}
                k, v = past_key_values.update(k, v, self.layer_idx, cache_args)

        x, scores = attention(self, q, k, v, attention_mask,
                              dropout=self.attention_dropout if self.training else 0.0,
                              scaling=self.scaling, **kwargs)
        x = x.reshape(*shape, -1).contiguous()
        return self.o_proj(activation_qdq(x, self.activation_format)), scores


class QuantizedMLP(LlamaMLP):
    def forward(self, x):
        intermediate = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(activation_qdq(intermediate, self.activation_format))


def configure_forward(model, activation="fp16", kv="fp16"):
    """Mutate this Llama instance; the FP16/FP16 setting uses native HF forwards."""
    if activation not in ("fp16", "int8", "fp8_e4m3") or kv not in ("fp16", "qserve_kv4"):
        raise ValueError(f"Unsupported activation / KV formats: {activation}, {kv}")
    a8 = activation != "fp16"
    changes = []
    for layer in model.model.layers:
        changes.extend(((layer, LlamaDecoderLayer, QuantizedDecoderLayer, a8),
                        (layer.self_attn, LlamaAttention, QuantizedAttention, a8 or kv != "fp16"),
                        (layer.mlp, LlamaMLP, QuantizedMLP, a8)))
    for module, native, quantized, _ in changes:
        if type(module) not in (native, quantized):
            raise TypeError(f"Unsupported Llama implementation: {type(module).__name__}")
    for module, native, quantized, enabled in changes:
        module.__class__ = quantized if enabled else native
        if enabled:
            module.activation_format = activation
            module.kv_format = kv
        if hasattr(module, "_hf_hook"):
            # Accelerate dispatch hooks call this saved method.
            module._old_forward = type(module).forward.__get__(module)
    return model
