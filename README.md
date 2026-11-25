# Llama 3.1 8B Base quantization study (v3)

This study measures how quantizing the KV cache, projection weights, and projection inputs changes WikiText-2 perplexity (PPL). The experiments start from an FP16 baseline. E1–E2 isolate the effect of key smoothing on a four-bit cache. E3–E5 compare three ways to quantize weights to four bits. E6 and E7 use the same E5 weights and cache to compare two eight-bit activation formats.

Project documentation, figure labels, and generated reports use English.

## Main experiments

Lower PPL is better. Each ΔPPL is computed from the unrounded test results. W, A, and KV denote the bit widths of the projection weights, projection inputs, and KV cache. All W4 experiments use groups of 128 weights (G128).

| ID | Precision | Method | WikiText-2 PPL | Δ vs. E0 | Δ vs. previous | Entry point |
|---|---|---|---:|---:|---:|---|
| E0 | W16A16KV16 | FP16 baseline | 6.23846 | 0.00000 | — | [run00_fp16.py](experiments/run00_fp16.py) |
| E1 | W16A16KV4 | Naive KV4 | 6.50434 | +0.26588 | +0.26588 | [run01_naive_kv4.py](experiments/run01_naive_kv4.py) |
| E2 | W16A16KV4 | SmoothAttention | 6.42992 | +0.19146 | −0.07442 | [run02_smoothattention_kv4.py](experiments/run02_smoothattention_kv4.py) |
| E3 | W4A16KV4 | SmoothAttention + round-to-nearest (RTN) | 7.06161 | +0.82315 | +0.63169 | [run03_paired_rtn_w4.py](experiments/run03_paired_rtn_w4.py) |
| E4 | W4A16KV4 | SmoothAttention + AWQ | 6.83813 | +0.59967 | −0.22348 | [run04_paired_awq_w4.py](experiments/run04_paired_awq_w4.py) |
| E5 | W4A16KV4 | SmoothAttention + AWQ + BitMoD | 6.77477 | +0.53631 | −0.06336 | [run05_paired_awq_bitmod.py](experiments/run05_paired_awq_bitmod.py) |
| E6 | W4A8KV4 | E5 weights with per-token INT8 activations | 6.89293 | +0.65446 | +0.11815 | [run06_paired_bitmod_int8.py](experiments/run06_paired_bitmod_int8.py) |
| E7 | W4A8KV4 | E5 weights with per-token FP8 E4M3FN activations | 6.80376 | +0.56529 | −0.08917 | [run07_paired_bitmod_fp8.py](experiments/run07_paired_bitmod_fp8.py) |

Existing run directories and checkpoint paths use the original job IDs. In E0–E7 order, these are `E0`, `E1a`, `E1b`, `E2b`, `E3b`, `E4d`, `E5b`, and `E6b`.

### E1–E2 · KV cache and paired smoothing

E1 quantizes keys and values directly. E2 uses QServe's SmoothAttention to reduce persistent peaks in the keys before applying the same KV4 quantizer.

1. **Calibrate the scales.** Load the base model in FP16. Reshape the 63,488 Pile calibration tokens from 124 windows of 512 into 31 windows of 2,048, preserving token order and restarting position IDs at zero in each window. Before enabling KV4, record the peak absolute post-RoPE key value per layer, native KV head, and channel. Channels `i` and `i+64` share a scale for each `i` from 0 to 63. Use the larger of the two peaks and raise it to α = 0.5, QServe's default. Save the fixed scales in `artifacts/e1b-paired-smoothing/`. [QServe SmoothAttention](https://proceedings.mlsys.org/paper_files/paper/2025/file/fbe2b2f74a2ece8070d8fb073717bda6-Paper-Conference.pdf)
2. **Fuse the scales into Q and K.** Divide the two corresponding output rows of `k_proj.weight` by their shared scale and multiply the corresponding rows of `q_proj.weight` by it. The four query heads associated with each KV head use that head's scales. Paired scaling commutes with RoPE, so the QK dot products are preserved in exact arithmetic before quantization.
3. **Apply dynamic KV4.** Reuse E1's attention forward pass. The smoothing scales stay fixed after calibration. For every token and native KV head, K and V each get their own dynamic quantization step and zero point. V goes directly to the quantizer.

Use `--alpha` to override the default exponent and `--validation` to compare exponents on the full WikiText-2 validation split.

### E3–E5 · Four-bit projection weights

Fuse E2's paired scales (α = 0.5) into the FP16 Q/K projections before quantizing the weights. E3 applies RTN. E4 runs the official AWQ AutoScale and AutoClip searches on the smoothed model. E5 uses BitMoD codebooks during both searches and in the final W4 quantization.

### E6–E7 · Eight-bit activation formats

Both experiments load E5's weights from `artifacts/awq-bitmod/E4d/retuned/fake_w4/` and use the same dynamic KV4. E6 measures the cost of per-token INT8 activations relative to E5's FP16 activations. Switching to FP8 E4M3FN in E7 lowers test PPL by **0.08917** relative to E6.

## Set up a fresh checkout

From the repository root, download the model using a Hugging Face account with access to Llama 3.1 8B Base, or link an existing checkpoint at `weights/Llama-3.1-8B/`. The data guide lists the pinned WikiText-2 and Pile revisions, expected input paths, and verification steps. [Data preparation](data/README.md)

```bash
mkdir -p logs third_party weights
hf download meta-llama/Llama-3.1-8B --revision d04e592bb4f6aa9cfee91e2e20afa771667e1d4b --local-dir weights/Llama-3.1-8B
git clone https://github.com/mit-han-lab/llm-awq.git third_party/llm-awq
git -C third_party/llm-awq checkout --detach d6e797a42b9ef7778de8ee2352116e0f48a78d61
```

## Run on MIT ORCD

Use two Python 3.10 environments. In `llm_quant`, install the evaluation dependencies with `python -m pip install -r requirements.txt`. Slurm uses this environment with Transformers 5.10.2 for evaluation and `llm_awq` with Transformers 4.46.0 for the pinned official AWQ code. Set `AWQ_PYTHON` to specify the AWQ interpreter. [Evaluation requirements](requirements.txt)

Submit jobs from the login node using the IDs in the main table. Each job requests one NVIDIA L40S. On a fresh checkout, run E4 to generate the AWQ search results for the smoothed model, then run E5 to produce the BitMoD weights. Once E5 finishes, E6 and E7 can run in parallel. By default, E5–E7 evaluate the full WikiText-2 validation and test splits.

```bash
cd ~/projects/llama-quant-study-v3
sbatch slurm/run.sbatch E0
sbatch slurm/run.sbatch E1
sbatch slurm/run.sbatch E2
sbatch slurm/run.sbatch E3
e4=$(sbatch --parsable slurm/run.sbatch E4)
e5=$(sbatch --parsable --dependency="afterok:${e4}" slurm/run.sbatch E5)
sbatch --dependency="afterok:${e5}" slurm/run.sbatch E6
sbatch --dependency="afterok:${e5}" slurm/run.sbatch E7
```

Pass `--show-config` to a Python entry point to inspect its configuration. Use the `legacy:` prefix to select historical configurations by their original IDs. For example, `legacy:E3` runs official AWQ with direct KV4, while the current E3 runs RTN with paired smoothing. The same prefix works for IDs with letter suffixes, such as `legacy:E3b`.

```bash
python experiments/run07_paired_bitmod_fp8.py --show-config
sbatch slurm/run.sbatch legacy:E3
```

## Code and data

| Path | Purpose |
|---|---|
| [experiments/runtime.py](experiments/runtime.py) | Loads Llama 3.1 8B Base, prepares weights, selects the forward pass, and records evaluation results. |
| [quantization/weights.py](quantization/weights.py) | Selects the seven projection types, implements W4 RTN, and reuses cached AWQ artifacts. |
| [quantization/prepare_awq.py](quantization/prepare_awq.py) | Runs official AWQ AutoScale, AutoClip, and W4 quantization in the AWQ environment. |
| [quantization/bitmod.py](quantization/bitmod.py) | Compares four 4-bit codebooks for each group of 128 input weights in an output row. Selects the codebook with the lowest group weight reconstruction MSE. |
| [quantization/paired_smoothing.py](quantization/paired_smoothing.py) | Calibrates RoPE-paired scales and fuses them into the Q/K projection weights. |
| [quantization/precision.py](quantization/precision.py) and [quantization/forward.py](quantization/forward.py) | Implement QServe KV4 and the two A8 formats, and apply them in the Llama forward pass. |
| [evaluation/perplexity.py](evaluation/perplexity.py) | Evaluates WikiText-2 raw test on 141 complete, non-overlapping blocks of 2,048 tokens, scoring 288,627 next-token predictions. |
| `weights/Llama-3.1-8B/` and `third_party/llm-awq/` | Hold or link to the model checkpoint and the pinned AWQ source. |
| `data/` and `artifacts/awq-w4-g128-fp16/` | Store the pinned evaluation text and calibration tokens, and the v3 FP16-based AWQ search results and exported models, respectively. |
| `runs/main/E<n>/` | Stores the configuration, PPL, per-block negative log-likelihood, prediction count, and Slurm job ID for each run under its current ID. |
| `runs/E*/` | Archives runs under their original IDs. |

## Quantization and evaluation details

- **FP16 baseline.** The Hugging Face checkpoint is distributed in BF16. We load it in FP16 and quantize from those FP16 weights. E0 uses the native Hugging Face FP16 forward pass.
- **W4.** The 32 decoder layers contain 224 quantized linear projections in total, covering Q, K, V, O, gate, up, and down in each layer. G128 groups 128 consecutive input weights within each output row. E3 and E4 use the same uniform INT4 grid with a zero point. E5 reruns the AWQ scale and clipping searches with BitMoD and chooses among four FP4 codebooks for each group by weight reconstruction MSE. [Pinned AWQ source](https://github.com/mit-han-lab/llm-awq/tree/d6e797a42b9ef7778de8ee2352116e0f48a78d61) · [BitMoD authors' AWQ extension](https://github.com/abdelfattah-lab/BitMoD-HPCA-25/tree/e445a5f31100a5057b4c5c4373da223ce95f1c3b/AWQ-BitMoD)
- **KV4.** All KV4 experiments use QServe's fine-grained format with zero points. We quantize K after RoPE and V after projection. Each token and native KV head gets a separate range across its 128 channels for K and for V. The scale and fractional zero point use FP16. E2–E7 also use paired key smoothing. Accuracy evaluation simulates the KV4 cache write and read for each token, then passes reconstructed FP16 values to attention. The Hugging Face evaluation processes each complete block in a causal forward pass. [QServe KV4 implementation](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_attention/fused_attention_fine_grained/fine_grained_common/applyBiasRopeUpdateKVCache.h#L320-L375)
- **A8.** E6 and E7 quantize and dequantize activations at four projection inputs (the shared Q/K/V input, the O input, the shared gate/up input, and the down input). For each token, the quantizer computes the maximum absolute value in FP32 and maps it to 127 for INT8 or 448 for E4M3FN. The projection receives the reconstructed FP16 inputs.
