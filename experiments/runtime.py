"""Shared offline loader and WikiText-2 evaluation for the fixed experiments."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from datetime import datetime, timezone
from tempfile import mkdtemp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL_ID = "meta-llama/Llama-3.1-8B"
REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
BASE = ROOT / "weights/Llama-3.1-8B"
AWQ_DIR = ROOT / "artifacts/awq-w4-g128-fp16"
SEQ_LENGTH = 2048


def experiment_metadata(experiment, main_series):
    metadata = {"experiment": experiment}
    if main_series:
        index = int(experiment.removeprefix("E"))
        metadata["previous_experiment"] = f"E{index - 1}" if index else None
    return metadata


def experiment_directory(config):
    parent = ROOT / "runs"
    if "previous_experiment" in config:
        parent = parent / "main"
    return parent / config["experiment"]


def wikitext_input(tokenizer, split):
    from evaluation.perplexity import load_wikitext_tokens

    data_dir = ROOT / "data"
    receipt_name = "wikitext-2-validation-provenance.json" if split == "validation" else "wikitext-2-provenance.json"
    receipt = json.loads((data_dir / receipt_name).read_text(encoding="utf-8"))
    if receipt["split"] != split:
        raise ValueError(f"Expected a receipt for WikiText-2 {split}")
    tokens = load_wikitext_tokens(tokenizer, dataset_name=str(data_dir / "wikitext-2-raw-v1"),
                                 dataset_config=receipt["subset"], split=split)
    digest = hashlib.sha256(tokens.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
    if digest != receipt["token_ids_int64_le_sha256"] or tokens.numel() != receipt["tokens"]:
        raise ValueError(f"The WikiText-2 {split} tokens differ from the pinned experiment input")
    return tokens, receipt


def load_fp16(checkpoint):
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float16, device_map={"": "cuda"},
                                                local_files_only=True, attn_implementation="sdpa").eval()
    if any(p.is_floating_point() and p.dtype != torch.float16 for p in model.parameters()):
        raise ValueError("Expected FP16 model parameters")
    return model


def run(experiment, *, weight, activation, kv, paired_smoothing=False, main_series=False):
    parser = argparse.ArgumentParser(description=f"{experiment} · Llama 3.1 8B Base")
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--show-config", action="store_true", help="Print this experiment's settings")
    flags.add_argument("--smoke", action="store_true", help="Evaluate the first 2048-token block")
    tune_alpha = paired_smoothing and weight == "fp16"
    if tune_alpha:
        parser.add_argument("--alpha", type=float, default=0.5, help="Paired Key smoothing exponent (default: 0.5)")
        parser.add_argument("--validation", action="store_true", help="Score WikiText-2 validation to select alpha")
    args = parser.parse_args()
    split = "validation" if tune_alpha and args.validation else "test"
    config = {
        **experiment_metadata(experiment, main_series),
        "model_id": MODEL_ID, "revision": REVISION, "compute_dtype": "float16",
        "weight": weight, "weight_group_size": None if weight == "fp16" else 128,
        "activation": activation, "kv": kv, "smooth_attention": paired_smoothing,
        "evaluation": f"WikiText-2 raw {split}", "seq_length": SEQ_LENGTH,
    }
    if paired_smoothing:
        if weight not in ("fp16", "rtn", "awq", "bitmod") or (activation, kv) != ("fp16", "qserve_kv4"):
            raise ValueError("These paired smoothing experiments require FP16 activations and QServe-style KV4")
        alpha = args.alpha if tune_alpha else 0.5
        if not math.isfinite(alpha) or alpha < 0:
            parser.error("--alpha must be finite and nonnegative")
        config["smoothing_method"] = "post_rope_key_absmax_paired_qk_weight_fusion"
        config["smoothing_alpha"] = alpha
        if weight != "fp16":
            config["weight_preparation_order"] = ["fp16_qk_paired_fusion", weight + "_w4_g128"]
    if args.show_config:
        print(json.dumps(config, indent=2))
        return

    import torch
    import transformers
    from transformers import AutoTokenizer
    from evaluation.perplexity import evaluate_ppl
    from quantization.forward import configure_forward
    from quantization.weights import apply_w4, prepare_awq

    if not torch.cuda.is_available():
        raise RuntimeError("The 8B entry points require a CUDA GPU; use --show-config to inspect them offline.")
    data_dir = ROOT / "data"
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    tokens, receipt = wikitext_input(tokenizer, split)
    digest = receipt["token_ids_int64_le_sha256"]

    calibration = data_dir / "calibration/01-projection-inputs-473530a1.npy"
    smoothing_dir = ROOT / "artifacts/e1b-paired-smoothing"
    if weight != "awq" or paired_smoothing:
        model = load_fp16(BASE)
    if paired_smoothing:
        from quantization.paired_smoothing import prepare_paired_smoothing
        config["paired_smoothing"] = prepare_paired_smoothing(model, calibration, smoothing_dir, alpha=alpha)
    if weight == "awq":
        cache_dir = AWQ_DIR
        fusion_args = {}
        if paired_smoothing:
            # The official AWQ worker loads its own FP16 model and folds these exact scales before its search.
            del model
            torch.cuda.empty_cache()
            pairs = config["paired_smoothing"]
            cache_dir = ROOT / "artifacts/awq-w4-g128-fp16-paired-alpha05"
            fusion_args = {"paired_scale_file": smoothing_dir / pairs["scale_file"],
                           "paired_scale_sha256": pairs["pair_scale_sha256"]}
        default_python = Path(sys.prefix).parent / "llm_awq" / ("python.exe" if os.name == "nt" else "bin/python")
        checkpoint = prepare_awq(BASE, cache_dir, ROOT / "third_party/llm-awq", calibration,
                                 os.environ.get("AWQ_PYTHON", str(default_python)), **fusion_args)
        manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
        config["awq_search_sha256"] = manifest["search_sha256"]
        if paired_smoothing:
            config["awq_smoothing_order"] = manifest["smoothing_order"]
        model = load_fp16(checkpoint)
    elif weight in ("rtn", "bitmod"):
        count = apply_w4(model, weight)
        if count != 7 * model.config.num_hidden_layers:
            raise ValueError("Expected seven quantized projections per block")
    configure_forward(model, activation=activation, kv=kv)
    metrics = evaluate_ppl(model, tokens, seq_length=SEQ_LENGTH,
                           max_blocks=1 if args.smoke else None, return_block_nll=True)
    expected = SEQ_LENGTH - 1 if args.smoke else receipt["predicted_tokens"]
    expected_blocks = 1 if args.smoke else receipt["blocks"]
    if (metrics["predicted_tokens"] != expected or metrics["blocks"] != expected_blocks
            or not math.isfinite(metrics["perplexity"])):
        raise ValueError("Incomplete or nonfinite PPL evaluation")
    mode = "smoke" if args.smoke else "full"
    parent = experiment_directory(config)
    if split == "validation":
        parent = parent / "validation"
    if split == "test" or args.smoke:
        parent = parent / mode
    parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    output = Path(mkdtemp(prefix=prefix, dir=parent)) / "result.json"
    result = {**config, "evaluation_mode": mode, "dataset_split": split,
              f"{split}_token_sha256": digest, "dataset_revision": receipt["revision"], "use_cache": False,
              "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "transformers": transformers.__version__, "slurm_job": os.environ.get("SLURM_JOB_ID"), **metrics}
    pending = output.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(output)
    print(f"{experiment} {result['evaluation_mode']} PPL {metrics['perplexity']:.5f}  {output}", flush=True)
