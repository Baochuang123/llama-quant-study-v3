"""Called by prepare_awq() with the pinned llm_awq environment on a GPU node."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from weights import AWQ_COMMIT, CALIBRATION_SHA, PAIRED_ORDER, RECIPE, base_signature, load_awq_pair_scales


def load_awq_backend(upstream):
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != AWQ_COMMIT:
        raise ValueError(f"Expected llm-awq {AWQ_COMMIT}, found {revision}")
    sys.path.insert(0, str(upstream))
    # llm-awq imports its packed CUDA extension even for fake quantization.
    if importlib.util.find_spec("awq_inference_engine") is None:
        sys.modules["awq_inference_engine"] = ModuleType("awq_inference_engine")
    import awq.quantize.quantizer as quantizer
    import awq.quantize.pre_quant as pre_quant
    if Path(pre_quant.__file__).resolve().parents[2] != upstream.resolve():
        raise RuntimeError(f"Different llm-awq checkout shadowed {upstream}")
    return pre_quant, quantizer


def calibration_samples(calibration):
    samples = np.load(calibration, allow_pickle=False)
    if (samples.dtype != np.dtype("<i8") or samples.shape != (124, 512)
            or hashlib.sha256(samples.tobytes()).hexdigest() != CALIBRATION_SHA):
        raise ValueError("Expected the pinned 124 × 512 Pile calibration blocks")
    return list(torch.from_numpy(samples).split(1))


def load_base(base):
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.float16, low_cpu_mem_usage=True, local_files_only=True,
        attn_implementation="sdpa", use_cache=False,
    ).eval()
    if len(model.model.layers) != 32 or any(p.dtype != torch.float16 for p in model.parameters()):
        raise ValueError("Expected all 32 Llama 3.1 8B layers loaded directly in FP16")
    return model, tokenizer


def fuse_if_requested(model, source, paired_scale_file, paired_scale_sha256):
    paired = {}
    if paired_scale_file is not None:
        from paired_weights import fuse_paired_qk_rows

        scales = load_awq_pair_scales(paired_scale_file, paired_scale_sha256, source)
        fuse_paired_qk_rows(model, scales)
        paired = {"paired_scale_sha256": paired_scale_sha256, "smoothing_order": PAIRED_ORDER,
                  "smoothing_alpha": 0.5}
        print(f"Fused FP16 Q/K weights before AWQ calibration (pair scale {paired_scale_sha256})", flush=True)
    return paired


def search_awq(pre_quant, model, tokenizer, q_config, samples):
    with patch("awq.utils.calib_data.get_calib_dataset", return_value=samples):
        # The pinned run_awq applies the searched scale and clip to each layer in-place.
        found = pre_quant.run_awq(model, tokenizer, 4, q_config, n_samples=256, seqlen=512, auto_scale=True, mse_range=True)
    validate_search(found)
    return found


def validate_search(found):
    if len(found["scale"]) != 96 or len(found["clip"]) != 160:
        raise RuntimeError("Incomplete AutoScale/AutoClip results for Llama 3.1 8B GQA")
    if any(not torch.isfinite(entry[-1]).all() for entries in found.values() for entry in entries):
        raise ValueError("AWQ found a nonfinite scale or clipping threshold")


def build(base, upstream, calibration, stage, paired_scale_file=None, paired_scale_sha256=None):
    pre_quant, quantizer = load_awq_backend(upstream)
    samples = calibration_samples(calibration)
    model, tokenizer = load_base(base)
    source = base_signature(base)
    paired = fuse_if_requested(model, source, paired_scale_file, paired_scale_sha256)
    q_config = {"zero_point": True, "q_group_size": 128}
    found = search_awq(pre_quant, model, tokenizer, q_config, samples)
    stage.mkdir(parents=True)
    search = stage / "search.pt"
    torch.save(found, search)
    quantizer.pseudo_quantize_model_weight(model, w_bit=4, q_config=q_config)
    checkpoint = stage / "fake_w4"
    model.save_pretrained(checkpoint, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    manifest = {
        **RECIPE, **paired, "base_signature": source, "calibration_dataset": "mit-han-lab/pile-val-backup",
        "calibration_windows": [124, 512], "num_scales": len(found["scale"]), "num_clips": len(found["clip"]),
        "search_sha256": hashlib.sha256(search.read_bytes()).hexdigest(),
        "checkpoint_files": {p.name: p.stat().st_size for p in checkpoint.iterdir() if p.is_file()},
        "transformers": transformers.__version__, "torch": str(torch.__version__),
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared FP16 AWQ W4/G128 with {manifest['num_scales']} scales and {manifest['num_clips']} clips.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "upstream", "calibration", "stage"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--paired-scale-file", type=Path)
    parser.add_argument("--paired-scale-sha256")
    args = parser.parse_args()
    if (args.paired_scale_file is None) != (args.paired_scale_sha256 is None):
        parser.error("--paired-scale-file and --paired-scale-sha256 must be supplied together")
    build(**vars(args))
