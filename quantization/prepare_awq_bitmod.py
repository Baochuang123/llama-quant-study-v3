"""Prepare a temporary fake-W4 HF model using frozen or BitMoD-aware AWQ parameters."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from filelock import FileLock
import torch
import transformers

import awq_bitmod_quantizer
from prepare_awq import (calibration_samples, fuse_if_requested, load_awq_backend, load_base,
                         search_awq, validate_search)
from weights import AWQ_COMMIT, CALIBRATION_SHA, RECIPE, base_signature, verify_cache


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def counted_quantizer(counts, label):
    def quantize(*args, **kwargs):
        counts[label] += 1
        return awq_bitmod_quantizer.pseudo_quantize_tensor(*args, **kwargs)
    return quantize


def replay(pre_quant, model, path):
    found = torch.load(path, map_location="cpu", weights_only=True)
    validate_search(found)
    pre_quant.apply_awq(model, found)


def retune_or_replay(cache_dir, recipe, pre_quant, quantizer, model, tokenizer, q_config, samples):
    import awq.quantize.auto_clip as auto_clip

    recipe_id = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / recipe_id
    search = cache / "search.pt"
    with FileLock(str(cache) + ".lock"):
        if cache.exists():
            manifest = read_json(cache / "manifest.json")
            if manifest["recipe"] != recipe or file_sha(search) != manifest["search_sha256"]:
                raise ValueError(f"AWQ-BitMoD search cache differs from its manifest: {cache}")
            replay(pre_quant, model, search)
        else:
            counts = {"autoscale": 0, "autoclip": 0}
            # AutoScale imports the quantizer inside auto_scale_block; AutoClip holds a module alias.
            with patch.object(quantizer, "pseudo_quantize_tensor", counted_quantizer(counts, "autoscale")), \
                 patch.object(auto_clip, "pseudo_quantize_tensor", counted_quantizer(counts, "autoclip")):
                found = search_awq(pre_quant, model, tokenizer, q_config, samples)
            if min(counts.values()) == 0:
                raise RuntimeError(f"BitMoD quantizer was not called from both AWQ searches: {counts}")
            with TemporaryDirectory(dir=cache_dir) as scratch:
                stage = Path(scratch) / "search"
                stage.mkdir()
                torch.save(found, stage / "search.pt")
                manifest = {"recipe": recipe, "search_sha256": file_sha(stage / "search.pt"),
                            "kernel_call_counts": counts}
                write_json(stage / "manifest.json", manifest)
                stage.rename(cache)
            # search_awq has already applied these scales and clips in place.
    return search, manifest["search_sha256"], dict(manifest["kernel_call_counts"])


def build(base, upstream, calibration, out, strategy, cache_dir, source_awq_dir,
          paired_scale_file=None, paired_scale_sha256=None):
    pre_quant, quantizer = load_awq_backend(upstream)
    samples = calibration_samples(calibration)
    source = base_signature(base)
    verify_cache(source_awq_dir, source, paired_scale_sha256)
    source_search_sha = read_json(source_awq_dir / "manifest.json")["search_sha256"]
    model, tokenizer = load_base(base)
    paired = fuse_if_requested(model, source, paired_scale_file, paired_scale_sha256)
    recipe = {
        "model_id": RECIPE["model_id"], "model_revision": RECIPE["model_revision"],
        "base_signature": source, "upstream_commit": AWQ_COMMIT, "strategy": strategy,
        "source_awq_search_sha256": source_search_sha, "calibration_token_sha256": CALIBRATION_SHA,
        "calibration_windows": [124, 512], "search_dtype": "float16", "weight_storage": "float16",
        "weight_bits": 4, "group_size": 128, "auto_scale": True, "auto_clip": True,
        "search_quantizer": "bitmod_w4_g128" if strategy == "retuned" else "affine_int4_g128",
        "final_quantizer": "bitmod_w4_g128",
        "bitmod_quantizer_code_sha256": file_sha(Path(awq_bitmod_quantizer.__file__)),
        "paired_scale_sha256": paired_scale_sha256, "smoothing_alpha": None, **paired,
        "torch": str(torch.__version__), "transformers": transformers.__version__,
    }
    q_config = {"q_group_size": 128, "zero_point": False}
    if strategy == "frozen":
        search = source_awq_dir / "search.pt"
        replay(pre_quant, model, search)
        search_sha = source_search_sha
        counts = {"autoscale": 0, "autoclip": 0}
    else:
        search, search_sha, counts = retune_or_replay(
            cache_dir, recipe, pre_quant, quantizer, model, tokenizer, q_config, samples,
        )
    counts["final"] = 0
    with patch.object(quantizer, "pseudo_quantize_tensor", counted_quantizer(counts, "final")):
        quantizer.pseudo_quantize_model_weight(model, w_bit=4, q_config=q_config)
    if counts["final"] != 224:
        raise RuntimeError(f"Expected one BitMoD call for each of 224 projections, got {counts['final']}")
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tokenizer.save_pretrained(out)
    receipt = {**recipe, "search_sha256": search_sha, "search_file": str(search),
               "num_scales": 96, "num_clips": 160, "kernel_call_counts": counts,
               "checkpoint_files": {p.name: p.stat().st_size for p in out.iterdir()
                                    if p.is_file() and p.name != "bitmod-preparation.json"}}
    write_json(out / "bitmod-preparation.json", receipt)
    print(f"Prepared {strategy} AWQ + BitMoD, calls={counts}, search={search_sha}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "upstream", "calibration", "out", "cache-dir", "source-awq-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--strategy", choices=("frozen", "retuned"), required=True)
    parser.add_argument("--paired-scale-file", type=Path)
    parser.add_argument("--paired-scale-sha256")
    args = parser.parse_args()
    if (args.paired_scale_file is None) != (args.paired_scale_sha256 is None):
        parser.error("Paired fusion requires both scale file and SHA-256")
    build(**vars(args))
