"""W4/G128 weight preparation for the seven linear projections of each Llama block."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np
import torch


PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
AWQ_COMMIT = "d6e797a42b9ef7778de8ee2352116e0f48a78d61"
CALIBRATION_SHA = "473530a10fb5f60c08940815ef9e7af4a45316eb21db352e9b71a8ef8f935262"
PAIRED_ORDER = "paired_qk_fusion_before_awq_search_and_w4"
RECIPE = {
    "model_id": "meta-llama/Llama-3.1-8B",
    "model_revision": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b",
    "upstream_commit": AWQ_COMMIT, "group_size": 128, "weight_bits": 4, "zero_point": True,
    "auto_scale": True, "auto_clip": True, "search_dtype": "float16", "weight_storage": "float16",
    "calibration_token_sha256": CALIBRATION_SHA,
}


def rtn_w4(weight, group_size=128):
    """The FP16, affine round-to-nearest grid used by llm-awq's pseudo_quantize_tensor."""
    if weight.ndim != 2 or group_size <= 0 or weight.shape[1] % group_size:
        raise ValueError("W4 RTN requires complete groups along each output row")
    groups = weight.reshape(-1, group_size)
    low = groups.amin(dim=1, keepdim=True)
    high = groups.amax(dim=1, keepdim=True)
    scale = (high - low).clamp_min(1e-5) / 15
    zero = (-torch.round(low / scale)).clamp(0, 15)
    codes = (torch.round(groups / scale) + zero).clamp(0, 15)
    return ((codes - zero) * scale).reshape_as(weight)


@torch.no_grad()
def apply_w4(model, method):
    if method == "rtn":
        quantize = rtn_w4
    elif method == "bitmod":
        from .bitmod import bitmod_w4
        quantize = bitmod_w4
    else:
        raise ValueError(f"Unknown W4 method: {method}")
    weights = [block.get_submodule(name).weight for block in model.model.layers for name in PROJECTIONS]
    if any(w.ndim != 2 or w.is_meta or w.dtype != torch.float16 or w.shape[1] % 128 for w in weights):
        raise ValueError("Expected materialized FP16 projection weights with complete G128 groups")
    for weight in weights:
        rows_per_chunk = max(1, (1 << 20) // weight.shape[1])
        for rows in weight.split(rows_per_chunk):
            rows.copy_(quantize(rows, group_size=128))
    return len(weights)


def base_signature(base_path):
    """Identify the input index, config and weight files used to build this local cache."""
    base = Path(base_path)
    index_data = (base / "model.safetensors.index.json").read_bytes()
    names = sorted(set(json.loads(index_data)["weight_map"].values()))
    stamps = {}
    for name in names:
        stat = (base / name).stat()
        stamps[name] = [stat.st_size, stat.st_mtime_ns]
    return {
        "index_sha256": hashlib.sha256(index_data).hexdigest(),
        "config_sha256": hashlib.sha256((base / "config.json").read_bytes()).hexdigest(),
        "shards_size_mtime_ns": stamps,
    }


def load_awq_pair_scales(path, expected_sha, source):
    """Read E1b's alpha=0.5 factors from the same original FP16 model used by AWQ."""
    with np.load(path, allow_pickle=False) as archive:
        scales = archive["pair_scales"]
        recipe = json.loads(archive["recipe"].item())
        stored_sha = archive["sha256"].item()
    expected_recipe = {
        "method": "post_rope_pair_max_qk_weight_fusion_v1", "alpha": 0.5,
        "model_id": RECIPE["model_id"], "revision": RECIPE["model_revision"], "base_signature": source,
        "calibration_token_sha256": CALIBRATION_SHA, "window_shape": [31, 2048],
        "calibration_precision": "W16A16KV16/float16",
    }
    if any(recipe.get(k) != v for k, v in expected_recipe.items()):
        raise ValueError("Pair scale calibration differs from E1b alpha=0.5 on the original FP16 weights")
    if (scales.shape != (32, 8, 64) or scales.dtype != np.float32 or not np.isfinite(scales).all()
            or np.any(scales <= 0)):
        raise ValueError("Expected 32 x 8 x 64 finite positive FP32 pair scales")
    if not (expected_sha == stored_sha == hashlib.sha256(scales.astype("<f4", copy=False).tobytes()).hexdigest()):
        raise ValueError("AWQ paired smoothing scale checksum differs")
    return torch.from_numpy(scales)


def verify_cache(directory, source, paired_scale_sha256=None):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if any(manifest.get(k) != v for k, v in RECIPE.items()) or manifest.get("base_signature") != source:
        raise ValueError(f"AWQ cache configuration differs from the requested FP16 preparation: {directory}")
    order = PAIRED_ORDER if paired_scale_sha256 is not None else None
    if manifest.get("paired_scale_sha256") != paired_scale_sha256 or manifest.get("smoothing_order") != order:
        raise ValueError(f"AWQ cache has a different paired smoothing recipe: {directory}")
    checkpoint = directory / "fake_w4"
    if hashlib.sha256((directory / "search.pt").read_bytes()).hexdigest() != manifest["search_sha256"]:
        raise ValueError(f"AWQ search checksum differs: {directory}")
    if any((checkpoint / name).stat().st_size != size for name, size in manifest["checkpoint_files"].items()):
        raise ValueError(f"Incomplete AWQ checkpoint: {checkpoint}")
    return checkpoint


def prepare_awq(base_path, cache_dir, upstream, calibration, python, *, paired_scale_file=None, paired_scale_sha256=None):
    """Return the shared FP16 fake-W4 HF checkpoint, building it once in the AWQ environment."""
    cache = Path(cache_dir).absolute()
    cache.parent.mkdir(parents=True, exist_ok=True)
    source = base_signature(base_path)
    if (paired_scale_file is None) != (paired_scale_sha256 is None):
        raise ValueError("Provide both paired_scale_file and paired_scale_sha256 for fused AWQ")
    if paired_scale_file is not None:
        load_awq_pair_scales(paired_scale_file, paired_scale_sha256, source)
    with FileLock(str(cache) + ".lock"):
        if (cache / "manifest.json").is_file():
            return verify_cache(cache, source, paired_scale_sha256)
        if cache.exists() and (not cache.is_dir() or any(cache.iterdir())):
            raise FileExistsError(f"Existing AWQ directory has no completion manifest: {cache}")
        with TemporaryDirectory(dir=cache.parent, prefix=".prepare-awq-") as scratch:
            stage = Path(scratch) / "artifact"
            script = Path(__file__).with_name("prepare_awq.py")
            args = [str(python), str(script), str(Path(base_path).resolve()), str(Path(upstream).resolve()),
                    str(Path(calibration).resolve()), str(stage)]
            if paired_scale_file is not None:
                args.extend(["--paired-scale-file", str(Path(paired_scale_file).resolve()),
                             "--paired-scale-sha256", paired_scale_sha256])
            subprocess.run(args, check=True)
            verify_cache(stage, source, paired_scale_sha256)
            if cache.exists():
                cache.rmdir()  # Only the caller's empty target can reach this branch.
            stage.rename(cache)
        return cache / "fake_w4"
