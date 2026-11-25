"""Evaluate both WikiText-2 splits on one AWQ + BitMoD model, using the v3 forward."""
import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp

from runtime import (BASE, MODEL_ID, REVISION, ROOT, SEQ_LENGTH, experiment_directory,
                     experiment_metadata, load_fp16, wikitext_input)

SELECTION = ROOT / "experiments/awq_bitmod_selection.json"
E4D_CONTROL = Path("runs/E4d/retuned/20261124T204717Z-mf7liizy/result.json")


def paired_scale_file(sha):
    import numpy as np

    for path in sorted((ROOT / "artifacts/e1b-paired-smoothing").glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            if archive["sha256"].item() == sha and json.loads(archive["recipe"].item())["alpha"] == 0.5:
                return path
    raise FileNotFoundError(f"Missing E3b paired Q/K scale file with SHA-256 {sha}")


@contextmanager
def checkpoint_for_run(experiment, strategy, paired, keep):
    from filelock import FileLock

    source = ROOT / "artifacts" / ("awq-w4-g128-fp16-paired-alpha05" if paired else "awq-w4-g128-fp16")
    source_receipt = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    folder = ROOT / "artifacts/awq-bitmod" / experiment / strategy
    folder.mkdir(parents=True, exist_ok=True)
    default_python = Path(sys.prefix).parent / "llm_awq" / ("python.exe" if os.name == "nt" else "bin/python")
    cmd = [os.environ.get("AWQ_PYTHON", str(default_python)), str(ROOT / "quantization/prepare_awq_bitmod.py"),
           "--base", str(BASE), "--upstream", str(ROOT / "third_party/llm-awq"),
           "--calibration", str(ROOT / "data/calibration/01-projection-inputs-473530a1.npy"),
           "--strategy", strategy, "--cache-dir", str(folder / "search"), "--source-awq-dir", str(source)]
    if paired:
        sha = source_receipt["paired_scale_sha256"]
        cmd += ["--paired-scale-file", str(paired_scale_file(sha)), "--paired-scale-sha256", sha]

    if not keep:
        scratch = os.environ.get("SLURM_TMPDIR")
        if not scratch and (Path.home() / "orcd/scratch").is_dir():
            scratch = str(Path.home() / "orcd/scratch")
        with TemporaryDirectory(prefix="awq-bitmod-", dir=scratch) as tmp:
            model_dir = Path(tmp) / "model"
            subprocess.run([*cmd, "--out", str(model_dir)], check=True)
            yield model_dir
        return

    model_dir = folder / "fake_w4"
    with FileLock(str(model_dir) + ".lock"):
        if not model_dir.exists():
            with TemporaryDirectory(dir=folder, prefix=".export-") as tmp:
                staging = Path(tmp) / "model"
                subprocess.run([*cmd, "--out", str(staging)], check=True)
                staging.rename(model_dir)
        receipt = json.loads((model_dir / "bitmod-preparation.json").read_text(encoding="utf-8"))
        quantizer_sha = hashlib.sha256((ROOT / "quantization/awq_bitmod_quantizer.py").read_bytes()).hexdigest()
        if (receipt["strategy"] != strategy or receipt["source_awq_search_sha256"] != source_receipt["search_sha256"]
                or receipt.get("paired_scale_sha256") != source_receipt.get("paired_scale_sha256")
                or receipt["bitmod_quantizer_code_sha256"] != quantizer_sha
                or receipt["base_signature"] != source_receipt["base_signature"]
                or any((model_dir / name).stat().st_size != size for name, size in receipt["checkpoint_files"].items())):
            raise ValueError(f"Invalid retained {experiment} checkpoint: {model_dir}")
    yield model_dir


def bitmod_config(experiment, strategy, paired):
    return {"experiment": experiment, "model_id": MODEL_ID, "revision": REVISION, "compute_dtype": "float16",
            "weight": "awq_bitmod", "strategy": strategy, "weight_group_size": 128, "activation": "fp16",
            "kv": "qserve_kv4", "smooth_attention": paired, "smoothing_alpha": 0.5 if paired else None,
            "seq_length": SEQ_LENGTH, "use_cache": False}


def run(experiment, *, paired):
    parser = argparse.ArgumentParser(description=f"{experiment}: AWQ + BitMoD W4/G128 with KV4")
    parser.add_argument("--strategy", choices=["frozen", "retuned"],
                        help="Compare calibration methods; by default use the retained validation winner")
    parser.add_argument("--show-config", action="store_true")
    args = parser.parse_args()
    strategy = args.strategy
    if strategy is None and SELECTION.is_file():
        strategy = json.loads(SELECTION.read_text(encoding="utf-8"))["strategy"]
    config = bitmod_config(experiment, strategy, paired)
    if args.show_config:
        print(json.dumps(config, indent=2))
        return
    if strategy not in ("frozen", "retuned"):
        parser.error("Select --strategy frozen or retuned for the initial validation comparison")

    with checkpoint_for_run(experiment, strategy, paired, keep=args.strategy is None) as checkpoint:
        evaluate_checkpoint(config, checkpoint)


def run_retained_bitmod(experiment, *, activation, main_series=False):
    parser = argparse.ArgumentParser(description=f"{experiment}: paired AWQ + BitMoD with {activation} activations")
    parser.add_argument("--show-config", action="store_true")
    args = parser.parse_args()
    strategy = json.loads(SELECTION.read_text(encoding="utf-8"))["strategy"]
    config = bitmod_config(experiment, strategy, paired=True)
    # An existing study replays its archived control. A fresh checkout uses its own E5.
    control_path = ROOT / E4D_CONTROL
    if not control_path.is_file():
        controls = sorted((ROOT / "runs/main/E5" / strategy).glob("*/result.json"))
        control_path = controls[-1] if controls else None
    control = None
    if control_path:
        control = json.loads(control_path.read_text(encoding="utf-8"))
        for key in config.keys() - {"experiment", "activation"}:
            config[key] = control[key]
        source_field = "weight_reference_result" if main_series else "control_result"
        config[source_field] = control_path.relative_to(ROOT).as_posix()
    checkpoint = Path("artifacts/awq-bitmod/E4d") / config["strategy"] / "fake_w4"
    config.update(experiment_metadata(experiment, main_series))
    config.update(activation=activation, weight_checkpoint=checkpoint.as_posix())
    if args.show_config:
        print(json.dumps(config, indent=2))
        return
    model_dir = ROOT / checkpoint
    source = nullcontext(model_dir)
    if activation == "fp16" and (control is None or not model_dir.is_dir()):
        source = checkpoint_for_run("E4d", config["strategy"], paired=True, keep=True)
    elif activation != "fp16" and (control is None or not model_dir.is_dir()):
        raise FileNotFoundError("Run E5 first to create its reference result and retained W4 checkpoint.")
    with source as model_dir:
        evaluate_checkpoint(config, model_dir, expected_preparation=control["preparation"] if control else None)


def run_e4d_activation(experiment, activation):
    """Historical entries E5b and E6b use the same retained model."""
    run_retained_bitmod(experiment, activation=activation)


def evaluate_checkpoint(config, checkpoint, expected_preparation=None):
    import torch
    import transformers
    from transformers import AutoTokenizer
    from evaluation.perplexity import evaluate_ppl
    from quantization.forward import configure_forward

    experiment, strategy = config["experiment"], config["strategy"]
    manifest = json.loads((checkpoint / "bitmod-preparation.json").read_text(encoding="utf-8"))
    if expected_preparation is not None:
        if manifest != expected_preparation or any(
            (checkpoint / name).stat().st_size != size for name, size in manifest["checkpoint_files"].items()
        ):
            raise ValueError(f"Checkpoint does not match the E4d control: {checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    model = load_fp16(checkpoint)
    configure_forward(model, activation=config["activation"], kv=config["kv"])
    scores = {}
    for split in ("validation", "test"):
        tokens, receipt = wikitext_input(tokenizer, split)
        metrics = evaluate_ppl(model, tokens, seq_length=config["seq_length"], return_block_nll=True)
        if (metrics["predicted_tokens"] != receipt["predicted_tokens"] or metrics["blocks"] != receipt["blocks"]
                or not math.isfinite(metrics["perplexity"])):
            raise ValueError(f"Incomplete or nonfinite {split} PPL")
        scores[split] = {**metrics, "token_sha256": receipt["token_ids_int64_le_sha256"],
                         "dataset_revision": receipt["revision"]}
        print(f"{experiment} {strategy} {split} PPL {metrics['perplexity']:.7f}", flush=True)

    parent = experiment_directory(config) / strategy
    parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    path = Path(mkdtemp(prefix=prefix, dir=parent)) / "result.json"
    result = {**config, "evaluation_mode": "full", "device": torch.cuda.get_device_name(),
              "torch": str(torch.__version__), "transformers": transformers.__version__,
              "slurm_job": os.environ.get("SLURM_JOB_ID"), "preparation": manifest, "scores": scores}
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
    print(path, flush=True)
