"""Reconstruct the v3 Pile calibration blocks from the published archive."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


DATA = Path(__file__).resolve().parent


def calibration_blocks(archive, tokenizer, receipt):
    row_ids = receipt["row_indices"]
    wanted = set(row_ids)
    selected = {}
    with pa.input_stream(str(archive), compression="zstd") as stream, io.BufferedReader(stream) as rows:
        for index, line in enumerate(rows):
            if index in wanted:
                selected[index] = json.loads(line)["text"].strip()
                if len(selected) == len(wanted):
                    break
    if len(selected) != len(wanted):
        raise ValueError("The archive ends before all selected calibration rows are present.")

    ids = [token for row in row_ids for token in tokenizer.encode(selected[row])]
    count = receipt["used_tokens"]
    if len(ids) != count + receipt["discarded_tokens"]:
        raise ValueError("The calibration token count differs from the original sample.")
    blocks = np.asarray(ids[:count], dtype="<i8").reshape(-1, receipt["block_size"])
    if hashlib.sha256(blocks.tobytes()).hexdigest() != receipt["token_sha256"]:
        raise ValueError("The reconstructed calibration tokens differ from the pinned sample.")
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="use a local copy of val.jsonl.zst")
    args = parser.parse_args()
    receipt = json.loads((DATA / "calibration-sample.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(DATA.parent / "weights/Llama-3.1-8B", local_files_only=True)
    archive = args.archive or hf_hub_download(
        repo_id=receipt["dataset"], revision=receipt["revision"], filename=receipt["filename"], repo_type="dataset"
    )
    blocks = calibration_blocks(archive, tokenizer, receipt)
    dest = DATA / "calibration" / f"01-projection-inputs-{receipt['token_sha256'][:8]}.npy"
    dest.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        temp = Path(tmp) / dest.name
        np.save(temp, blocks, allow_pickle=False)
        temp.replace(dest)
    print(f"{dest}: {blocks.shape}, token SHA-256 {receipt['token_sha256']}")


if __name__ == "__main__":
    main()
