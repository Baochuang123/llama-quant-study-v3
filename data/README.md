# Experiment inputs

Run these commands from the repository root before submitting the offline Slurm jobs.

## WikiText-2

Place the two original WikiText-2 raw Parquet files next to the included split configuration in `data/wikitext-2-raw-v1/`. This shell command downloads the pinned Hugging Face files with the names the evaluator expects.

```bash
revision=b08601e04326c79dfdd32d625aee71d232d685c3
for split in test validation; do
  curl -fL "https://huggingface.co/datasets/Salesforce/wikitext/resolve/$revision/wikitext-2-raw-v1/$split-00000-of-00001.parquet" \
    -o "data/wikitext-2-raw-v1/$split.parquet"
done
```

The test and validation provenance JSON files list the Parquet and token SHA-256 hashes for each split. The evaluator verifies the token count and token hash before scoring. [WikiText-2 source files](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)

## Pile calibration sample

Place the Llama 3.1 8B Base tokenizer from model revision `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` in `weights/Llama-3.1-8B/` with the model. Prepare the calibration input once for paired smoothing and AWQ.

```bash
python data/prepare_calibration.py
```

The script retrieves the pinned validation archive. To supply an existing download, add `--archive /path/to/val.jsonl.zst`. It replays the 256 document indices listed in `calibration-sample.json`, strips whitespace, and tokenizes each document with its usual special tokens. In the recorded order, the documents produce 63,716 tokens. The first 63,488 form 124 consecutive blocks of 512 tokens; the final 228 are discarded. The script verifies the SHA-256 of the little-endian int64 token stream before saving `data/calibration/01-projection-inputs-473530a1.npy`. [Pile source archive](https://huggingface.co/datasets/mit-han-lab/pile-val-backup/tree/2f5e46ae6a69cf0dce4b12f78241c408936ca0e4)
