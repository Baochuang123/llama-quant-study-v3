"""Causal language-model perplexity on disjoint, full-length token blocks."""

import torch
from torch.nn import functional as F


def load_wikitext_tokens(
    tokenizer,
    *,
    dataset_name: str,
    dataset_config: str,
    split: str,
    revision: str | None = None,
) -> torch.Tensor:
    """Tokenize the full split at the requested revision, retaining empty rows."""
    from datasets import load_dataset

    try:
        dataset = load_dataset(dataset_name, dataset_config, split=split, revision=revision)
    except (ConnectionError, FileNotFoundError) as exc:
        raise RuntimeError(
            f"Could not load {dataset_name}/{dataset_config} ({split}) at "
            f"revision {revision or 'main'} from the Hub or local cache."
        ) from exc
    text = "\n\n".join(dataset["text"])
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    return encoded["input_ids"][0]


@torch.inference_mode()
def evaluate_ppl(
    model,
    token_ids: torch.LongTensor,
    *,
    seq_length: int,
    max_blocks: int | None = None,
    return_block_nll: bool = False,
) -> dict[str, float | int | list[float]]:
    """Score tokens 1 through seq_length - 1 in each full block, in corpus order."""
    if token_ids.ndim != 1 or token_ids.dtype != torch.long:
        raise ValueError("token_ids must be a one-dimensional torch.long tensor")
    if seq_length < 2:
        raise ValueError("seq_length must be at least 2")
    if max_blocks is not None and max_blocks < 1:
        raise ValueError("max_blocks must be positive")

    blocks = token_ids.numel() // seq_length
    if max_blocks is not None:
        blocks = min(blocks, max_blocks)
    if blocks == 0:
        raise ValueError("token_ids does not contain a full block")

    device = model.get_input_embeddings().weight.device
    total_nll = 0.0
    block_nll_sums = []
    was_training = model.training
    model.eval()
    try:
        for start in range(0, blocks * seq_length, seq_length):
            block = token_ids[start : start + seq_length].unsqueeze(0).to(device)
            logits = model(input_ids=block, use_cache=False).logits
            targets = block[0, 1:].to(logits.device)
            block_nll = F.cross_entropy(
                logits[0, :-1].float(), targets, reduction="sum"
            ).item()
            total_nll += block_nll
            if return_block_nll:
                block_nll_sums.append(block_nll)
            del logits
    finally:
        if was_training:
            model.train()

    predicted_tokens = blocks * (seq_length - 1)
    mean_nll = total_nll / predicted_tokens
    return {
        "perplexity": torch.tensor(mean_nll, dtype=torch.float64).exp().item(),
        "mean_nll": mean_nll,
        "predicted_tokens": predicted_tokens,
        "blocks": blocks,
        **({"block_nll_sums": block_nll_sums} if return_block_nll else {}),
    }
