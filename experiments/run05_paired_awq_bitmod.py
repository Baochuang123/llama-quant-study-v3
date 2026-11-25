"""E5. Evaluate paired AWQ + BitMoD W4/G128 with FP16 activations."""
from awq_bitmod_eval import run_retained_bitmod


if __name__ == "__main__":
    run_retained_bitmod("E5", activation="fp16", main_series=True)
