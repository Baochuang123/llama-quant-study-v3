"""E6. Evaluate the E5 weights with per-token INT8 activations."""
from awq_bitmod_eval import run_retained_bitmod


if __name__ == "__main__":
    run_retained_bitmod("E6", activation="int8", main_series=True)
