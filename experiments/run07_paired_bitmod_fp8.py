"""E7. Compare FP8 E4M3FN with E6 INT8 on the same E5 weights."""
from awq_bitmod_eval import run_retained_bitmod


if __name__ == "__main__":
    run_retained_bitmod("E7", activation="fp8_e4m3", main_series=True)
