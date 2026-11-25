"""E6b. Apply per-token FP8 E4M3FN activation QDQ on the retained E4d checkpoint."""
from awq_bitmod_eval import run_e4d_activation

if __name__ == "__main__":
    run_e4d_activation("E6b", activation="fp8_e4m3")
