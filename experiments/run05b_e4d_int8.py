"""E5b. Apply per-token INT8 activation QDQ on the retained E4d checkpoint."""
from awq_bitmod_eval import run_e4d_activation

if __name__ == "__main__":
    run_e4d_activation("E5b", activation="int8")
