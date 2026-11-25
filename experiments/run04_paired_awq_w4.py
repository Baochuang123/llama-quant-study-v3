"""E4. Apply official AWQ W4/G128 after paired Q/K smoothing."""
from runtime import run


if __name__ == "__main__":
    run("E4", weight="awq", activation="fp16", kv="qserve_kv4", paired_smoothing=True, main_series=True)
