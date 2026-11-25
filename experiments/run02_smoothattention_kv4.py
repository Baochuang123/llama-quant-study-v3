"""E2. Fuse RoPE-paired Q/K smoothing before dynamic KV4."""
from runtime import run


if __name__ == "__main__":
    run("E2", weight="fp16", activation="fp16", kv="qserve_kv4", paired_smoothing=True, main_series=True)
