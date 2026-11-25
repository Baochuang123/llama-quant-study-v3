"""E1. Dynamic KV4 on the original FP16 weights."""
from runtime import run


if __name__ == "__main__":
    run("E1", weight="fp16", activation="fp16", kv="qserve_kv4", main_series=True)
