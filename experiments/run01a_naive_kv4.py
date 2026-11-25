"""E1a. Quantize K and V dynamically; keep the original FP16 projections."""

if __name__ == "__main__":
    from runtime import run

    run("E1a", weight="fp16", activation="fp16", kv="qserve_kv4")
