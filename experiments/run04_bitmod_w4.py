"""E4. Standalone BitMoD W4/G128 on the original FP16 weights."""

if __name__ == "__main__":
    from runtime import run

    run("E4", weight="bitmod", activation="fp16", kv="qserve_kv4")
