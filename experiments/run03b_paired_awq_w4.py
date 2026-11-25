"""E3b. Run official AWQ on FP16 weights after paired Q/K fusion."""

if __name__ == "__main__":
    from runtime import run

    run("E3b", weight="awq", activation="fp16", kv="qserve_kv4", paired_smoothing=True)
