"""E6. Use per-token FP8-E4M3FN activation QDQ with the E3 weights."""

if __name__ == "__main__":
    from runtime import run

    run("E6", weight="awq", activation="fp8_e4m3", kv="qserve_kv4")
