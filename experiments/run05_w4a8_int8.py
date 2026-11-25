"""E5. Add per-token INT8 activation QDQ to the E3 weights."""

if __name__ == "__main__":
    from runtime import run

    run("E5", weight="awq", activation="int8", kv="qserve_kv4")
