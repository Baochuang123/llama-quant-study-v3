"""E3. Official AWQ AutoScale and AutoClip in W4/G128."""

if __name__ == "__main__":
    from runtime import run

    run("E3", weight="awq", activation="fp16", kv="qserve_kv4")
