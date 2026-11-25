"""Historical E1 entry. It evaluates the same naive KV4 configuration as E1a."""

if __name__ == "__main__":
    from runtime import run

    run("E1", weight="fp16", activation="fp16", kv="qserve_kv4")
