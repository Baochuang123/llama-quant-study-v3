"""E1b. Fuse paired SmoothAttention into the Q/K weights before dynamic KV4."""

if __name__ == "__main__":
    from runtime import run

    run("E1b", weight="fp16", activation="fp16", kv="qserve_kv4", paired_smoothing=True)
