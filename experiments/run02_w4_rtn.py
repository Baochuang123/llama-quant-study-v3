"""E2. W4 affine RTN, grouped by 128 input weights."""

if __name__ == "__main__":
    from runtime import run

    run("E2", weight="rtn", activation="fp16", kv="qserve_kv4")
