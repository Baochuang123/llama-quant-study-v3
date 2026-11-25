"""E2b. Fold paired smoothing into FP16 Q/K before W4/G128 RTN."""

if __name__ == "__main__":
    from runtime import run

    run("E2b", weight="rtn", activation="fp16", kv="qserve_kv4", paired_smoothing=True)
