"""E0. FP16 baseline."""

if __name__ == "__main__":
    from runtime import run

    run("E0", weight="fp16", activation="fp16", kv="fp16", main_series=True)
