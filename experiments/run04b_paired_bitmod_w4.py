"""E4b. Select BitMoD W4/G128 formats after paired Q/K fusion."""

if __name__ == "__main__":
    from runtime import run

    run("E4b", weight="bitmod", activation="fp16", kv="qserve_kv4", paired_smoothing=True)
