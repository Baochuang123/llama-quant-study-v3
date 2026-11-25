"""E4d. Fuse paired Q/K smoothing before AWQ + BitMoD W4/G128."""

if __name__ == "__main__":
    from awq_bitmod_eval import run

    run("E4d", paired=True)
