"""E4c. AWQ + BitMoD W4/G128 with FP16 activations and direct KV4."""

if __name__ == "__main__":
    from awq_bitmod_eval import run

    run("E4c", paired=False)
