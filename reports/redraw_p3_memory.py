"""Redraw P³-LLM Figure 3(a) from the vector bars in the authors' paper.

Run with a path to the ISCA 2026 camera-ready PDF. The GB scale and the
0, 10, 20, 30, 40 tick coordinate calibration refer to its fourth page.
"""

import argparse
from pathlib import Path

import fitz
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


MODELS = ("Llama 2 7B", "Llama 3.1 8B", "Llama 3.2 3B", "Mistral 7B v0.3")
BATCH = (1, 2, 4, 8)
# Fill colors of the ORIGINAL rectangular bars. In that PDF every rectangle
# starts at zero, so the observable heights are cumulative, in this order.
SOURCE_FILLS = {
    (245, 161, 156): "Activation",
    (120, 162, 242): "Attention scores",
    (140, 180, 140): "KV cache",
    (191, 191, 191): "Weights",
}
COLORS = {
    "Weights": "#c3cbd0",
    "KV cache": "#087d70",
    "Attention scores": "#446f9e",
    "Activation": "#d48b40",
}


def recover_components(paper):
    with fitz.open(paper) as document:
        page = document[3]
        assert "Fig. 3: Analysis of LLM operands" in page.get_text()
        paths = page.get_drawings()

    grid_y = sorted({
        round(p["rect"].y0, 2) for p in paths
        if p["type"] == "s" and 165 < p["rect"].width < 168
        and p["rect"].height < 0.01 and 62.35 <= p["rect"].y0 <= 134.24
    }, reverse=True)
    assert len(grid_y) == 5
    scale = (grid_y[0] - grid_y[-1]) / 40.0
    assert np.allclose(np.diff(grid_y), -scale * 10, atol=0.02)
    columns = {}
    for path in paths:
        rect = path["rect"]
        if path["type"] != "f" or not path["fill"]:
            continue
        rgb = tuple(round(c * 255) for c in path["fill"])
        if rgb not in SOURCE_FILLS or not (7.12 < rect.width < 7.16):
            continue
        if not (80 < rect.x0 < 235 and abs(rect.y1 - grid_y[0]) < 0.02):
            continue
        columns.setdefault(round(rect.x0, 2), {})[SOURCE_FILLS[rgb]] = rect.height / scale
    assert len(columns) == len(MODELS) * len(BATCH)
    heights = {name: [] for name in SOURCE_FILLS.values()}
    for _, column in sorted(columns.items()):
        assert set(column) == set(heights)
        preceding = 0
        for name in heights:
            assert column[name] > preceding
            heights[name].append(column[name] - preceding)
            preceding = column[name]
    arrays = {name: np.array(data).reshape(4, 4) for name, data in heights.items()}
    # Weight storage is batch-independent. KV storage increases with batch.
    assert (np.ptp(arrays["Weights"], axis=1) < 0.01).all()
    assert np.allclose(arrays["KV cache"], arrays["KV cache"][:, :1] * BATCH, atol=0.01)
    return arrays


def plot(heights, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 4, figsize=(5.5, 2.04), sharey=True)
    fig.subplots_adjust(left=0.093, right=0.995, bottom=0.237, top=0.72, wspace=0.08)
    positions = np.arange(len(BATCH))
    for index, (ax, model) in enumerate(zip(axes, MODELS)):
        base = np.zeros(len(BATCH))
        for name, color in COLORS.items():
            heights_gb = heights[name][index]
            ax.bar(positions, heights_gb, bottom=base, width=0.74, color=color,
                   edgecolor="none", linewidth=0)
            base += heights_gb
        ax.set_title(model, fontsize=7.8, pad=4, fontweight="semibold", color="#1d2931")
        ax.set_xticks(positions, labels=BATCH)
        ax.set_xlim(-0.58, len(BATCH) - 0.42)
        ax.set_yticks([0, 10, 20, 30, 40])
        ax.set_ylim(0, 40)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9dfe2", linewidth=0.45)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9da8ae")
        ax.tick_params(length=0, pad=2)
    axes[0].set_ylabel("Memory (GB)", labelpad=2, fontsize=7.8)
    fig.text(0.54, 0.075, "Batch size", ha="center", fontsize=7.8)
    fig.legend([Patch(facecolor=color) for color in COLORS.values()], list(COLORS),
               loc="upper center", bbox_to_anchor=(0.53, 1), frameon=False, ncol=4,
               handlelength=1.15, handletextpad=0.35, columnspacing=1.4, fontsize=7.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Title": "FP16 inference memory at a 4K context",
                                "Subject": "Vector reconstruction of P³-LLM Fig. 3(a)"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "6.5940_TinyML_Final" / "motivation-memory.pdf")
    args = parser.parse_args()
    values = recover_components(args.paper)
    for i, model in enumerate(MODELS):
        print(model, {k: np.round(v[i], 3).tolist() for k, v in values.items()})
    plot(values, args.output)
