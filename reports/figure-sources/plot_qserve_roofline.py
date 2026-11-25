"""Redraw QServe's analytic A100 roofline, sections 3.1 and 3.2.

QServe (MLSys 2025), figure 3 and its A100 hardware footnote:
https://arxiv.org/html/2405.04532v3#S3.SS1
The dashed W4A4 segment is the extension explicitly described in section 3.2;
the original figure plots the four other weight/activation combinations.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT = Path(__file__).resolve().parents[1] / "6.5940_TinyML_Final" / "motivation-roofline.pdf"
BW_TB_S = 2.0
PEAK_TOPS = {16: 312, 8: 624, 4: 1248}


def bandwidth_bound(macs_per_element, bits):
    # Two operations per MAC. The dominant operand is KV or weight, respectively.
    return 2 * BW_TB_S * macs_per_element / (bits / 8)


def gemm_bound(macs_per_element, weight_bits, compute_bits):
    return np.minimum(bandwidth_bound(macs_per_element, weight_bits), PEAK_TOPS[compute_bits])


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#686e75",
        "axes.labelcolor": "#202631",
        "text.color": "#202631",
        "xtick.color": "#333c47",
        "ytick.color": "#333c47",
        "pdf.fonttype": 42,
    })
    fig, (attn, gemm) = plt.subplots(
        1, 2, figsize=(5.5, 2.3), gridspec_kw={"width_ratios": [1, 1.8]},
    )
    fig.subplots_adjust(left=0.088, right=0.987, top=0.845, bottom=0.22, wspace=0.33)
    for ax in (attn, gemm):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=6.7, length=2.5, pad=3, width=0.55)
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.45, color="#dce0e3")
        ax.margins(x=0)
    attn.set_title("(a)  Decode attention", loc="left", fontsize=8.3, fontweight="bold", pad=7)
    gemm.set_title("(b)  Linear projections", loc="left", fontsize=8.3, fontweight="bold", pad=7)
    fig.text(0.52, 0.034, "Arithmetic intensity (MACs / element)", ha="center", fontsize=7.5)
    attn.set_ylabel("Ideal throughput (TOPS)", fontsize=7.1, labelpad=3)

    intensities = np.linspace(0, 2, 101)
    attn.axvline(1, color="#89929d", linestyle=":", linewidth=0.8)
    for bits, label, color, dash in [
        (4, "KV4", "#147b71", "-"),
        (8, "KV8", "#367fb1", "--"),
        (16, "KV16", "#727d8a", "-."),
    ]:
        attn.plot(intensities, bandwidth_bound(intensities, bits),
                  color=color, linestyle=dash, linewidth=1.5, label=label)
        attn.plot(1, bandwidth_bound(1, bits), marker="o", markersize=3,
                  color=color, markeredgecolor="white", markeredgewidth=0.4)
    attn.set(xlim=(0, 2), ylim=(0, 16.8), xticks=[0, 1, 2], yticks=[0, 4, 8, 12, 16])
    attn.legend(loc="upper left", fontsize=6.5, handlelength=1.6, labelspacing=0.32,
                frameon=False, borderaxespad=0.32)

    intensities = np.linspace(0, 192, 769)
    gemm.vlines(78, 0, 624, color="#9da4aa", linestyle=":", linewidth=0.75)
    # Shared roofs are drawn with different line styles. The W4A4 extension
    # is shown only where its ideal envelope is higher than W4A8's.
    for name, wbits, cbits, color, style, width in [
        ("W4A8", 4, 8, "#147b71", "-", 2.1),
        ("W8A8", 8, 8, "#b26a1d", "--", 1.45),
        ("W4A16", 4, 16, "#367fb1", (0, (2, 2)), 1.45),
        ("W16A16", 16, 16, "#586573", "-.", 1.3),
    ]:
        gemm.plot(intensities, gemm_bound(intensities, wbits, cbits),
                  label=name, color=color, linestyle=style, linewidth=width)
    extension = intensities[intensities >= 78]
    gemm.plot(extension, gemm_bound(extension, 4, 4), label="W4A4 extension",
              color="#8b5181", linestyle=(0, (5, 2)), linewidth=1.45)
    gemm.plot(78, 624, marker="o", markersize=3, color="#147b71")
    gemm.set(xlim=(0, 192), ylim=(0, 1320), xticks=[0, 32, 78, 128, 192],
             yticks=[0, 312, 624, 936, 1248])
    gemm.legend(loc="upper left", ncols=2, fontsize=6, handlelength=1.55, labelspacing=0.32,
                handletextpad=0.45, columnspacing=0.9, frameon=False, borderaxespad=0.32)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)


if __name__ == "__main__":
    main()
