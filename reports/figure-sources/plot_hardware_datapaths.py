"""Weight-path PE comparison; P³-LLM Fig. 6(a), Secs. V-A and V-C.

The signed INT8 x INT4 reference is a proposed comparison circuit. Both paths
show the same four terms per output. Widths on the right are internal PCU
widths from Fig. 6(a), including the common six-bit multiplier inputs.
https://arxiv.org/html/2511.06838v4#S5.SS1
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


DEST = Path(__file__).resolve().parents[1] / "6.5940_TinyML_Final" / "hardware-datapaths.pdf"
INK = "#24313b"
WIRE = "#53636c"
TEAL = "#216c68"


def label(ax, x, y, text, size=7.0, *, color=INK, bold=False, align="center"):
    ax.text(x, y, text, fontsize=size, color=color, va="center", ha=align,
            fontweight="bold" if bold else "normal", linespacing=1.1)


def box(ax, x, y, width, height, text, *, mixed=False, size=7.1):
    ax.add_patch(Rectangle((x, y), width, height,
                           facecolor="#e8f3f1" if mixed else "#f1f4f6",
                           edgecolor=TEAL if mixed else "#6a7881",
                           linewidth=0.7, zorder=2))
    label(ax, x + width / 2, y + height / 2, text, size=size)


def wire(ax, points, color=WIRE):
    x, y = zip(*points)
    ax.plot(x[:-1], y[:-1], color=color, linewidth=0.75, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>",
                                 mutation_scale=6, linewidth=0.75,
                                 color=color, shrinkA=0, shrinkB=0, zorder=3))


def bus_width(ax, x, y, text):
    label(ax, x, y, text, size=6.4, align="left", color=WIRE)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(5.5, 3.17))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 550), ylim=(317, 0))
    ax.set_axis_off()
    ax.plot([258, 258], [2, 279], color="#d7dee2", linewidth=0.55)

    # Four identically wired product lanes feed each reducer.
    label(ax, 6, 8, "(a)  Signed integer reference", 8.1, bold=True, align="left")
    label(ax, 272, 8, "(b)  P³-LLM mixed-format PE", 8.1, bold=True, align="left")
    for x, width in ((3, 245), (268, 279)):
        ax.add_patch(Rectangle((x, 22), width, 149, fill=False,
                               linewidth=0.6, edgecolor="#aab4ba",
                               linestyle=(0, (2.2, 1.8))))
    for x in (12, 277):
        label(ax, x, 32, "Product lane  ×4", 6.8, align="left", color=WIRE)

    # Left reference. Its 12-bit product and 14-bit four-way sum are exact
    # signed widths for two's complement INT8 x INT4.
    box(ax, 12, 46, 101, 26, "INT8 activation")
    box(ax, 129, 46, 108, 26, "INT4 weight")
    box(ax, 42, 98, 164, 29, "8 × 4 signed multiply")
    wire(ax, [(62, 72), (62, 84), (89, 84), (89, 98)])
    wire(ax, [(183, 72), (183, 84), (160, 84), (160, 98)])
    wire(ax, [(124, 127), (124, 192)])
    bus_width(ax, 132, 179, "4 × 12 bits")

    # Right path. The common signed significand bus accommodates E4M3 input
    # as well as the other formats supported by the original PCU.
    box(ax, 278, 46, 111, 26, "FP8 activation")
    box(ax, 405, 46, 132, 26, "W4 code + group ID")
    box(ax, 292, 84, 106, 23, "Unpack E4M3FN", mixed=True, size=6.7)
    box(ax, 410, 84, 122, 23, "Codebook decode", mixed=True, size=6.7)
    wire(ax, [(336, 72), (336, 84)])
    wire(ax, [(471, 72), (471, 84)])
    box(ax, 351, 122, 142, 20, "6 × 6 signed multiply", mixed=True, size=6.8)
    wire(ax, [(373, 107), (373, 122)])
    wire(ax, [(471, 107), (471, 122)])
    box(ax, 351, 149, 142, 17, "Shift 12-bit product", mixed=True, size=6.65)
    wire(ax, [(422, 142), (422, 149)])
    wire(ax, [(298, 107), (298, 157.5), (351, 157.5)], color=TEAL)
    label(ax, 301, 135, "exp. (4)", 6.2, align="left", color=TEAL)
    wire(ax, [(422, 166), (422, 192)])
    bus_width(ax, 431, 179, "4 × 26 bits")

    # The reference is sized to match the four-way reduction and output
    # registers. The figure ends before the outer activation/group scale.
    for center, reduced_bits in ((124, 14), (422, 28)):
        box(ax, center - 85, 192, 170, 24, "4:2 compressor tree")
        wire(ax, [(center, 216), (center, 239)])
        bus_width(ax, center + 8, 228, f"{reduced_bits} bits")
        box(ax, center - 85, 239, 170, 24, "32-bit accumulator")
        wire(ax, [(center, 263), (center, 279)])

    ax.plot([3, 547], [285, 285], color="#b7c1c7", linewidth=0.7)
    label(ax, 275, 297, "16 PEs per tile  ·  4 shared activations  ·  64 weight codes (256 bits)",
          size=7.05)
    label(ax, 275, 311, "Each tile updates 16 partial sums. Rescale each completed G128 partial sum.",
          size=6.65, color=WIRE)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(DEST, metadata={"Title": "Integer and mixed-format dot-product datapaths"})
    plt.close(fig)


if __name__ == "__main__":
    main()
