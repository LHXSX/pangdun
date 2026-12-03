#!/usr/bin/env python3
"""Publication-grade figures for the 16 GB laptop 125B MoE report."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import font_manager, patheffects
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

PLEX = "/usr/share/fonts/truetype/sand-box/google/IBM Plex Sans/IBMPlexSans-VariableFont_wdth,wght.ttf"
CJK_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CJK_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

font_manager.fontManager.addfont(PLEX)
font_manager.fontManager.addfont(CJK_REG)
font_manager.fontManager.addfont(CJK_BOLD)

# Family fallback: Latin from IBM Plex Sans, CJK from Noto Sans CJK SC
plt.rcParams.update({
    "font.family": ["IBM Plex Sans", "Noto Sans CJK SC"],
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "medium",
    "axes.labelsize": 10.5,
    "axes.linewidth": 0.7,
    "axes.edgecolor": "#8B949E",
    "axes.labelcolor": "#1F2328",
    "axes.unicode_minus": False,
    "xtick.color": "#1F2328",
    "ytick.color": "#1F2328",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
    "savefig.edgecolor": "none",
    "text.color": "#1F2328",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

FP = FontProperties(family="IBM Plex Sans")
FP_CJK = FontProperties(fname=CJK_REG)
FP_CJK_B = FontProperties(fname=CJK_BOLD)
# Combined: matplotlib will use rc family list if we just set family

# Colorblind-safe, paper-like palette
C_LIVE = "#0072B2"
C_IQ3 = "#56B4E9"
C_IQ4 = "#E69F00"
C_DQ6 = "#009E73"
C_MUTED = "#8B949E"
C_RULE = "#D0D7DE"
C_GRID = "#EEF1F4"
C_INK = "#1F2328"
C_SUB = "#4B5563"
C_BG_SOFT = "#F6F8FA"

OUTS = [
    Path("assets"),
    Path("/workspace/open-source-release/16gb-laptop-125b-moe/assets"),
]


def save(fig: plt.Figure, name: str) -> list[Path]:
    paths = []
    for d in OUTS:
        d.mkdir(parents=True, exist_ok=True)
        p = d / name
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.18)
        paths.append(p)
        print(f"wrote {p} ({p.stat().st_size} bytes)")
    return paths


def style_axes(ax, ylabel: str, title: str, subtitle: str | None = None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_RULE)
    ax.spines["bottom"].set_color(C_RULE)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=C_GRID, linewidth=0.8)
    ax.set_ylabel(ylabel, color=C_SUB, labelpad=8)
    ax.set_title(title, loc="left", pad=14, color=C_INK, fontweight="medium")
    if subtitle:
        ax.text(
            0.0,
            1.015,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.5,
            color=C_SUB,
            clip_on=False,
        )


def fig_throughput():
    labels = ["Short", "Code", "14.5K Long", "Exam Median", "Exam Peak"]
    series = [
        ("IQ3_S Live (prior=1.5)", [131.6, 194.9, 140.8, 208.9, 256.3], C_LIVE),
        ("IQ3_S e9-p10", [125.7, 174.7, 126.7, 200.6, 238.7], C_IQ3),
        ("IQ4_XS e9-p10", [114.0, 143.9, 111.0, 191.6, 228.7], C_IQ4),
        ("DQ6 ram192-p10", [np.nan, np.nan, np.nan, 189.1, 223.1], C_DQ6),
    ]
    x = np.arange(len(labels), dtype=float)
    n = len(series)
    width = 0.18
    offsets = (np.arange(n) - (n - 1) / 2) * width

    fig, ax = plt.subplots(figsize=(11.2, 6.15))
    fig.subplots_adjust(top=0.86, bottom=0.16)
    style_axes(
        ax,
        ylabel="Decode throughput (tok/s)",
        title="Decode throughput across 125B MoE quantizations",
        subtitle="Acer Shadow SH18-71  ·  RTX 5080 Laptop 16 GB  ·  192 GB DDR5-4000  ·  Basalt 0.5.6  ·  verified single-run measurements",
    )

    for off, (name, vals, color) in zip(offsets, series):
        arr = np.array(vals, dtype=float)
        mask = ~np.isnan(arr)
        bars = ax.bar(
            x[mask] + off,
            arr[mask],
            width=width * 0.92,
            color=color,
            label=name,
            zorder=3,
            linewidth=0,
        )
        for rect, v in zip(bars, arr[mask]):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 3.2,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.4,
                color=C_INK,
                zorder=4,
            )
        # n/a markers for missing DQ6 speed-suite points
        for xi, missing in zip(x, np.isnan(arr)):
            if missing:
                ax.text(
                    xi + off,
                    4.5,
                    "n/a",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color=C_MUTED,
                    style="italic",
                    zorder=4,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 290)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.10), handlelength=0.9, columnspacing=1.4)
    ax.text(
        0.0,
        -0.22,
        "DQ6 short / code / 14.5K were not run in the controlled speed suite; exam median and peak are from the same-day ram192-p10 exam. 14.5K prompt = 14,562 tokens.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.6,
        color=C_MUTED,
    )
    save(fig, "throughput-comparison.png")
    plt.close(fig)


def fig_accuracy():
    stages = ["Bare\nsingle pass", "Gated Yin-Yang\n(3072 cap, 0 reg.)", "Full-stack\n+ Python (0 reg.)"]
    series = [
        ("IQ3_S Live", [86.5, 94.8, 99.0], ["83/96", "91/96", "95/96"], C_LIVE),
        ("IQ3_S e9-p10", [81.2, 94.8, 100.0], ["78/96", "91/96", "96/96"], C_IQ3),
        ("IQ4_XS e9-p10", [87.5, 94.8, 96.9], ["84/96", "91/96", "93/96"], C_IQ4),
        ("DQ6 ram192-p10", [87.5, 93.8, 96.9], ["84/96", "90/96", "93/96"], C_DQ6),
    ]
    x = np.arange(len(stages), dtype=float)
    n = len(series)
    width = 0.18
    offsets = (np.arange(n) - (n - 1) / 2) * width

    fig, ax = plt.subplots(figsize=(11.2, 6.25))
    fig.subplots_adjust(top=0.86, bottom=0.18)
    style_axes(
        ax,
        ylabel="96-question accuracy (%)",
        title="Accuracy progression under gated Yin-Yang and full-stack verification",
        subtitle="Same 96-question exam (2 × 48). The acceptance gate is 0-regression: a revision is taken only on a clean stop plus a valid REVISED verdict.",
    )

    # faint horizontal references
    for y, lab in ((86.5, None), (94.8, None), (100, "100%")):
        ax.axhline(y, color=C_RULE, linewidth=0.6, linestyle="--", zorder=1)
    ax.axhline(100, color=C_RULE, linewidth=0.6, linestyle="--", zorder=1)

    # step/line tracks the Live series through its own bar centers, not the group midpoint
    live_vals = np.array(series[0][1], dtype=float)
    live_x = x + offsets[0]
    ax.plot(live_x, live_vals, color=C_LIVE, linewidth=1.5, alpha=0.45, zorder=2, linestyle="-")
    ax.scatter(live_x, live_vals, s=22, color=C_LIVE, zorder=5, alpha=0.85, edgecolors="white", linewidths=0.6)

    for off, (name, vals, scores, color) in zip(offsets, series):
        arr = np.array(vals, dtype=float)
        bars = ax.bar(
            x + off,
            arr,
            width=width * 0.92,
            color=color,
            label=name,
            zorder=3,
            linewidth=0,
        )
        for rect, v, sc in zip(bars, arr, scores):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 0.55,
                f"{v:.1f}%\n{sc}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color=C_INK,
                linespacing=1.15,
                zorder=4,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylim(70, 108)
    ax.set_yticks([70, 75, 80, 85, 90, 95, 100])
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14), handlelength=0.9, columnspacing=1.4)
    ax.text(
        0.0,
        -0.26,
        "Live IQ3_S full-stack remains 95/96 (99.0%): one arithmetic item (arith2.p0) hit the 3072-token ceiling and the gate kept the first-pass answer. Controlled e9-p10 IQ3_S reached 96/96 (100%). Both have 0 regressions.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.6,
        color=C_MUTED,
    )
    save(fig, "accuracy-progression.png")
    plt.close(fig)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(11.2, 8.05))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.subplots_adjust(left=0.04, right=0.96, top=0.90, bottom=0.06)

    ax.text(
        0.0,
        97.6,
        "Four-layer residency-first stack on a 16 GB laptop",
        fontsize=13.2,
        color=C_INK,
        fontweight="medium",
        va="top",
        ha="left",
        transform=ax.transData,
    )
    ax.text(
        0.0,
        93.4,
        "Weights (81.6–122.6 GB) are pinned in 192 GB DDR5-4000; only hot experts reside in 16 GB VRAM. Verification and knowledge compounding add no GPU memory.",
        fontsize=8.6,
        color=C_SUB,
        va="top",
        ha="left",
    )

    layers = [
        {
            "tag": "LAYER 1",
            "title": "Residency & 9-expert hot routing",
            "body": "16 GB VRAM  +  192 GB DDR5-4000  ·  route-prior = 1.5  ·  9 experts  ·  kv = int8",
            "metrics": [
                ("95.9%", "hot-expert hit @ 14.5K"),
                ("0.0%", "PCIe expert thrash"),
                ("208.9", "exam median tok/s"),
            ],
            "color": C_LIVE,
        },
        {
            "tag": "LAYER 2",
            "title": "Gated Yin-Yang  ·  0-regression verification",
            "body": "Alternate-method re-derivation  ·  accept only if  finish_reason = stop  ∧  VERDICT = REVISED  ∧  FINAL_ANSWER ≠ ∅  ·  else keep_first",
            "metrics": [
                ("94.8%", "91/96 after Yin-Yang"),
                ("0", "regressions"),
                ("3072", "token ceiling"),
            ],
            "color": "#3B6D8C",
        },
        {
            "tag": "LAYER 3",
            "title": "Local Python deterministic check",
            "body": "Arithmetic  ·  base conversion  ·  counting  ·  JSON validation  —  the model proposes, the program decides when the task is decidable.",
            "metrics": [
                ("99.0%", "95/96 live full-stack"),
                ("100%", "96/96 on e9-p10"),
                ("0", "regressions"),
            ],
            "color": C_DQ6,
        },
        {
            "tag": "LAYER 4",
            "title": "Zero-VRAM knowledge compounding",
            "body": "Node 24  node:sqlite + WAL  ·  Chinese uni/bi-gram FTS5  ·  CRAG disambiguation  ·  card injection < 4,000 tokens",
            "metrics": [
                ("0.23 ms", "prod FTS5 median"),
                ("3.78 s", "cold learn"),
                ("14 ms", "warm hit"),
            ],
            "color": C_IQ4,
        },
    ]

    # vertical stack, y from top
    top = 88.5
    height = 16.8
    gap = 3.6
    left = 1.5
    width = 97.0

    for i, layer in enumerate(layers):
        y = top - i * (height + gap)
        # card
        card = FancyBboxPatch(
            (left, y - height),
            width,
            height,
            boxstyle="round,pad=0.4,rounding_size=1.1",
            linewidth=0.9,
            edgecolor=C_RULE,
            facecolor=C_BG_SOFT if i % 2 == 0 else "#FFFFFF",
            mutation_aspect=0.4,
            zorder=2,
        )
        ax.add_patch(card)
        # left accent
        accent = FancyBboxPatch(
            (left, y - height),
            1.15,
            height,
            boxstyle="round,pad=0.05,rounding_size=0.4",
            linewidth=0,
            facecolor=layer["color"],
            zorder=3,
        )
        ax.add_patch(accent)

        ax.text(
            left + 3.0,
            y - 2.15,
            layer["tag"],
            fontsize=7.4,
            color=layer["color"],
            fontweight="medium",
            va="top",
            zorder=4,
        )
        ax.text(
            left + 14.5,
            y - 2.15,
            layer["title"],
            fontsize=11.0,
            color=C_INK,
            fontweight="medium",
            va="top",
            zorder=4,
        )
        ax.text(
            left + 3.0,
            y - 5.9,
            layer["body"],
            fontsize=8.0,
            color=C_SUB,
            va="top",
            zorder=4,
        )

        # metric chips
        chip_w = 28.5
        chip_h = 5.6
        chip_y = y - height + 1.5
        start_x = left + 3.0
        spacing = 30.6
        for j, (val, cap) in enumerate(layer["metrics"]):
            cx = start_x + j * spacing
            chip = FancyBboxPatch(
                (cx, chip_y),
                chip_w,
                chip_h,
                boxstyle="round,pad=0.25,rounding_size=0.5",
                linewidth=0.6,
                edgecolor="#E6EBF0",
                facecolor="#FFFFFF",
                zorder=4,
            )
            ax.add_patch(chip)
            ax.text(
                cx + 1.0,
                chip_y + chip_h * 0.68,
                val,
                fontsize=10.2,
                color=layer["color"],
                fontweight="medium",
                va="center",
                ha="left",
                zorder=5,
            )
            ax.text(
                cx + 1.0,
                chip_y + chip_h * 0.28,
                cap,
                fontsize=6.8,
                color=C_MUTED,
                va="center",
                ha="left",
                zorder=5,
            )

        if i < len(layers) - 1:
            y0 = y - height - 0.15
            y1 = y - height - gap + 0.25
            ax.annotate(
                "",
                xy=(50, y1),
                xytext=(50, y0),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=C_MUTED,
                    lw=1.05,
                    mutation_scale=10,
                ),
                zorder=5,
            )

    ax.text(
        0.0,
        2.0,
        "Live production IQ3_S  ·  2026-12-03 23:49 – 2026-12-04 00:05 Asia/Shanghai (UTC+8)  ·  no invented figures",
        fontsize=7.5,
        color=C_MUTED,
        ha="left",
        va="center",
    )
    save(fig, "architecture-4layer.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_throughput()
    fig_accuracy()
    fig_architecture()
    print("done")
