"""Static figures for the README and the post."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

BLUE = "#257de0"  # detector + cerro-watch
ORANGE = "#f47230"  # detector alone
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
REGION_NAMES = {"europe": "Europe", "north-america": "North America", "south-america": "South America (Chile)"}


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


AQUA = "#00b894"
REGION_COLORS = {"europe": BLUE, "north-america": ORANGE, "south-america": AQUA}


def results_figure(results: dict, out: Path) -> None:
    """Left: detector out of region, catch rate vs false alarm rate per region.
    Right: what a two frame confirmation does at sequence level."""
    curves = results["_curves"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150, gridspec_kw=dict(width_ratios=[1.25, 1]))
    for region in ("europe", "north-america", "south-america"):
        pts = sorted(curves[f"{region}|score_base"])
        reg = results["regions"][region]
        label = f"{REGION_NAMES[region]}, {reg['cameras']} cameras"
        ax.plot([p[0] * 100 for p in pts], [p[1] * 100 for p in pts], color=REGION_COLORS[region], lw=2, label=label)
    ax.axvline(10, color=MUTED, lw=1, ls=":")
    ax.text(10.5, 8, "10% budget", fontsize=8, color=MUTED)
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 100)
    ax.set_xlabel("frames with a false alarm (%)", fontsize=9, color=MUTED)
    ax.set_ylabel("smoke frames caught (%)", fontsize=9, color=MUTED)
    ax.set_title("Same open detector, three regions", fontsize=10, color=TEXT)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    _style(ax)

    seq = results["sequences"]
    one, two = seq["score_base_hits1"], seq["score_base_hits2"]
    groups = ["smoke sequences caught", "sequences with a false alert"]
    v1 = [one["caught"] * 100, one["sequences_with_false_alert"] * 100]
    v2 = [two["caught"] * 100, two["sequences_with_false_alert"] * 100]
    x = range(len(groups))
    w = 0.36
    b1 = bx.bar([i - w / 2 - 0.01 for i in x], v1, w, color=ORANGE, label="alert on 1 frame")
    b2 = bx.bar([i + w / 2 + 0.01 for i in x], v2, w, color=BLUE, label="alert after 2 frames")
    for bars in (b1, b2):
        for r in bars:
            bx.text(
                r.get_x() + r.get_width() / 2,
                r.get_height() + 1.5,
                f"{r.get_height():.1f}%",
                ha="center",
                fontsize=8.5,
                color=TEXT,
            )
    bx.set_xticks(list(x), groups, fontsize=9, color=TEXT)
    bx.set_ylim(0, 110)
    bx.set_title(f"{seq['sequences']} real smoke sequences, same threshold", fontsize=10, color=TEXT)
    bx.legend(frameon=False, fontsize=8.5, loc="upper right")
    _style(bx)
    bx.grid(axis="x", visible=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def architecture_figure(out: Path) -> None:
    stages = [
        ("Ridge camera\nframes", "one frame every\n30 to 60 s"),
        ("Smoke detector", "Pyronear YOLO11s\nONNX, onnxruntime"),
        ("Sky re-scorer", "ncnn sky mask,\nLightGBM\n(tested, off by\ndefault)"),
        ("Region held out\nevaluation", "train elsewhere,\nmeasure on new\ncameras"),
        ("Alarm budget", "threshold from a\nClopper-Pearson\nbound, own cameras"),
        ("2 frame track", "plume must persist\nbefore an alert"),
        ("Alert", "bearing from the\ncamera, two bearings\ncross, Spanish text"),
    ]
    fig, ax = plt.subplots(figsize=(13, 3.2), dpi=150)
    ax.set_xlim(0, len(stages) * 1.9)
    ax.set_ylim(0, 3)
    ax.axis("off")
    for i, (title, body) in enumerate(stages):
        x = 0.15 + i * 1.9
        color = BLUE if i in (3, 4, 5, 6) else MUTED
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.45),
                1.55,
                2.1,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                fc="white",
                ec=color,
                lw=1.6,
                ls="--" if i == 2 else "-",
            )
        )
        ax.text(x + 0.775, 2.15, title, ha="center", va="center", fontsize=10, color=TEXT, weight="bold")
        ax.text(x + 0.775, 1.2, body, ha="center", va="center", fontsize=8.5, color=MUTED)
        if i < len(stages) - 1:
            ax.annotate(
                "", xy=(x + 1.88, 1.5), xytext=(x + 1.6, 1.5), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.4)
            )
    ax.text(
        0.15,
        0.1,
        "Grey: open components (dashed: tested, did not help out of region). Blue: what cerro-watch adds. Laptop CPU.",
        fontsize=8.5,
        color=MUTED,
    )
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def example_figure(img, skyline, dets: list[dict], out: Path, title: str) -> None:
    """One frame with the sky model's skyline and the detector's candidates."""
    import numpy as np

    w, h = img.size
    fig, ax = plt.subplots(figsize=(8, 8 * h / w + 0.6), dpi=150)
    ax.imshow(img)
    xs = (np.arange(len(skyline)) + 0.5) / len(skyline) * w
    ax.plot(xs, np.asarray(skyline) * h, color="#ffffff", linewidth=1.6, linestyle="--")
    ax.text(
        8,
        float(np.asarray(skyline)[0]) * h - 8,
        "skyline from the sky model",
        color="white",
        fontsize=8,
        bbox=dict(fc="#191919", ec="none", pad=1.5, alpha=0.7),
    )
    for d in dets:
        color = BLUE if d["label"] == "real plume" else ORANGE
        ax.add_patch(
            plt.Rectangle(
                (d["x0"] * w, d["y0"] * h), (d["x1"] - d["x0"]) * w, (d["y1"] - d["y0"]) * h, fill=False, ec=color, lw=2
            )
        )
        ax.text(
            d["x0"] * w,
            d["y1"] * h + 14,
            f"{d['label']}, detector {d['conf']:.2f}",
            color="white",
            fontsize=8,
            bbox=dict(fc=color, ec="none", pad=1.5),
        )
    ax.set_title(title, fontsize=10, color=TEXT)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)
