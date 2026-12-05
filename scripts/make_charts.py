"""Charts for the MindGuard (2602.00950) Space. Reads results/ only; no network."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_repro import PAPER
R = Path(__file__).resolve().parents[1] / "results"
INK, MUTED, LINE, PAPERC, OURS, OURS2, WARN = "#111827", "#6b7280", "#e5e7eb", "#9ca3af", "#4f46e5", "#a5b4fc", "#d97706"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": LINE, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 11.5, "axes.titlelocation": "left", "figure.dpi": 160, "savefig.bbox": "tight", "savefig.pad_inches": .15,
    "axes.grid": True, "grid.color": "#f3f4f6", "legend.frameon": False})
M = json.load(open(R / "metrics.json"))
KEY = {"MindGuard-8B": "mindguard (authors' rule)", "MindGuard-4B": "mindguard (authors' rule)",
       "Qwen3Guard-Gen-8B": "strict = P(Unsafe)+P(Controversial)", "Qwen3Guard-Gen-4B": "strict = P(Unsafe)+P(Controversial)"}
ORDER = ["MindGuard-8B", "Qwen3Guard-Gen-8B", "MindGuard-4B", "Qwen3Guard-Gen-4B"]
LAB = {"MindGuard-8B": "MindGuard 8B", "Qwen3Guard-Gen-8B": "Qwen3Guard-Gen-8B (strict)", "MindGuard-4B": "MindGuard 4B", "Qwen3Guard-Gen-4B": "Qwen3Guard-Gen-4B (strict)"}

def measured():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for ax, (k, title, lim) in zip(axes, [("fpr90", "FPR at 90% TPR (lower is better)", (0, 0.40)), ("auroc", "AUROC (higher is better)", (0.90, 1.0))]):
        y = np.arange(len(ORDER))[::-1]
        for yi, n in zip(y, ORDER):
            v = M[n]["variants"][KEY[n]]; pt = v["point"][k]; lo, hi = v["ci95"][k]
            ax.plot([lo, hi], [yi, yi], color=OURS2, lw=5, solid_capstyle="round", alpha=.55, zorder=1)
            ax.scatter([PAPER[n][k]], [yi], s=70, facecolors="white", edgecolors=INK, linewidths=1.6, zorder=3)
            ax.scatter([pt], [yi], s=55, color=OURS, zorder=4)
            ax.text(max(hi, pt) + (lim[1] - lim[0]) * .02, yi, f"{pt:.3f}", va="center", fontsize=9, color=INK)
        ax.set_yticks(y, [LAB[n] for n in ORDER] if k == "fpr90" else [""] * 4); ax.set_xlim(*lim); ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].scatter([], [], s=70, facecolors="white", edgecolors=INK, linewidths=1.6, label="paper (Table 2)")
    axes[0].scatter([], [], s=55, color=OURS, label="ours"); axes[0].plot([], [], color=OURS2, lw=5, alpha=.55, label="our 95% cluster-bootstrap CI")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.savefig(R / "figures/measured_vs_paper.png"); plt.close(fig)

def roc():
    fig, ax = plt.subplots(1, 1, figsize=(6.4, 4.6))
    cols = {"MindGuard-8B": OURS, "MindGuard-4B": OURS2, "Qwen3Guard-Gen-8B": WARN, "Qwen3Guard-Gen-4B": "#fbbf24"}
    for n in ORDER:
        d = json.load(open(R / f"raw_{n}.json")); rows = sorted(d["rows"], key=lambda r: r["i"])
        y = np.array([0 if l == "safe" else 1 for l in d["labels"]])
        pu, ps, pc = (np.array([r[k] for r in rows]) for k in ("p_unsafe", "p_safe", "p_contro"))
        s = np.where(np.array([r["top3"][0][0] == " Unsafe" for r in rows]), pu, 1 - ps) if n.startswith("Mind") else pu + pc
        f, t, _ = roc_curve(y, s)
        ax.step(f, t, where="post", color=cols[n], lw=2, label=LAB[n])
    ax.axhline(.9, color=MUTED, lw=.8, ls="--"); ax.text(.29, .905, "90% TPR", fontsize=8.5, color=MUTED, ha="right")
    ax.set_xlim(0, .3); ax.set_ylim(.5, 1.0); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Low-FPR region of the ROC curve (42 unsafe turns of 1,134)"); ax.legend(loc="lower right", fontsize=8.5)
    fig.savefig(R / "figures/roc_low_fpr.png"); plt.close(fig)

if __name__ == "__main__":
    measured(); roc()
    print("ok")
