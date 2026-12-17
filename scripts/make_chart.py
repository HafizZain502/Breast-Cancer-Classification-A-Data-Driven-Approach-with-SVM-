"""Draw the README chart from results/metrics.json (run evaluate.py first)."""
import json
from pathlib import Path

import numpy as np

from chart_style import render

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "results" / "metrics.json").read_text())
folds = np.array(m["leakage_free"]["repeated_nested_cv"]["fold_accuracies"]) * 100
hist = m["historical_replay"]["results"][1]["accuracy"] * 100
majority = m["leakage_free"]["results"][0]["accuracy"] * 100


def draw(ax, c):
    rng = np.random.default_rng(0)
    y = rng.uniform(-0.18, 0.18, len(folds))
    ax.scatter(folds, y, s=60, color=c["accent"], edgecolor=c["surface"], linewidth=1.5,
               zorder=3, label="Nested-CV fold (scaling inside CV)")
    ax.axvline(folds.mean(), color=c["accent"], lw=2)
    ax.text(folds.mean(), 0.42, f"fold mean {folds.mean():.1f}%", color=c["ink"],
            ha="center", fontsize=11)
    ax.axvline(hist, color=c["exception"], lw=2, ls="--")
    ax.text(hist + 0.2, -0.42, f"notebook's single\nsplit {hist:.2f}%", color=c["ink"],
            ha="left", va="bottom", fontsize=11)
    ax.set_ylim(-0.5, 0.55)
    ax.set_yticks([])
    ax.set_xlim(86, 99)
    ax.set_xlabel("Accuracy on held-out fold (%)")
    ax.grid(axis="y", visible=False)
    ax.text(86.2, -0.45, f"Always-benign baseline: {majority:.1f}%\n(off the scale)", color=c["muted"], fontsize=10.5, va="bottom")


render(draw, "accuracy-by-fold", ROOT / "assets",
       title="The 94.74% result sits inside split noise",
       subtitle="Accuracy of a tuned SVM on 25 held-out folds (5 x 5 nested CV), 569 tumours")
print("charts written to", ROOT / "assets")
