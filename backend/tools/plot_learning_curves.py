"""Plot rolling training success (per difficulty) from guided_rl training_history.json files.

Usage: python tools/plot_learning_curves.py OUT.png RUN_DIR [RUN_DIR ...]
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rolling(x, w=50):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def main(out, runs):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for run in runs:
        hist = json.load(open(os.path.join(run, "training_history.json"), encoding="utf-8"))
        for ax, level in zip(axes, ("easy", "medium", "hard")):
            rows = [h for h in hist if h["difficulty"] == level]
            ys = rolling([h["success"] for h in rows])
            ax.plot(range(len(ys)), ys, label=os.path.basename(run.rstrip("/\\")))
    for ax, level in zip(axes, ("easy", "medium", "hard")):
        ax.set_title(f"{level} - training team success (rolling 50, exploration on)")
        ax.set_xlabel(f"{level} training episode")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("success rate")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
