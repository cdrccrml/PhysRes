"""Plot the PhysRes shift sweep from its per-seed scores."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(out):
    scores = pd.read_csv(out / "scores.csv")
    groups = scores.groupby("lamda")
    means = groups.mean(numeric_only=True)
    std = groups.std(numeric_only=True)
    x = np.arange(len(means))
    colors = ["#086e63", "#3a56a1", "#b4461a"]
    fig = plt.figure(figsize=(11, 7), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])
    mem = fig.add_subplot(grid[0, :])
    lags = scores.filter(regex="^lag").columns
    image = mem.imshow(means[lags], vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ticks = [1, *range(5, len(lags)+1, 5)]
    mem.set(yticks=x, yticklabels=means.index, ylabel="Shift λ", xlabel="Delay (samples)",
            xticks=np.array(ticks)-1, xticklabels=ticks)
    mem.set_title("Linear memory by delay", loc="left", weight="bold")
    fig.colorbar(image, ax=mem, label="Mean squared correlation", shrink=.9)
    capacity, ipc, error = [fig.add_subplot(grid[1, i]) for i in range(3)]
    for i, label in enumerate(["MC", "effective_rank"]):
        capacity.errorbar(x+i*.15-.075, means[label], yerr=std[label], fmt="o",
                          capsize=3, color=colors[i], label=["Memory capacity", "Effective rank"][i])
    bottom = np.zeros(len(x))
    for i, order in enumerate([2, 10, 20]):
        degree = means[f"degree{i+1}"]
        ipc.bar(x, degree, bottom=bottom, color=colors[i], label=f"Degree {i+1}")
        bottom += degree.to_numpy()
        label = f"NARMA{order}"
        error.errorbar(x+(i-1)*.15, means[label], yerr=std[label], fmt="o", capsize=3,
                       color=colors[i], label=label)
    ipc.errorbar(x, means.IPC, yerr=std.IPC, fmt="none", ecolor="#222222", capsize=3)
    for ax, title, ymax in [(capacity, "Memory and state rank", 1.32),
                            (ipc, "IPC by degree", 1.2), (error, "Prediction error (NRMSE)", 1.2)]:
        ax.set_title(title, loc="left", weight="bold")
        ax.set(xticks=x, xticklabels=means.index, xlabel="Shift λ", ylim=(0, ax.get_ylim()[1]*ymax))
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper center", fontsize=8, ncol=1 if ax == capacity else 3,
                  columnspacing=.8, handlelength=1)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"sweep.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path("benchmarks/run/lambda"))
