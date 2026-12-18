"""Draw the nonlinear memory maps and rank comparisons from saved data."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .compare import BENCH


def plot(out):
    scores = pd.read_csv(out/"scores.csv")
    cells = pd.read_csv(out/"memory.csv")
    groups = scores.groupby("model", sort=False)
    labels = list(groups.groups)
    short = [name.replace("PhysRes ", "") for name in labels]
    fig = plt.figure(figsize=(13, 8), layout="constrained")
    outer = fig.add_gridspec(2, 1, height_ratios=(1.5, 1))
    grid = outer[0].subgridspec(2, 5)
    axes = []
    for i, name in enumerate(labels):
        ax = fig.add_subplot(grid[i//5, i%5])
        axes.append(ax)
        vals = cells[cells.model == name].pivot_table(index="nu", columns="lag", values="capacity")
        im = ax.imshow(vals, vmin=0, vmax=1, aspect="auto", origin="lower", cmap="viridis")
        ticks = [1, *range(5, len(vals.columns)+1, 5)]
        ax.set(xticks=np.array(ticks)-1, xticklabels=ticks, yticks=range(len(vals)),
               yticklabels=[f"{v:g}" for v in vals.index] if i % 5 == 0 else [])
        ax.set_title(name, loc="left", weight="bold", size=11)
        if i % 5 == 0:
            ax.set_ylabel("Strength ν")
        if i >= 5:
            ax.set_xlabel("Delay (samples)")
    fig.colorbar(im, ax=axes, label="Mean nonlinear memory capacity", shrink=.88)
    lower = outer[1].subgridspec(1, 2)
    x = np.arange(len(labels))
    for j, (metric, title) in enumerate([("KR", "Kernel rank"), ("GR", "Generalization rank")]):
        ax = fig.add_subplot(lower[j])
        for i, (suffix, label, color) in enumerate([("", "Raw states", "#135b73"),
                                                  ("_centered", "Common mean removed", "#bc5125")]):
            values = groups[metric+suffix]
            ax.bar(x+(i-.5)*.38, values.mean(), width=.38, color=color,
                   yerr=values.std(), capsize=2, label=label)
        ax.set(xticks=x, xticklabels=short, ylabel="Rank")
        ax.tick_params(axis="x", labelrotation=38, labelsize=9)
        ax.set_title(title, loc="left", weight="bold")
        ax.legend(frameon=False, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    for ext in ("png", "pdf"):
        fig.savefig(out/f"extended.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    plot(BENCH / "run" / "extended")
