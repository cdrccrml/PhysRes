"""Rebuild the comparison figure from saved CSV files."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path("benchmarks/run")
scores = pd.read_csv(out/"scores.csv")
pred = pd.read_csv(out/"predictions.csv").iloc[:80]
lags = scores.filter(regex="^lag").columns
degrees = scores.filter(regex="^degree").columns
orders = scores.filter(regex="^NARMA").columns
fig, ((a,b),(c,d)) = plt.subplots(2, 2, figsize=(11, 6.8))
task = "NARMA10" if "NARMA10" in orders else orders[0]
d.plot(pred[task], color="#222222", lw=2, label="Target")
for i, (name, group) in enumerate(scores.groupby("model", sort=False)):
    color = ["#00796b", "#3455ab", "#b04a20", "#827789"][i]
    for ax, columns in [(a, orders),
                        (c, degrees)]:
        vals = group[columns]
        ax.bar(np.arange(len(columns))+(i-1.5)*.2, vals.mean(), .19, yerr=vals.std(),
               capsize=2, color=color, label=name)
    mem = group[lags]
    x = np.arange(1,len(lags)+1)
    b.plot(x, mem.mean(), color=color)
    b.fill_between(x, mem.mean()-mem.std(), mem.mean()+mem.std(), color=color, alpha=.13)
    d.plot(pred[task+"_"+name], color=color, lw=1.1, label=name)
a.set(xticks=range(len(orders)), xticklabels=orders, ylabel="NRMSE")
b.set(xlabel="Delay (samples)", ylabel="Squared correlation", xlim=(1,len(lags)))
c.set(xticks=range(len(degrees)), xticklabels=[s.replace("degree", "Degree ") for s in degrees], ylabel="Summed capacity")
d.set(xlabel="Test sample", ylabel="Output")
for ax, title in zip((a,b,c,d), ["NARMA error", "Linear memory", "IPC by polynomial degree",
                                  f"{task}  ·  first seed"]):
    ax.set_title(title, loc="left", weight="bold")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
fig.legend(*d.get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False)
fig.tight_layout(rect=(0,0,1,.94), h_pad=2, w_pad=2)
for ext in ("pdf","png"):
    fig.savefig(out/f"comparison.{ext}", dpi=210)
