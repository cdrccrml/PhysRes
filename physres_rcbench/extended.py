"""Paired RCbench nonlinear memory, kernel rank and generalization rank."""
import json
from time import perf_counter

import numpy as np
import pandas as pd
from reservoirpy.nodes import Reservoir
from rcbench.tasks.generalizationrank import GeneralizationRankEvaluator
from rcbench.tasks.kernelrank import KernelRankEvaluator
from rcbench.tasks.nonlinearmemory import NonlinearMemoryEvaluator

from .compare import BENCH, encode, paired_inputs


def rank_inputs(seed, spec):
    rng = np.random.default_rng([seed, 1])
    shape = (spec["streams"], spec["length"])
    distinct = rng.uniform(-1, 1, shape)
    prototype = rng.uniform(-1, 1, shape[1])
    noise = rng.normal(0, spec["noise_fraction"] / np.sqrt(3), shape)
    return distinct, prototype + noise


def endpoints(name, streams, seed, cfg):
    """Reset between streams, with identical weights for every stream."""
    if name in ("ESN", "ESN+bias"):
        bias = cfg["control_bias"] if name == "ESN+bias" else 0.0
        node = Reservoir(units=cfg["units"], seed=seed, bias=bias, **cfg["esn"])
        rows = []
        for u in streams:
            rows.append(node.run(u[:, None])[-1].copy())
            node.reset()
        return np.stack(rows)
    return np.stack([encode(name, u, seed, cfg)[-1].copy() for u in streams])


def ranks(distinct, noisy, threshold):
    if not np.isfinite(distinct).all() or not np.isfinite(noisy).all():
        raise ValueError("Nonfinite endpoint states")
    scores = {}
    # RCbench's linear kernel uses X.T @ X, which squares singular values.
    for suffix, t in [("", threshold), ("_loose", threshold/10), ("_strict", threshold*10)]:
        scores["KR"+suffix] = KernelRankEvaluator(
            distinct, threshold=t*t).run_evaluation()["kernel_rank"]
        scores["GR"+suffix] = GeneralizationRankEvaluator(
            noisy.T, threshold=t).run_evaluation()["generalization_rank"]
    # Check sensitivity to the state offset using the same origin for both.
    origin = distinct.mean(axis=0)
    scores["KR_centered"] = KernelRankEvaluator(
        distinct-origin, threshold=threshold**2).run_evaluation()["kernel_rank"]
    scores["GR_centered"] = GeneralizationRankEvaluator(
        (noisy-origin).T, threshold=threshold).run_evaluation()["generalization_rank"]
    return scores


def memory(v, z, seed, cfg):
    spec = cfg["nonlinear_memory"]
    w, length = cfg["washout"], cfg["samples"]
    m = spec["max_delay"]
    if not 1 <= m <= w:
        raise ValueError("Nonlinear delays must fit in the washout")
    ev = NonlinearMemoryEvaluator(v[w-m:], z[w-m:], tau_values=list(range(1, m+1)),
                                  nu_values=spec["nu"], random_state=seed)
    results = ev.run_parameter_sweep(train_ratio=cfg["train_ratio"], num_features="all",
                                     regression_alpha=cfg["ridge"], metric="NMSE")["results"]
    split = w + int(cfg["train_ratio"] * length)
    rows = []
    for lag in ev.tau_values:
        for nu in ev.nu_values:
            r = results[lag, nu]
            if "exception" in r:
                raise RuntimeError(r["exception"])
            np.testing.assert_array_equal(r["y_test"], np.sin(nu*v[split-lag:len(v)-lag]))
            if not np.isfinite(r["error"]) or not np.isfinite(r["capacity"]):
                raise ValueError("Nonfinite nonlinear memory result")
            rows.append(dict(lag=lag, nu=nu, capacity=r["capacity"], nmse=r["error"]))
    return pd.DataFrame(rows)


def run(cfg, out=BENCH / "run" / "extended"):
    out.mkdir(parents=True, exist_ok=True)
    spec = cfg["ranks"]
    if spec["length"] <= cfg["washout"] or spec["length"] < cfg["units"]:
        raise ValueError("Rank streams must cover washout and delay-line history")
    cases = [("PhysRes", dict(cfg, physres=dict(cfg["physres"], lamda=k)))
             for k in cfg["lambda_sweep"]]
    cases.extend((name, cfg) for name in ("ESN", "ESN+bias", "Delay"))
    rows, maps = [], []
    for seed in cfg["seeds"]:
        _, v = paired_inputs(seed, cfg["washout"], cfg["samples"])
        distinct, noisy = rank_inputs(seed, spec)
        for name, settings in cases:
            label = f"PhysRes λ={settings['physres']['lamda']}" if name == "PhysRes" else name
            start = perf_counter()
            grid = memory(v, encode(name, v, seed, settings), seed, cfg)
            maps.append(grid.assign(seed=seed, model=label))
            row = dict(seed=seed, model=label, mean_capacity=grid.capacity.mean(),
                       memory_seconds=perf_counter()-start)
            for nu, group in grid.groupby("nu"):
                row[f"nu_{nu:g}"] = group.capacity.mean()
            start = perf_counter()
            a = endpoints(name, distinct, seed, settings)
            b = endpoints(name, noisy, seed, settings)
            row.update(ranks(a, b, spec["threshold"]))
            row["rank_seconds"] = perf_counter()-start
            rows.append(row)
            print(seed, label, row["mean_capacity"], row["KR"], row["GR"], flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(out/"scores.csv", index=False)
    pd.concat(maps).to_csv(out/"memory.csv", index=False)
    data.drop(columns="seed").groupby("model", sort=False).agg(["mean", "std"]).T.to_csv(out/"summary.csv")
    (out/"comparison.json").write_text(json.dumps(cfg, indent=2)+"\n")


if __name__ == "__main__":
    run(json.loads((BENCH/"comparison.json").read_text()))
