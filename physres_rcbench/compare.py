"""Paired, untuned comparison. Run from the PhysRes root."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from reservoirpy.nodes import Reservoir
from rcbench.tasks.narma import NarmaEvaluator
from rcbench.tasks.nlt import NltEvaluator
from rcbench.tasks.memorycapacity import MemoryCapacityEvaluator
from rcbench.tasks.ipc import IPCEvaluator
from .adapter import states

BENCH = Path("benchmarks")


def encode(name, u, seed, cfg):
    n = cfg["units"]
    if name == "PhysRes":
        return states(u, N=n, seed=seed, **cfg["physres"])
    if name in ("ESN", "ESN+bias"):
        bias = cfg["control_bias"] if name == "ESN+bias" else 0.0
        return Reservoir(units=n, seed=seed, bias=bias, **cfg["esn"]).run(u[:, None])
    if name != "Delay":
        raise ValueError(f"Unknown model {name}")
    # Current sample followed by n-1 causal lags.
    return np.lib.stride_tricks.sliding_window_view(np.pad(u, (n-1, 0)), n)[:, ::-1].copy()


def effective_rank(centered):
    """Exponential Shannon entropy of the normalized singular values."""
    singular = np.linalg.svd(centered, compute_uv=False)
    positive = singular[singular > 0]
    if not positive.size:
        return 0.0
    p = positive / positive.sum()
    return float(np.exp(-p @ np.log(p)))


def paired_inputs(seed, w, length):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, .5, w + length)
    u[w:w+2] = [0, .5]  # RCbench min/max fixed in training
    return u, rng.uniform(-1, 1, len(u))


def compare(cfg, out=BENCH / "run", *, sweep=False):
    out.mkdir(parents=True, exist_ok=True)
    w, length = cfg["washout"], cfg["samples"]
    opts = dict(train_ratio=cfg["train_ratio"], regression_alpha=cfg["ridge"],
                feature_selection_method="kbest", num_features="all")
    cut = int(length * opts["train_ratio"])
    if w < max(cfg["memory_delay"], cfg["ipc_delay"], cfg["units"]-1):
        raise ValueError("Increase washout to cover every delay and delay-line feature")
    if cut % 40 or (length-cut) % 40 or not 0 < cut < length:
        raise ValueError("Train and test must each contain whole 40-sample cycles")
    rows, traces = [], {}
    for seed in cfg["seeds"]:
        u, v = paired_inputs(seed, w, length)
        # Identical full periods in each partition, no zero crossings at samples.
        sine = np.sin(2*np.pi*((np.arange(len(u)) % 40)+.5)/40)
        targets = {}
        cases = [(name, cfg) for name in ("PhysRes", "ESN", "ESN+bias", "Delay")]
        if sweep:
            cases = [("PhysRes", dict(cfg, physres=dict(cfg["physres"], lamda=shift)))
                     for shift in cfg["lambda_sweep"]]
        for name, settings in cases:
            label = f"lambda_{settings['physres']['lamda']}" if sweep else name
            start = perf_counter()
            x, z, s = [encode(name, a, seed, settings) for a in (u, v, sine)]
            row = dict(seed=seed, model=name, state_seconds=perf_counter()-start)
            for mat in (x, z, s):
                assert mat.shape == (len(u), cfg["units"]) and np.isfinite(mat).all()
            train = z[w:w+cut]
            row["rank"] = np.linalg.matrix_rank(train-train.mean(axis=0))

            if sweep:
                row["lamda"] = settings["physres"]["lamda"]
                row["effective_rank"] = effective_rank(train-train.mean(axis=0))

            def record(task, result):
                y = result["y_test"]
                assert len(y) == length-cut
                np.testing.assert_array_equal(y, targets.setdefault(task, y))
                row[task] = result["accuracy"]
                if seed == cfg["seeds"][0]:
                    traces[task] = y
                    traces[task+"_"+label] = result["y_pred"]

            for order, coeffs in cfg["narma"].items():
                a, b, g, d = coeffs
                ev = NarmaEvaluator(u[w:], x[w:], order=int(order), alpha=a,
                                    beta=b, gamma=g, delta=d)
                record("NARMA"+order, ev.run_evaluation(metric="RNMSE", **opts))
            nlt = NltEvaluator(sine[w:], s[w:], np.arange(length))
            for task in ("square_wave", "double_frequency"):
                record(task, nlt.run_evaluation(task, metric="RNMSE", **opts))

            # Include prehistory so RCbench's delay trimming lands at w.
            m, k = cfg["memory_delay"], cfg["ipc_delay"]
            mc = MemoryCapacityEvaluator(v[w-m:], z[w-m:], max_delay=m)
            mem = mc.calculate_total_memory_capacity(**opts)
            row["MC"] = mem["total_memory_capacity"]
            for lag, result in mem["all_results"].items():
                np.testing.assert_array_equal(result["y_test"], v[w+cut-lag:len(v)-lag])
                row[f"lag{lag}"] = result["memory_capacity"]
            ipc = IPCEvaluator(v[w-k:], z[w-k:], max_delay=k, max_degree=cfg["ipc_degree"])
            info = ipc.calculate_total_capacity(**opts)
            assert len(info["all_results"]) == len(ipc.basis_functions)
            for key, result in info["all_results"].items():
                np.testing.assert_array_equal(result["y_test"], targets.setdefault(key, result["y_test"]))
            row["IPC"] = info["total_capacity"]
            for degree, value in info["capacity_by_degree"].items():
                row[f"degree{degree}"] = value
            row["seconds"] = perf_counter()-start
            rows.append(row)
            print(seed, label, "MC", row["MC"], flush=True)
    data = pd.DataFrame(rows)
    assert np.isfinite(data.drop(columns="model")).all().all()
    np.testing.assert_allclose(data.MC, data.filter(regex="^lag").sum(axis=1))
    np.testing.assert_allclose(data.IPC, data.filter(regex="^degree").sum(axis=1))
    (out/"comparison.json").write_text(json.dumps(cfg, indent=2) + "\n")
    data.to_csv(out/"scores.csv", index=False)
    pd.DataFrame(traces).to_csv(out/"predictions.csv", index=False)
    groups = data.drop(columns=["seed", "model"]).groupby("lamda") if sweep else data.drop(columns="seed").groupby("model")
    groups.agg(["mean","std"]).T.to_csv(out/"summary.csv")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-sweep", action="store_true", help="vary only the PhysRes shift")
    args = parser.parse_args()
    out = BENCH / "run"
    compare(json.loads((BENCH/"comparison.json").read_text()),
            out / "lambda" if args.lambda_sweep else out, sweep=args.lambda_sweep)
