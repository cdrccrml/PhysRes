"""Paired NARMA10 size and readout controls. Run from the PhysRes root."""
import json

import numpy as np
import pandas as pd
from rcbench.tasks.narma import NarmaEvaluator
from sklearn.linear_model import Ridge

from .adapter import states
from .compare import BENCH, encode, paired_inputs

SIZES = (100, 1000)
MODELS = ("PhysRes", "ESN", "ESN+bias", "Delay")


def original_target(u, *, wrap=False):
    """Keep the example's startup slices. Only the historical run wraps inputs."""
    y = np.zeros(len(u))
    for t in range(1, len(u)):
        delayed = u[t-10] if t >= 10 or wrap else 0.
        y[t] = (.3*y[t-1] + .05*y[t-1]*np.sum(y[t-10:t])
                + 1.5*u[t-1]*delayed + .1)
    return y


def benchmark_input(seed, cfg):
    """Preserve the published task inputs and supply full delay-line history."""
    w = cfg["washout"]
    u, _ = paired_inputs(seed, w, cfg["samples"])
    history = np.random.default_rng([seed, 10]).uniform(0, .5, max(SIZES)-w)
    return np.concatenate([history, u])


def readouts(x, y, cut, skip, penalty, evaluator=None):
    """Use identical training rows, test rows and columns for both readouts."""
    if len(x) != len(y) or not 0 < cut <= cut + skip < len(y):
        raise ValueError("Expected aligned states and targets with a nonempty test segment")
    test = y[cut+skip:]
    if evaluator is None:
        ridge = Ridge(alpha=penalty).fit(x[:cut], y[:cut]).predict(x[cut+skip:])
    else:
        result = evaluator.run_evaluation(metric="RNMSE", train_ratio=cut/len(y),
                                          regression_alpha=penalty, num_features="all")
        np.testing.assert_array_equal(result["y_test"], test)
        np.testing.assert_array_equal(result["selected_features"], np.arange(x.shape[1]))
        ridge = result["y_pred"]
    weights = np.linalg.pinv(x[:cut], rcond=1e-15) @ y[:cut]
    predictions = {"Ridge": ridge, "Pseudoinverse": x[cut+skip:] @ weights}
    scores = {k: np.sqrt(np.mean((test-p)**2) / np.var(test)) for k, p in predictions.items()}
    if evaluator is not None:
        np.testing.assert_allclose(scores["Ridge"], result["accuracy"])
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("Nonfinite NARMA10 score")
    return scores


def run(cfg, out=BENCH / "run" / "narma10"):
    rows = []
    a, b, g, d = cfg["narma"]["10"]
    for seed in cfg["seeds"]:
        signal = benchmark_input(seed, cfg)
        w = max(SIZES)
        cut = int(cfg["samples"] * cfg["train_ratio"])
        # The original script draws Win from the same stream after drawing u.
        rng = np.random.RandomState(seed)
        u = .45 * .5 * (rng.uniform(-1, 1, 10000) + 1)
        win = rng.uniform(0, .5, (1, max(SIZES)))
        causal = original_target(u)
        historical = original_target(u, wrap=True)
        np.testing.assert_array_equal(causal[7000:], historical[7000:])
        target = None
        for n in SIZES:
            settings = dict(cfg, units=n)
            for name in MODELS:
                x = encode(name, signal, seed, settings)[w:]
                np.testing.assert_equal(x.shape, (cfg["samples"], n))
                ev = NarmaEvaluator(signal[w:], x, order=10, alpha=a, beta=b,
                                    gamma=g, delta=d)
                if target is None:
                    target = ev.targets["narma"].copy()
                np.testing.assert_array_equal(target, ev.targets["narma"])
                scores = readouts(x, target, cut, 0, cfg["ridge"], ev)
                rows.append(dict(seed=seed, protocol="RCbench", units=n, model=name, **scores))

                if name == "PhysRes":
                    x = states(u, N=n, Win=win[:, :n], **cfg["physres"])
                else:
                    x = encode(name, u, seed, settings)
                np.testing.assert_equal(x.shape, (len(u), n))
                scores = readouts(x, causal, 7000, 100, cfg["ridge"])
                rows.append(dict(seed=seed, protocol="No wrap", units=n, model=name, **scores))
                if name == "PhysRes":
                    scores = readouts(x, historical, 7000, 100, cfg["ridge"])
                    rows.append(dict(seed=seed, protocol="Historical", units=n, model=name, **scores))
            print("Completed seed", seed, "units", n, flush=True)
    data = pd.DataFrame(rows)
    summary = data.groupby(["protocol", "units", "model"], sort=False)[
        ["Ridge", "Pseudoinverse"]].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "scores.csv", index=False)
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    run(json.loads((BENCH / "comparison.json").read_text()))
