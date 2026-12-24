# Comparing PhysRes with ReservoirPy through RCbench

Run from the PhysRes source root using a fresh Python 3.9 environment.
Use this fork for the benchmark scripts. The reference runs used Python
3.9.25 and the original PhysRes model from commit
`15018e9af17d3b7f4953edb169cc82760a2e8831`.
Keep RCbench in a separate checkout.

```sh
python -m pip install -r benchmarks/requirements.txt
git clone https://github.com/nanotechdave/RCbench.git ../RCbench-reference
git -C ../RCbench-reference checkout fc2046d395c0a0b6e5687c25a8c25f304391b810
export PYTHONPATH="../RCbench-reference:."
export MPLBACKEND=Agg VECLIB_MAXIMUM_THREADS=1
python -B -m unittest discover -s tests
python -B -m physres_rcbench.compare
python -B -m physres_rcbench.plot
```

RCbench 1.0.10 (MIT) stays external. The comparison overwrites scores.csv,
summary.csv and predictions.csv in `benchmarks/run/`. Plotting uses those saved data to generate PNG
and PDF files there. The [reference scores](../benchmarks/reference/scores.csv)
and [summary](../benchmarks/reference/summary.csv) stay unchanged.
All 12 tests passed. For the separate 100- and 1,000-feature comparison,
see [NARMA10 size and readout](#narma10-size-and-readout).

## Protocol

Edit benchmarks/comparison.json for settings. Add new reservoirs in encode()
and the model loop in physres_rcbench/compare.py. Return a finite matrix of
one row per input sample, including initial states. Keep inputs intact and leave
all targets, splitting, readout fitting and scoring to RCbench. Each source
sequence gets a fresh reservoir. Carry state across its chronological split.
PhysRes retains its original initial row, minmax operation and seeded uniform
projection. Adapter parity is exact with matched weights.

Use 100 features for a compact comparison (published NARMA10 uses 1000).
PhysRes uses x0=.1, lamda=alpha=tau=1. ReservoirPy uses the RCbench example's
leak .3, spectral radius .9 and scaling .1. A separate exploratory control
adds fixed bias .1 after observing the initial results. The delay line contains
the current input and 99 past samples. Seeds 42–46 pair inputs across models.
Wash out 100 samples, train on 2800 and test on 1200. Ridge penalty 1e-6,
intercept and all columns for every task. No tuning. Feature scales can
change effective regularization. sklearn warned in feature scoring for
near-constant columns. All features were retained and scores were finite.

* NARMA uses RCbench's native recurrence, with (alpha,beta,gamma,delta) in
  the JSON file. Order 20 uses beta=.01. Independent uniform [0,.5] draws
  with the first two post-washout training samples fixed at both endpoints
  prevent full-series rescaling from depending on test values. Targets restart
  after washout. These scores differ in protocol from the original example.
* NLT uses a deterministic sine with 40 samples per period, half-sample phase
  offset, and whole cycles in both sets. Targets are a square wave and scaled
  squared sine. This measures repeat-cycle fit. Error is RMSE divided by
  test target population SD (RCbench RNMSE).
* Memory and IPC share uniform [-1,1] draws. Preserve prehistory to align
  RCbench delay trimming. Sum test squared correlations over lags 1–30 for MC.
  IPC uses 45 Legendre targets over lags 1–5, degrees 1–3, including two-lag
  products of total degree at most three. No three-lag terms. No bias
  subtraction, so unrelated targets can contribute about 1/1199 each.
  Centered training matrix numerical rank averaged 98.8 for PhysRes and 100
  for the others using NumPy's default tolerance. Rank depends on precision.
* Test targets were checked across models, MC targets against actual lags,
  and delay-line MC against 30. Capacity sums were checked independently.

## Results

Mean ± sample SD over five seeds. Down arrows denote smaller errors.
| Metric | PhysRes | ESN | ESN + bias | Delay |
|---|---:|---:|---:|---:|
| NARMA2 ↓ | 0.1036 ± 0.0181 | 0.4121 ± 0.0095 | 0.3031 ± 0.0199 | 0.4066 ± 0.0111 |
| NARMA10 ↓ | 0.4268 ± 0.0533 | 0.5476 ± 0.0219 | 0.5509 ± 0.0221 | 0.3741 ± 0.0134 |
| NARMA20 ↓ | 0.7705 ± 0.0135 | 0.6656 ± 0.0122 | 0.6702 ± 0.0108 | 0.3878 ± 0.0112 |
| square_wave ↓ | 0.0850 ± 0.0350 | 0.3106 ± 0.0018 | 0.3116 ± 0.0037 | 0.4333 ± 0.0000 |
| double_frequency ↓ | 0.0075 ± 0.0020 | 1.0000 ± 0.0000 | 0.0017 ± 0.0006 | 1.0000 ± 0.0000 |
| MC  | 11.6363 ± 0.7663 | 7.5483 ± 0.5491 | 7.2454 ± 0.4173 | 30.0000 ± 0.0000 |
| IPC  | 25.8497 ± 1.1600 | 3.4523 ± 0.2474 | 5.9497 ± 0.5705 | 5.0356 ± 0.0089 |
| degree1  | 4.9500 ± 0.0284 | 2.8620 ± 0.1574 | 2.7790 ± 0.1443 | 5.0000 ± 0.0000 |
| degree2  | 12.7243 ± 0.5502 | 0.0218 ± 0.0157 | 2.8771 ± 0.4259 | 0.0141 ± 0.0042 |
| degree3  | 8.1754 ± 0.6284 | 0.5685 ± 0.1499 | 0.2936 ± 0.0762 | 0.0215 ± 0.0060 |
| state_seconds  | 0.1030 ± 0.0084 | 0.0958 ± 0.0322 | 0.0943 ± 0.0317 | 0.0010 ± 0.0001 |
| seconds  | 0.3105 ± 0.0089 | 0.3287 ± 0.0435 | 0.3381 ± 0.0445 | 0.2178 ± 0.0124 |

![Paired results](../benchmarks/reference/comparison.png)

Bands and bars show one sample SD. The trace uses seed 42. State time includes
initialization and all three sequences. Total seconds include evaluation and checks.
The small timing differences between reservoirs are inconclusive.

PhysRes had higher summed memory than either ESN. At lag 10 its squared
correlation was .815 versus .244 for the unbiased ESN. At lag 20 it fell to
.00037 versus .160. That pattern is consistent with the reversal between
NARMA10 and NARMA20. The delay line won both longer tasks. PhysRes led on
NARMA2 and short-lag nonlinear IPC. Bias broke the ESN's odd symmetry and
substantially improved frequency doubling, beating PhysRes. The biased run
is exploratory. No configuration was chosen for deployment.

These results concern synthetic inputs. They do not establish superiority
on IROS coordinate reconstruction or isolate hysteresis as the cause.

## NARMA10 size and readout

After the setup above, run the [paired controls](../physres_rcbench/narma10.py)
from the source root. The first command reproduces the unmodified example.
The second writes new scores and summaries under `benchmarks/run/narma10/`.

```sh
python -B -m examples.NARMA10
python -B -m physres_rcbench.narma10
```

[README tables](../README.md#narma10-size-and-readout) ·
[Reference scores](../benchmarks/reference/narma10/scores.csv) ·
[Reference summary](../benchmarks/reference/narma10/summary.csv)

### Paired comparisons

For each seed (42–46), run PhysRes, ReservoirPy ESN, ESN with bias 0.1
and a delay line at both sizes. N counts state columns, including the
current sample for the delay line. Equal column counts do not guarantee
equal rank or computation. Use the model settings in
[comparison.json](../benchmarks/comparison.json) and carry state across
each split. The [adapter](../physres_rcbench/adapter.py) calls the original
`PhysRes.Run` with λ = α = τ = 1 and x0 = 0.1. For seed 42, all 10 million
state entries and the continuous test predictions matched the original
example exactly with the same inputs, weights and readout.

Both readouts fit only training rows and retain every column. Ridge uses
an intercept and penalty 10⁻⁶. The original readout uses
`np.linalg.pinv(X_train, rcond=1e-15) @ y_train` without an added intercept.
Changing readout changes both regularization and intercept handling.
NRMSE is test RMSE divided by the population standard deviation of the
scored targets. Each summary reports the mean and sample SD of five
per-seed errors. The same seeds recur across settings.

### How the targets differ

Both recurrences use coefficients (0.3, 0.05, 1.5, 0.1). For the same
output index `t`, their input products and ten-term sums differ.

| Target | Input product | Sum of prior outputs |
|---|---|---|
| [Original](../examples/NARMA10.py#L39-L40) and no-wrap control | `u[t-1] * u[t-10]` | `sum(y[t-10:t])` |
| [RCbench](https://github.com/nanotechdave/RCbench/blob/fc2046d395c0a0b6e5687c25a8c25f304391b810/rcbench/tasks/narma.py#L60-L68) | `u[t-1] * u[t-11]` | `sum(y[t-11:t-1])` |

- **RCbench.** Prepend 900 independent uniform [0, 0.5] draws from
  `default_rng([seed, 10])` to the main comparison's 4,100 inputs. Discard
  the first 1,000 states for all models. This fills the delay line before
  fitting and preserves the same 4,000 task inputs, scaling bounds and
  2,800/1,200 split. RCbench initializes the first nine targets from the
  inputs, leaves the next two zero and starts the recurrence at index 11.
  Its evaluator fits Ridge and scores the test segment. The pseudoinverse
  comparison reuses its targets and split.
- **No wrap.** As in the continuous example, draw 10,000 inputs over
  [0, 0.45] and then the PhysRes projection using the same seeded
  RandomState. The smaller projection uses the first 100 weights.
  Keep the original startup sums, which are empty for t = 1 through 9.
  Set the unavailable delayed input to zero at those steps. Start all
  models at the beginning of the sequence, with zero padding for missing
  delay-line history. Fit on rows 0–6,999 and score rows 7,100–9,999.
- **Historical.** For PhysRes only, restore Python's negative indexing
  in the first nine target updates. This exposes the training targets to
  the final nine test inputs. Use these scores only for reproduction.
  Across all five seeds the historical and no-wrap test targets were
  identical. Their training targets differed.

At 1,000 features, the RCbench ESN training matrices had singular-value
ratios (largest to smallest) of roughly 5 × 10¹¹ to 5 × 10¹². A separate
least-squares check with SciPy's `gelsd` at the same cutoff also gave
NRMSE above 1 for both ESNs on all five seeds. The last digits can vary
across solvers. Read the results as comparisons of these specific
configurations. The two target protocols change several factors at once,
so their score difference cannot isolate the effect of lag indexing.

## PhysRes shift sweep

Run from the source root after the setup above.

```sh
python -B -m physres_rcbench.compare --lambda-sweep
python -B -m physres_rcbench.plot_lambda
```

The seven values in `lambda_sweep` override only `physres.lamda`. Reuse
the input sequences and input weights within each seed. Keep N = 100,
α = τ = 1 and x0 = 0.1. In the original model λ = 0 retains recurrence
and removes the coordinate shift. Positive λ pads the first λ state
coordinates with zeros and discards the same number of trailing activations.
This changes the number of active features as well as their ordering.

The run took 12.43 seconds including imports. Outputs in `benchmarks/run/lambda/`
include the config, per-seed scores, summary, first-seed predictions, PNG
and PDF. All 35 runs yielded finite metrics despite the feature-scoring
warning discussed above. All shared scores at λ = 1 exactly matched the
original PhysRes reference across five seeds, excluding timing.

![Linear memory by delay, effective rank, IPC and NARMA](../benchmarks/reference/lambda/sweep.png)

The heatmap shows mean squared correlations. Error bars show one sample
SD across seeds, with the IPC bars showing uncertainty on the total.
The λ positions are categorical. Bold marks the best observed mean per
scored column. Ranks describe the state matrix and have no preferred direction.

| λ | Memory ↑ | IPC ↑ | NARMA2 ↓ | NARMA10 ↓ | NARMA20 ↓ |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.064 ± 0.087 | 0.060 ± 0.048 | 0.642 ± 0.017 | 0.802 ± 0.014 | 0.858 ± 0.007 |
| 1 | **11.636 ± 0.766** | 25.850 ± 1.160 | **0.104 ± 0.018** | **0.427 ± 0.053** | 0.771 ± 0.014 |
| 2 | 11.550 ± 0.214 | 27.005 ± 0.547 | 0.107 ± 0.015 | 0.455 ± 0.038 | 0.769 ± 0.015 |
| 5 | 10.310 ± 0.370 | 28.008 ± 0.257 | 0.118 ± 0.013 | 0.506 ± 0.016 | 0.768 ± 0.013 |
| 10 | 7.562 ± 0.032 | **28.495 ± 0.324** | 0.132 ± 0.015 | 0.802 ± 0.013 | 0.767 ± 0.013 |
| 20 | 3.156 ± 0.102 | 14.715 ± 0.531 | 0.236 ± 0.010 | 0.812 ± 0.010 | **0.765 ± 0.012** |
| 50 | 0.025 ± 0.007 | 0.125 ± 0.019 | 0.985 ± 0.007 | 0.998 ± 0.011 | 0.988 ± 0.004 |

| λ | Degree 1 ↑ | Degree 2 ↑ | Degree 3 ↑ | Numerical rank | Effective rank |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.033 ± 0.047 | 0.012 ± 0.005 | 0.016 ± 0.007 | 99.400 ± 0.548 | 9.212 ± 0.634 |
| 1 | 4.950 ± 0.028 | 12.724 ± 0.550 | 8.175 ± 0.628 | 98.800 ± 0.447 | 8.788 ± 0.247 |
| 2 | **4.956 ± 0.010** | **13.236 ± 0.194** | 8.813 ± 0.513 | 98.000 ± 0.000 | 7.949 ± 0.171 |
| 5 | 4.946 ± 0.013 | 13.166 ± 0.166 | 9.896 ± 0.233 | 95.000 ± 0.000 | 8.289 ± 0.110 |
| 10 | 4.922 ± 0.013 | 12.688 ± 0.184 | **10.885 ± 0.245** | 88.400 ± 0.548 | 8.425 ± 0.165 |
| 20 | 3.136 ± 0.101 | 5.589 ± 0.085 | 5.990 ± 0.377 | 69.000 ± 0.000 | 6.350 ± 0.092 |
| 50 | 0.005 ± 0.003 | 0.097 ± 0.018 | 0.023 ± 0.007 | 11.000 ± 0.000 | 1.977 ± 0.006 |

For both ranks, center the 2,800 training rows from the uniform memory
input by column. Numerical rank uses NumPy's default SVD threshold.
Effective rank is exp(−Σ pᵢ log pᵢ), with pᵢ equal to each positive singular
value divided by the sum of singular values. An all-zero matrix scores zero.

* **Shift versus no shift.** At λ = 1, all five seeds improved over λ = 0
  on total linear memory, IPC and NARMA10. The unshifted model had a higher
  mean effective rank despite little linearly recoverable delayed input.
  State diversity alone did not predict memory in this experiment.
* **Small shifts.** λ = 1 beat λ = 2 on total memory in three of five
  paired runs. At lag 10, λ = 2 reached 0.885 compared with 0.815 for λ = 1.
  The largest sample mean for total memory does not imply a unique optimum.
* **Short-delay computation.** λ = 10 had the highest mean IPC. Its
  degree-three component increased from 8.175 at λ = 1 to 10.885.
  IPC covers lags 1–5 here. At λ = 10, correlation squared dropped from
  about 0.79 at lag 8 to below 0.001 at lag 9. This explains why a high
  short-delay score can coexist with weak recall at lag 10.
* **Long delays.** All shifts scored below 0.002 on mean squared
  correlation at delay 20. The small NARMA20 error difference between
  λ = 1 and 20 provides little evidence of improved long-delay recall.
  At λ = 50 total memory was close to the rough chance sum of 30/1199.

These exploratory test scores did not determine the main comparison's
parameters. Follow-up work should use new seeds, matched validation budgets
and a separate control for the number of active coordinates. The sweep
does not isolate a unique physical mechanism.

[Full summary](../benchmarks/reference/lambda/summary.csv) ·
[Individual runs](../benchmarks/reference/lambda/scores.csv)

## Nonlinear memory and rank

From the same checkout and environment, run

```sh
python -B -m physres_rcbench.extended
python -B -m physres_rcbench.plot_extended
```

Both commands use `benchmarks/run/extended/` for generated files. The
reference run took 41.09 s before plotting. All ten configurations used
the same five seeds (42–46), giving 50 paired model/seed runs. The original
PhysRes settings remain unchanged. We used RCbench's NonlinearMemoryEvaluator,
KernelRankEvaluator and GeneralizationRankEvaluator. No parameters were tuned.

![Nonlinear memory maps and endpoint ranks](../benchmarks/reference/extended/extended.png)

The maps show means across seeds. Error bars and ± values show sample SD.
The rank plots compare the original states with a common offset removed.

### Delayed sine targets

For each delay d from 1 to 15, RCbench predicts sin(ν u[t−d]). Use the
same uniform [−1, 1] signal as the earlier memory and IPC runs, 100 washout
samples, 2,800 training samples and 1,200 test samples. Include 15 samples of
prehistory before RCbench trims its input. Keep all features and use ridge
penalty 1e−6. For each test set, capacity is max(0, 1 − MSE / target variance).
The mean is an equal-weight average of 75 cells per seed. This score differs
from the sum of squared correlations used for linear memory. We checked every
test target against the original input. All 3,750 cells were finite, including
those with zero capacity. The saved NMSE distinguishes errors above the cutoff.

| Model | Mean ↑ | ν = 0.1 ↑ | ν = 0.3 ↑ | ν = 1 ↑ | ν = 3 ↑ | ν = 10 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| PhysRes λ=0 | 0.0002 ± 0.0004 | 0.0001 ± 0.0002 | 0.0001 ± 0.0003 | 0.0007 ± 0.0016 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| PhysRes λ=1 | 0.5772 ± 0.0407 | 0.7693 ± 0.0530 | 0.7693 ± 0.0531 | 0.7686 ± 0.0535 | 0.5717 ± 0.0470 | 0.0070 ± 0.0071 |
| PhysRes λ=2 | 0.5794 ± 0.0093 | 0.7674 ± 0.0133 | 0.7676 ± 0.0133 | 0.7682 ± 0.0132 | 0.5870 ± 0.0115 | 0.0068 ± 0.0063 |
| PhysRes λ=5 | 0.5227 ± 0.0176 | 0.6854 ± 0.0246 | 0.6856 ± 0.0245 | 0.6868 ± 0.0242 | 0.5501 ± 0.0179 | 0.0057 ± 0.0036 |
| PhysRes λ=10 | 0.3895 ± 0.0015 | 0.5029 ± 0.0016 | 0.5031 ± 0.0016 | 0.5047 ± 0.0017 | 0.4293 ± 0.0055 | 0.0076 ± 0.0044 |
| PhysRes λ=20 | 0.1668 ± 0.0060 | 0.2085 ± 0.0069 | 0.2086 ± 0.0069 | 0.2092 ± 0.0070 | 0.1925 ± 0.0076 | 0.0152 ± 0.0020 |
| PhysRes λ=50 | 0.0002 ± 0.0002 | 0.0002 ± 0.0002 | 0.0002 ± 0.0002 | 0.0002 ± 0.0003 | 0.0003 ± 0.0002 | 0.0001 ± 0.0001 |
| ESN | 0.2601 ± 0.0171 | 0.3536 ± 0.0232 | 0.3536 ± 0.0232 | 0.3525 ± 0.0234 | 0.2360 ± 0.0169 | 0.0048 ± 0.0029 |
| ESN+bias | 0.2506 ± 0.0140 | 0.3417 ± 0.0188 | 0.3416 ± 0.0189 | 0.3406 ± 0.0191 | 0.2268 ± 0.0151 | 0.0025 ± 0.0016 |
| Delay | 0.7355 ± 0.0024 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9978 ± 0.0001 | 0.6709 ± 0.0150 | 0.0089 ± 0.0102 |

The delay line led on the mean. Three of five strengths are close to
linear on this input range. At ν = 3 and delay 1, PhysRes λ = 1 reached
0.905 versus 0.671 for the delay line. By delay 15 the scores were 0.038
and 0.671. At ν = 10 all mean capacities were below 0.016. The difference
between λ = 1 and 2 on the whole grid was small relative to seed variability.
The shift with the largest short-lag IPC (λ = 10) did less well across this
longer range of delays. The two tests emphasize different computations.

### Endpoint ranks

For each seed, use NumPy default_rng([seed, 1]) and generate 128 independent
120-sample uniform [−1, 1] sequences, then one new prototype. Make 128
versions of the prototype by adding independent Gaussian noise to every
sample, with SD 0.01/√3 (1% of the input distribution SD), without clipping.
Each model receives the same streams. Reset between streams, reuse weights
within each model and seed, and take only the final state of each stream.
No readout, training split or input column enters the rank tests.

Kernel rank (KR) uses the 128 distinct endpoint rows X and RCbench's linear
kernel XᵀX. Generalization rank (GR) uses the 128 perturbed endpoint columns
directly. To apply a common relative state singular-value cutoff t = 0.001,
use t² for the Gram matrix and t for GR. Both count values strictly above
that fraction of the respective largest singular value. This definition
differs from both training-state ranks in the shift sweep.

| Model | KR ↑ | GR ↓ | KR after centering | GR after centering |
|---|---:|---:|---:|---:|
| PhysRes λ=0 | 24.20 ± 2.28 | 3.00 ± 1.22 | 34.20 ± 2.49 | 4.40 ± 1.95 |
| PhysRes λ=1 | 14.20 ± 1.30 | 1.20 ± 0.45 | 50.00 ± 1.58 | 4.60 ± 0.55 |
| PhysRes λ=2 | 12.60 ± 0.55 | 1.00 ± 0.00 | 42.20 ± 2.86 | 4.60 ± 0.89 |
| PhysRes λ=5 | 12.40 ± 0.55 | 1.00 ± 0.00 | 41.60 ± 2.41 | 4.40 ± 0.55 |
| PhysRes λ=10 | 12.20 ± 0.45 | 1.00 ± 0.00 | 38.20 ± 0.84 | 4.40 ± 0.55 |
| PhysRes λ=20 | 8.40 ± 0.55 | 1.20 ± 0.45 | 21.60 ± 1.14 | 4.00 ± 0.71 |
| PhysRes λ=50 | 3.00 ± 0.00 | 1.20 ± 0.45 | 4.00 ± 0.00 | 2.00 ± 0.00 |
| ESN | 11.40 ± 1.14 | 4.20 ± 1.10 | 11.40 ± 1.14 | 4.20 ± 1.10 |
| ESN+bias | 7.00 ± 0.71 | 1.00 ± 0.00 | 15.80 ± 1.92 | 4.00 ± 0.71 |
| Delay | 100.00 ± 0.00 | 40.00 ± 2.24 | 100.00 ± 0.00 | 39.40 ± 2.51 |

Higher KR means more dimensions separate distinct streams. Lower GR means
fewer dimensions vary across noisy repeats, which can also occur if a
reservoir ignores its inputs. Neither measures classification accuracy.

For the sensitivity check subtract the mean distinct endpoint vector from
both sets. PhysRes λ = 1 changed from KR 14.2 to 50.0 and GR 1.2 to 4.6.
The unbiased ESN changed little. The apparent GR advantage of PhysRes over
that ESN disappears after centering. Raw scores alone cannot establish better
noise robustness. At λ = 0 the raw KR was 24.2 despite almost zero delayed
sine capacity. Distinct final states need not encode useful past inputs.

We also repeated both rank calculations on raw states at t = 0.0001
(`loose`) and t = 0.01 (`strict`). For λ = 1, mean KR ranged from 5.0 to
47.8 and mean GR from 1.0 to 4.6. The single noise level and one prototype
per seed limit generalization. Follow-up tests should vary both.

[All grid cells](../benchmarks/reference/extended/memory.csv) ·
[Per-seed scores and timing](../benchmarks/reference/extended/scores.csv) ·
[Summary with threshold sensitivity](../benchmarks/reference/extended/summary.csv)
