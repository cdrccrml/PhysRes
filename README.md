# PhysRes

PhysRes is a Python implementation of the **physical hysteretic reservoir** for studying
how a nonlinear system can retain information about past inputs. It implements
the model introduced by Caremel, Kawahara and Nakajima in
[*Hysteretic reservoir* (2024)](https://doi.org/10.1103/PhysRevApplied.22.064045).
The examples cover nonlinear time-series prediction (NARMA10) and handwritten
digit classification (MNIST).

In **reservoir computing (RC)**, a fixed dynamical system transforms an input
sequence into states. A trained readout maps those states to predictions.
**Physical reservoir computing (PRC)** uses the dynamics of a physical system
for this transformation. PhysRes simulates a history-dependent response in
software. You can run the examples without experimental hardware.

This fork adds reproducible RCbench comparisons to the [original KawaharaLab implementation](https://github.com/KawaharaLab/PhysRes).

[Guide to RC, physical reservoirs and echo state networks](docs/reservoir-computing.md)
· [Model source](prc/model.py) · [Citation](CITATION.cff)

## Install and run

Use a Python environment with pip. Run the example from the repository root
so Python can import both `prc` and `scripts`.

```sh
git clone https://github.com/cdrccrml/PhysRes.git
cd PhysRes
python -m pip install -r requirements.txt
```

### Recall the previous input

This example trains a linear readout to recover the preceding sample of a
random signal. The fixed seed determines both the inputs and the projection
weights. The first 300 rows train the readout and the final 100 test it.

```python
import numpy as np
from prc.model import PhysRes

rng = np.random.default_rng(42)
u = rng.uniform(-1, 1, (400, 1))
target = np.r_[0.0, u[:-1, 0]]  # No previous sample at row zero.
model = PhysRes(u, N=32, x0=0.1, lamda=1, alpha=1, tau=1,
                Win=rng.uniform(0, 0.5, (1, 32)))
states = model.Run(verbose=False)
actual, predicted, split = model.TrainTest(0.75, target)
print(states.shape, split, predicted.shape)
print(f"Test RMSE = {np.sqrt(np.mean((actual - predicted)**2)):.4f}")
```

With Python 3.9.25 and NumPy 2.0.1 this printed `(400, 32) 300 (100,)`
and `Test RMSE = 0.0553`. The reservoir runs once across the split.
Only the training rows enter the readout fit.

### Original experiments

From the repository root, run the [NARMA10 example](examples/NARMA10.py)
with `python -m examples.NARMA10`. It reports normalized root mean squared
error for a nonlinear autoregressive moving average task.

The [MNIST example](examples/MNIST.py) expects its working directory to be
`examples/`. Extract the bundled CSV files first. The full run uses 10,000
units and requires substantial memory for the state matrix and pseudoinverse.

```sh
python -m zipfile -e data/MNIST-dataset.zip data/MNIST-dataset
(cd examples && PYTHONPATH=.. python MNIST.py)
```

## Model and scope

`Run()` returns one row per input sample and one column per reservoir unit.
With the default initialization path, the first `tau` rows contain `x0`.
Subsequent rows combine the input projection with the state `tau` samples
earlier. The default `minmax` mode rescales this vector to [−1, 1] before
the sigmoid. `alpha` controls its slope. The API spells the coordinate shift
λ as `lamda`. It shifts activations toward higher indices and fills the
leading positions with zeros. The shift and the time delay are separate.

`TrainTest()` fits a linear readout using the Moore–Penrose pseudoinverse,
$W_{out}=X_{train}^{+}Y_{train}$, then predicts $X_{test}W_{out}$.
Use `Train()` and `Test()` for separate sequences with shared input weights.

The repository provides numerical experiments. Hardware acquisition and
closed-loop actuator control are separate research directions. For related
work, see [Echo State Network for Soft Actuator Control](https://doi.org/10.20965/jrm.2022.p0413)
and [Cedric Caremel’s research page](https://cdrccrml.github.io/#paper-hysteretic-reservoir).

## Citation

If you use PhysRes, please cite the [original article](https://doi.org/10.1103/PhysRevApplied.22.064045).

```bibtex
@article{PhysRevApplied.22.064045,
  title = {Hysteretic reservoir},
  author = {Caremel, Cedric and Kawahara, Yoshihiro and Nakajima, Kohei},
  journal = {Phys. Rev. Appl.},
  volume = {22},
  issue = {6},
  pages = {064045},
  numpages = {15},
  year = {2024},
  month = {Dec},
  publisher = {American Physical Society},
  doi = {10.1103/PhysRevApplied.22.064045},
  url = {https://doi.org/10.1103/PhysRevApplied.22.064045}
}
```

## Guideline

yapf (Google style) was used for code formatting. If you want to contribute:

>pip3 install yapf --upgrade

Then, make sure you are at top level of the repo and run

>bash ./scripts/format.sh

## Test results

### Original examples

The following checks used Python 3.9.25 and NumPy 2.0.1. The original
NARMA10 script uses seed 42, 1,000 units and a 70/30 split. It skips the
first 100 samples of each scored segment. Its two runs use different input
weights, so their difference cannot be attributed to the reset alone.

| Example | Evaluation | Result |
|---|---|---:|
| Previous-input recall | 100 held-out samples | RMSE 0.0553 |
| NARMA10, continuous state | Test | NRMSE 0.070794 |
| NARMA10, separate sequences | Training | NRMSE 0.054257 |
| NARMA10, separate sequences | Test | NRMSE 0.061596 |
| MNIST, subset only | First 200 training and 100 test images | 64/100 correct |

For the first nine target updates, the original NARMA10 script reads inputs
from the test period through negative indexing. The scores above reproduce
that script. The [NARMA10 controls](#narma10-size-and-readout) below include
a comparison that removes this dependence.

The MNIST subset checked that the script runs. Full-dataset accuracy was
not evaluated in this run.

### Automated checks

**12 of 12 tests passed.** After [installing the benchmark dependencies](docs/EVALUATION.md),
run `python -B -m unittest discover -s tests -v` from the repository root.

<details>
<summary>Individual test results</summary>

| Test | What it checks | Result |
|---|---|---|
| `test_reset_and_washout` | Exact agreement with the original states in both normalization modes | Pass |
| `test_native_narma2` | Native RCbench evaluation on 600 test samples | Pass (NRMSE 0.138803) |
| `test_delay_line_has_no_future_inputs` | Causal input history | Pass |
| `test_effective_rank` | Identity, constant and zero matrices | Pass |
| `test_paired_run` | Four models, delay-line capacity and NARMA10 scores recomputed from predictions | Pass |
| `test_shift_sweep` | Three shifts, rank bounds and separate predictions | Pass |
| `test_fixed_weights_and_resets` | Repeated sequences give identical endpoints | Pass |
| `test_nonlinear_targets_and_capacity` | Delayed targets and capacity computed from NMSE | Pass |
| `test_thresholds_and_identical_replicates` | Matched rank thresholds and identical noisy-stream controls with noise set to zero | Pass |
| `test_target_history` | Historical indexing and independence of training targets from later inputs in the control | Pass |
| `test_paired_history` | Shared task inputs, full delay lines and RCbench training targets with the test suffix removed | Pass |
| `test_readout_split` | Both readouts against independent solvers with the same scoring window | Pass |

The NARMA2 check uses a single seed and 1,000 units. The main comparison
uses five seeds and 100 units. Scikit-learn emitted a warning while scoring
near-constant features. All features were retained and reported scores were finite.

[Test sources](tests) · [Experimental protocol](docs/EVALUATION.md)

</details>

## Optional RCbench evaluation

We compared PhysRes with two ReservoirPy echo state networks (ESNs) and a
delay line on synthetic inputs. In the main comparison each model used
100 features, the same input sequences and the same RCbench ridge readout.
After 100 washout samples, we used 2,800 samples for training and the
next 1,200 for testing.

Values are **mean ± sample standard deviation** across five paired seeds.

Bold values mark the best mean in each row across all four models, including
the delay line. Highlighting does not imply statistical significance.

These runs used fixed settings. The ESN with a bias of 0.1 was an exploratory
control. The [evaluation guide](docs/EVALUATION.md) includes installation
instructions and the full protocol. The original examples need no additional
dependencies.

### Prediction and nonlinear transformation

**↓ Lower is better.** A smaller normalized root mean squared error (NRMSE)
means predictions are closer to the target. The RCbench
NARMA10 protocol differs from the original 1,000-node PhysRes example.
The [size and readout comparison](#narma10-size-and-readout) examines this difference.

| Task | PhysRes | ESN | ESN + bias | Delay line |
|---|---:|---:|---:|---:|
| NARMA2 ↓ | **0.1036 ± 0.0181** | 0.4121 ± 0.0095 | 0.3031 ± 0.0199 | 0.4066 ± 0.0111 |
| NARMA10 ↓ | 0.4268 ± 0.0533 | 0.5476 ± 0.0219 | 0.5509 ± 0.0221 | **0.3741 ± 0.0134** |
| NARMA20 ↓ | 0.7705 ± 0.0135 | 0.6656 ± 0.0122 | 0.6702 ± 0.0108 | **0.3878 ± 0.0112** |
| Square wave ↓ | **0.0850 ± 0.0350** | 0.3106 ± 0.0018 | 0.3116 ± 0.0037 | 0.4333 ± 0.0000 |
| Frequency doubling ↓ | 0.0075 ± 0.0020 | 1.0000 ± 0.0000 | **0.0017 ± 0.0006** | 1.0000 ± 0.0000 |

### NARMA10 size and readout

**Test NRMSE ↓** (lower is better). We compared 100 and 1,000 features
(N) using the same inputs, split and readout for all four models in each
row. For each model, both readouts used the same states. Ridge fits an
intercept and penalizes the coefficients with a factor of 10⁻⁶. The
pseudoinverse uses the original PhysRes readout without an intercept.

**RCbench target.** We kept the 2,800 training and 1,200 test samples
from the main comparison and extended the warmup from 100 to 1,000
samples for every model to fill the longest delay line. This changes
some ESN scores slightly. The delay line had the lowest mean error at
100 features and PhysRes at 1,000 for both readouts.

| N | Readout | PhysRes | ESN | ESN + bias | Delay line |
|---:|---|---:|---:|---:|---:|
| 100 | Ridge | 0.4268 ± 0.0533 | 0.5474 ± 0.0215 | 0.5512 ± 0.0220 | **0.3741 ± 0.0134** |
| 100 | Pseudoinverse | 0.4055 ± 0.0439 | 0.4691 ± 0.0338 | 0.4766 ± 0.0389 | **0.4005 ± 0.0039** |
| 1,000 | Ridge | **0.2993 ± 0.1126** | 0.5215 ± 0.0223 | 0.5104 ± 0.0282 | 0.4869 ± 0.0504 |
| 1,000 | Pseudoinverse | **0.2145 ± 0.0231** | 3.9933 ± 0.5188 | 4.7607 ± 1.0638 | 0.4769 ± 0.0374 |

The 1,000-unit ESN state matrices were ill-conditioned. Both ESNs had
NRMSE above 1 with the pseudoinverse and below 1 with Ridge. These
results depend on the readout and numerical precision.

<details>
<summary>NARMA10 sensitivity to target initialization</summary>

**Restart** reproduces the RCbench comparison above. The reservoir runs
through 1,000 warmup samples before the target recurrence starts.
**Continuous** starts the recurrence with the reservoir and discards the
first 1,000 targets along with the warmup states. Both runs use the same
states, 2,800 training rows and 1,200 test rows. The training targets
differ at startup. The test targets were identical for all five seeds.

**Test NRMSE ↓** (lower is better). Values are mean ± sample SD over
seeds 42–46. Bold marks the lowest mean in each row.

| N | Readout | Target | PhysRes | ESN | ESN + bias | Delay line |
|---:|---|---|---:|---:|---:|---:|
| 100 | Ridge | Restart | 0.4268 ± 0.0533 | 0.5474 ± 0.0215 | 0.5512 ± 0.0220 | **0.3741 ± 0.0134** |
| 100 | Ridge | Continuous | 0.4260 ± 0.0525 | 0.5470 ± 0.0224 | 0.5508 ± 0.0227 | **0.3731 ± 0.0133** |
| 100 | Pseudoinverse | Restart | 0.4055 ± 0.0439 | 0.4691 ± 0.0338 | 0.4766 ± 0.0389 | **0.4005 ± 0.0039** |
| 100 | Pseudoinverse | Continuous | 0.4041 ± 0.0429 | 0.4635 ± 0.0297 | 0.4730 ± 0.0352 | **0.3994 ± 0.0050** |
| 1,000 | Ridge | Restart | **0.2993 ± 0.1126** | 0.5215 ± 0.0223 | 0.5104 ± 0.0282 | 0.4869 ± 0.0504 |
| 1,000 | Ridge | Continuous | **0.2951 ± 0.1136** | 0.5208 ± 0.0233 | 0.5095 ± 0.0284 | 0.4661 ± 0.0374 |
| 1,000 | Pseudoinverse | Restart | **0.2145 ± 0.0231** | 3.9933 ± 0.5188 | 4.7607 ± 1.0638 | 0.4769 ± 0.0374 |
| 1,000 | Pseudoinverse | Continuous | **0.1608 ± 0.0191** | 3.9035 ± 1.1937 | 4.0316 ± 1.0044 | 0.4617 ± 0.0341 |

At 1,000 units with the pseudoinverse, continuous initialization reduced
PhysRes mean NRMSE from 0.2145 to 0.1608. The lowest mean stayed with
the delay line at 100 features and PhysRes at 1,000 for both readouts.

</details>

**Original target with no input wraparound.** We kept the original
10,000-sample protocol and substituted zero for the nine unavailable
past inputs. We trained on the first 7,000 samples and scored the last
2,900. At 1,000 units with the pseudoinverse, PhysRes averaged 0.0697
here and 0.2145 on RCbench. The two protocols use different target
equations, input ranges and sample counts.

| N | Readout | PhysRes | ESN | ESN + bias | Delay line |
|---:|---|---:|---:|---:|---:|
| 100 | Ridge | 0.3797 ± 0.0272 | 0.5700 ± 0.0138 | 0.5754 ± 0.0140 | **0.3744 ± 0.0034** |
| 100 | Pseudoinverse | **0.3615 ± 0.0290** | 0.4858 ± 0.0118 | 0.4971 ± 0.0093 | 0.3775 ± 0.0053 |
| 1,000 | Ridge | **0.1893 ± 0.0864** | 0.5423 ± 0.0072 | 0.5393 ± 0.0087 | 0.4011 ± 0.0022 |
| 1,000 | Pseudoinverse | **0.0697 ± 0.0124** | 0.5195 ± 0.0202 | 0.5109 ± 0.0190 | 0.4044 ± 0.0022 |

<details>
<summary>Historical PhysRes reproduction and size controls</summary>

These runs retain the original input wraparound. With seed 42, 1,000 units
and the pseudoinverse, we reproduced the continuous example’s NRMSE of
0.070794. Removing the wraparound gave 0.070935. The table shows the mean
and sample SD across five seeds. Bold marks the lower error in each row.

| N | Ridge ↓ | Pseudoinverse ↓ |
|---:|---:|---:|
| 100 | 0.3797 ± 0.0264 | **0.3612 ± 0.0275** |
| 1,000 | 0.1891 ± 0.0861 | **0.0696 ± 0.0123** |

</details>

[Protocol and reproduction commands](docs/EVALUATION.md#narma10-size-and-readout)
· [Per-seed scores](benchmarks/reference/narma10/scores.csv)
· [Summary](benchmarks/reference/narma10/summary.csv)

### Linear memory capacity

**↑ Higher is better.** Total capacity sums squared correlations between
predicted and actual past inputs across delays 1–30.

| Metric | PhysRes | ESN | ESN + bias | Delay line |
|---|---:|---:|---:|---:|
| Total capacity ↑ | 11.6363 ± 0.7663 | 7.5483 ± 0.5491 | 7.2454 ± 0.4173 | **30.0000 ± 0.0000** |

<details>
<summary>Memory curves, prediction errors, IPC and a sample NARMA10 prediction</summary>

![Four-model comparison](benchmarks/reference/comparison.png)

</details>

### Information processing capacity (IPC)

**↑ Higher is better.** Larger IPC scores indicate more accurate reconstruction of the tested polynomial
targets. This comparison covers 45 targets over delays 1–5, including
products of terms from two different delays.

| Polynomial degree | PhysRes | ESN | ESN + bias | Delay line |
|---|---:|---:|---:|---:|
| 1 · Linear ↑ | 4.9500 ± 0.0284 | 2.8620 ± 0.1574 | 2.7790 ± 0.1443 | **5.0000 ± 0.0000** |
| 2 · Quadratic ↑ | **12.7243 ± 0.5502** | 0.0218 ± 0.0157 | 2.8771 ± 0.4259 | 0.0141 ± 0.0042 |
| 3 · Cubic ↑ | **8.1754 ± 0.6284** | 0.5685 ± 0.1499 | 0.2936 ± 0.0762 | 0.0215 ± 0.0060 |
| Total IPC ↑ | **25.8497 ± 1.1600** | 3.4523 ± 0.2474 | 5.9497 ± 0.5705 | 5.0356 ± 0.0089 |

PhysRes had the highest IPC and lowest NARMA2 error in these runs.
The delay line had the lowest NARMA10 and NARMA20 errors.

[Per-seed scores](benchmarks/reference/scores.csv) · [Full summary](benchmarks/reference/summary.csv) · [Comparison figure](benchmarks/reference/comparison.png)

### Nonlinear memory and rank

**↑ Higher capacity** means better reconstruction of a delayed sine
transformation. Each strength ν averages 15 delays. Mean capacity gives
equal weight to all five strengths, including nearly linear targets.

**↑ Higher kernel rank** indicates more distinct response dimensions.
**↓ Lower generalization rank** indicates fewer dimensions across noisy
repeats. A constant response can also yield low rank, so read both ranks together.

| Metric | PhysRes (λ = 1) | ESN | ESN + bias | Delay line |
|---|---:|---:|---:|---:|
| Mean capacity ↑ | 0.5772 ± 0.0407 | 0.2601 ± 0.0171 | 0.2506 ± 0.0140 | **0.7355 ± 0.0024** |
| Capacity at ν = 0.1 ↑ | 0.7693 ± 0.0530 | 0.3536 ± 0.0232 | 0.3417 ± 0.0188 | **1.0000 ± 0.0000** |
| Capacity at ν = 0.3 ↑ | 0.7693 ± 0.0531 | 0.3536 ± 0.0232 | 0.3416 ± 0.0189 | **1.0000 ± 0.0000** |
| Capacity at ν = 1 ↑ | 0.7686 ± 0.0535 | 0.3525 ± 0.0234 | 0.3406 ± 0.0191 | **0.9978 ± 0.0001** |
| Capacity at ν = 3 ↑ | 0.5717 ± 0.0470 | 0.2360 ± 0.0169 | 0.2268 ± 0.0151 | **0.6709 ± 0.0150** |
| Capacity at ν = 10 ↑ | 0.0070 ± 0.0071 | 0.0048 ± 0.0029 | 0.0025 ± 0.0016 | **0.0089 ± 0.0102** |
| Kernel rank ↑ | 14.20 ± 1.30 | 11.40 ± 1.14 | 7.00 ± 0.71 | **100.00 ± 0.00** |
| Generalization rank ↓ | 1.20 ± 0.45 | 4.20 ± 1.10 | **1.00 ± 0.00** | 40.00 ± 2.24 |

At ν = 3, PhysRes scored 0.905 at delay 1 and 0.038 at delay 15.
The delay line scored about 0.67 at both delays. Ranks depend on the
state offset and singular-value cutoff. The [full results](docs/EVALUATION.md#nonlinear-memory-and-rank)
include those checks and all seven shifts.

[Memory maps and rank comparisons](benchmarks/reference/extended/extended.png) ·
[Per-seed scores](benchmarks/reference/extended/scores.csv)

### How does the PhysRes shift affect memory?

The four-model comparison uses λ = 1. Here λ changes the number of state
coordinates shifted at each update. The memory test measures a separate
quantity, the delay in input samples. We varied only λ across the same
five seeds. Bold marks the best mean **per column** in this table.
Higher capacity (↑) and lower NRMSE (↓) are better.

| λ | Memory ↑ | IPC ↑ | NARMA2 ↓ | NARMA10 ↓ | NARMA20 ↓ |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.064 ± 0.087 | 0.060 ± 0.048 | 0.642 ± 0.017 | 0.802 ± 0.014 | 0.858 ± 0.007 |
| 1 | **11.636 ± 0.766** | 25.850 ± 1.160 | **0.104 ± 0.018** | **0.427 ± 0.053** | 0.771 ± 0.014 |
| 2 | 11.550 ± 0.214 | 27.005 ± 0.547 | 0.107 ± 0.015 | 0.455 ± 0.038 | 0.769 ± 0.015 |
| 5 | 10.310 ± 0.370 | 28.008 ± 0.257 | 0.118 ± 0.013 | 0.506 ± 0.016 | 0.768 ± 0.013 |
| 10 | 7.562 ± 0.032 | **28.495 ± 0.324** | 0.132 ± 0.015 | 0.802 ± 0.013 | 0.767 ± 0.013 |
| 20 | 3.156 ± 0.102 | 14.715 ± 0.531 | 0.236 ± 0.010 | 0.812 ± 0.010 | **0.765 ± 0.012** |
| 50 | 0.025 ± 0.007 | 0.125 ± 0.019 | 0.985 ± 0.007 | 0.998 ± 0.011 | 0.988 ± 0.004 |

λ = 1 and 2 had similar total memory. At λ = 10, IPC was highest on the
five tested delays, but the squared correlation at delay 10 fell from
0.815 (λ = 1) to 0.00027. These results describe the tested configurations.
We kept λ = 1 for the original comparison.

[Memory by delay and IPC figure](benchmarks/reference/lambda/sweep.png) ·
[Reproduction and rank analysis](docs/EVALUATION.md#physres-shift-sweep) ·
[Per-seed scores](benchmarks/reference/lambda/scores.csv)

### Detailed benchmark results

In the tables below, bold marks the best mean per scored column. Rank
diagnostics without arrows have no preferred direction.

<details>
<summary>Nonlinear transformations and training-state ranks for all seven shifts</summary>

Lower NRMSE (↓) is better. Numerical rank counts independent directions
above the numerical tolerance. Effective rank uses the entropy of the
normalized singular values. Both use centered training states.

| λ | Square wave ↓ | Frequency doubling ↓ | Numerical rank | Effective rank |
|---|---:|---:|---:|---:|
| 0 | 0.2663 ± 0.0086 | 1.0000 ± 0.0000 | 99.4000 ± 0.5477 | 9.2121 ± 0.6341 |
| 1 | 0.0850 ± 0.0350 | **0.0075 ± 0.0020** | 98.8000 ± 0.4472 | 8.7883 ± 0.2470 |
| 2 | 0.0662 ± 0.0285 | 0.0082 ± 0.0022 | 98.0000 ± 0.0000 | 7.9486 ± 0.1706 |
| 5 | 0.0529 ± 0.0182 | 0.0097 ± 0.0014 | 95.0000 ± 0.0000 | 8.2893 ± 0.1097 |
| 10 | **0.0355 ± 0.0111** | 0.0107 ± 0.0009 | 88.4000 ± 0.5477 | 8.4247 ± 0.1648 |
| 20 | 0.0592 ± 0.0136 | 0.0192 ± 0.0035 | 69.0000 ± 0.0000 | 6.3499 ± 0.0916 |
| 50 | 0.2133 ± 0.0022 | 0.2180 ± 0.0162 | 11.0000 ± 0.0000 | 1.9771 ± 0.0060 |

For the same input, the mean numerical ranks of the ESN, biased ESN and
delay line were all 100.00 ± 0.00.

</details>

<details>
<summary>IPC by degree and memory across all seven shifts</summary>

Higher capacity (↑) is better. IPC uses 45 targets over delays 1–5.

| λ | Linear ↑ | Quadratic ↑ | Cubic ↑ |
|---|---:|---:|---:|
| 0 | 0.0329 ± 0.0475 | 0.0119 ± 0.0048 | 0.0157 ± 0.0074 |
| 1 | 4.9500 ± 0.0284 | 12.7243 ± 0.5502 | 8.1754 ± 0.6284 |
| 2 | **4.9562 ± 0.0103** | **13.2356 ± 0.1941** | 8.8134 ± 0.5131 |
| 5 | 4.9463 ± 0.0134 | 13.1660 ± 0.1665 | 9.8960 ± 0.2328 |
| 10 | 4.9216 ± 0.0133 | 12.6884 ± 0.1843 | **10.8853 ± 0.2449** |
| 20 | 3.1358 ± 0.1015 | 5.5892 ± 0.0851 | 5.9901 ± 0.3772 |
| 50 | 0.0046 ± 0.0027 | 0.0966 ± 0.0177 | 0.0235 ± 0.0067 |

![Memory heatmap, effective rank, IPC and NARMA by shift](benchmarks/reference/lambda/sweep.png)

</details>

<details>
<summary>Nonlinear memory across all shifts and baselines</summary>

Higher capacity (↑) is better. Each cell averages the 15 delays for one
strength before computing the mean and standard deviation across seeds.

| Model | Mean ↑ | ν = 0.1 ↑ | ν = 0.3 ↑ | ν = 1 ↑ | ν = 3 ↑ | ν = 10 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| PhysRes λ=0 | 0.0002 ± 0.0004 | 0.0001 ± 0.0002 | 0.0001 ± 0.0003 | 0.0007 ± 0.0016 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| PhysRes λ=1 | 0.5772 ± 0.0407 | 0.7693 ± 0.0530 | 0.7693 ± 0.0531 | 0.7686 ± 0.0535 | 0.5717 ± 0.0470 | 0.0070 ± 0.0071 |
| PhysRes λ=2 | 0.5794 ± 0.0093 | 0.7674 ± 0.0133 | 0.7676 ± 0.0133 | 0.7682 ± 0.0132 | 0.5870 ± 0.0115 | 0.0068 ± 0.0063 |
| PhysRes λ=5 | 0.5227 ± 0.0176 | 0.6854 ± 0.0246 | 0.6856 ± 0.0245 | 0.6868 ± 0.0242 | 0.5501 ± 0.0179 | 0.0057 ± 0.0036 |
| PhysRes λ=10 | 0.3895 ± 0.0015 | 0.5029 ± 0.0016 | 0.5031 ± 0.0016 | 0.5047 ± 0.0017 | 0.4293 ± 0.0055 | 0.0076 ± 0.0044 |
| PhysRes λ=20 | 0.1668 ± 0.0060 | 0.2085 ± 0.0069 | 0.2086 ± 0.0069 | 0.2092 ± 0.0070 | 0.1925 ± 0.0076 | **0.0152 ± 0.0020** |
| PhysRes λ=50 | 0.0002 ± 0.0002 | 0.0002 ± 0.0002 | 0.0002 ± 0.0002 | 0.0002 ± 0.0003 | 0.0003 ± 0.0002 | 0.0001 ± 0.0001 |
| ESN | 0.2601 ± 0.0171 | 0.3536 ± 0.0232 | 0.3536 ± 0.0232 | 0.3525 ± 0.0234 | 0.2360 ± 0.0169 | 0.0048 ± 0.0029 |
| ESN+bias | 0.2506 ± 0.0140 | 0.3417 ± 0.0188 | 0.3416 ± 0.0189 | 0.3406 ± 0.0191 | 0.2268 ± 0.0151 | 0.0025 ± 0.0016 |
| Delay | **0.7355 ± 0.0024** | **1.0000 ± 0.0000** | **1.0000 ± 0.0000** | **0.9978 ± 0.0001** | **0.6709 ± 0.0150** | 0.0089 ± 0.0102 |

![Nonlinear memory maps and rank comparisons](benchmarks/reference/extended/extended.png)

[All 3,750 individual evaluations](benchmarks/reference/extended/memory.csv)

</details>

<details>
<summary>Kernel and generalization ranks across all shifts, offsets and thresholds</summary>

Kernel rank (KR ↑) measures separation across 128 independent inputs.
Generalization rank (GR ↓) measures the number of response dimensions across
128 noisy versions of one input. The reference cutoff is 0.001 of the
largest state singular value. Centering subtracts the mean of the independent
responses from both sets.

| Model | KR ↑ | GR ↓ | Centered KR ↑ | Centered GR ↓ |
|---|---:|---:|---:|---:|
| PhysRes λ=0 | 24.20 ± 2.28 | 3.00 ± 1.22 | 34.20 ± 2.49 | 4.40 ± 1.95 |
| PhysRes λ=1 | 14.20 ± 1.30 | 1.20 ± 0.45 | 50.00 ± 1.58 | 4.60 ± 0.55 |
| PhysRes λ=2 | 12.60 ± 0.55 | **1.00 ± 0.00** | 42.20 ± 2.86 | 4.60 ± 0.89 |
| PhysRes λ=5 | 12.40 ± 0.55 | **1.00 ± 0.00** | 41.60 ± 2.41 | 4.40 ± 0.55 |
| PhysRes λ=10 | 12.20 ± 0.45 | **1.00 ± 0.00** | 38.20 ± 0.84 | 4.40 ± 0.55 |
| PhysRes λ=20 | 8.40 ± 0.55 | 1.20 ± 0.45 | 21.60 ± 1.14 | 4.00 ± 0.71 |
| PhysRes λ=50 | 3.00 ± 0.00 | 1.20 ± 0.45 | 4.00 ± 0.00 | **2.00 ± 0.00** |
| ESN | 11.40 ± 1.14 | 4.20 ± 1.10 | 11.40 ± 1.14 | 4.20 ± 1.10 |
| ESN+bias | 7.00 ± 0.71 | **1.00 ± 0.00** | 15.80 ± 1.92 | 4.00 ± 0.71 |
| Delay | **100.00 ± 0.00** | 40.00 ± 2.24 | **100.00 ± 0.00** | 39.40 ± 2.51 |

The following checks vary the cutoff on the original states.

| Model | KR at 0.0001 ↑ | GR at 0.0001 ↓ | KR at 0.01 ↑ | GR at 0.01 ↓ |
|---|---:|---:|---:|---:|
| PhysRes λ=0 | 42.20 ± 2.77 | 6.20 ± 2.77 | 9.80 ± 0.84 | 1.20 ± 0.45 |
| PhysRes λ=1 | 47.80 ± 3.19 | 4.60 ± 0.55 | 5.00 ± 0.00 | **1.00 ± 0.00** |
| PhysRes λ=2 | 37.60 ± 3.85 | 4.00 ± 0.00 | 4.20 ± 0.45 | **1.00 ± 0.00** |
| PhysRes λ=5 | 35.20 ± 1.79 | 3.80 ± 0.45 | 5.00 ± 0.00 | **1.00 ± 0.00** |
| PhysRes λ=10 | 32.60 ± 1.14 | 4.00 ± 0.71 | 5.00 ± 0.00 | **1.00 ± 0.00** |
| PhysRes λ=20 | 20.00 ± 1.00 | 3.80 ± 0.45 | 6.00 ± 0.00 | **1.00 ± 0.00** |
| PhysRes λ=50 | 4.00 ± 0.00 | **2.00 ± 0.00** | 2.00 ± 0.00 | **1.00 ± 0.00** |
| ESN | 18.60 ± 3.65 | 7.60 ± 0.89 | 7.80 ± 0.84 | 1.20 ± 0.45 |
| ESN+bias | 12.80 ± 1.79 | 4.00 ± 0.71 | 4.00 ± 0.71 | **1.00 ± 0.00** |
| Delay | **100.00 ± 0.00** | 99.80 ± 0.45 | **100.00 ± 0.00** | **1.00 ± 0.00** |

At λ = 1, PhysRes had lower raw GR than the unbiased ESN. After centering,
the ordering reversed. Raw GR alone cannot establish noise robustness.

[All extended results](benchmarks/reference/extended/summary.csv)

</details>
