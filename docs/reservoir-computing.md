# Reservoir computing, physical reservoirs and PhysRes

## What is reservoir computing?

A temperature reading of 20 °C alone cannot tell you whether a room is
warming or cooling. A model that remembers earlier readings can distinguish
the two. The [PhysRes example](../README.md#recall-the-previous-input)
tests a simple form of this ability by reconstructing the previous input.

**Reservoir computing (RC)** uses a dynamical system to transform an input
sequence into a sequence of **reservoir states**. A reservoir typically maps
a few input signals into many nonlinear features. Each feature can respond
differently to the current input and its recent history. A weighted sum of
these features can therefore express a nonlinear function of past inputs.

In the usual training procedure, the reservoir stays fixed. Only the
**readout** that maps states to targets is trained. For a linear readout,
this reduces training to a regression problem and avoids backpropagation
through time. Computing and storing the states can still be costly.

## What makes a reservoir physical?

In **physical reservoir computing (PRC)**, a physical process transforms the
inputs. An experimenter encodes inputs as stimuli, measures the system's
response and fits a readout to those measurements. The readout can run on a
digital computer. [Tanaka et al. (2019)](https://doi.org/10.1016/j.neunet.2019.03.005)
review examples including mechanical and optical systems.

[Caremel, Kawahara and Nakajima (2024)](https://doi.org/10.1103/PhysRevApplied.22.064045)
demonstrated a **physical hysteretic reservoir** using a coil transformer.
The experiment exploited magnetic hysteresis in the transformer's core.
PhysRes implements the numerical model from that study, so researchers can
explore its dynamics without building the hardware.

## How can hysteresis provide memory?

A system exhibits **hysteresis** when its response to a given input depends
on the path taken to reach it. An actuator, for example, can have different
lengths at the same temperature during heating and cooling. A readout can
use that difference to infer which path the actuator followed.

Hysteresis alone does not guarantee useful memory. For many temporal tasks,
two questions matter.

- **Fading memory.** If two input histories agree on recent samples, how
  strongly can differences in their distant past still affect the output?
  With fading memory, the influence of older differences diminishes.
- **Echo state property.** Does the driving input history determine the
  reservoir state uniquely? A practical check is to start from different
  states, drive both runs with the same sequence and watch whether their
  states converge. A single successful check cannot prove this property
  for every input.

The useful memory timescale depends on the task, sampling interval and noise.
A system that forgets within one sample will struggle to recover an input
from ten samples ago.

## How does PhysRes implement the idea?

In [`prc/model.py`](../prc/model.py), each row of the input array represents
one time step. With the usual initialization (`X=None`), PhysRes fills the
first `tau` state rows with `x0`. The first `tau` input rows do not undergo
the reservoir transformation. For $t \geq \tau$, the default `minmax` update
is shown below using column vectors.

$$
\mathbf{x}_t =
S_\lambda\!\left[
\sigma_\alpha\!\left(
\mathcal{N}\!\left(
W_{\mathrm{in}}^{\mathsf T}\mathbf{u}_t + \mathbf{x}_{t-\tau}
\right)\right)\right].
$$

| Symbol | Python | Meaning |
|---|---|---|
| $\mathbf{u}_t$ | `u[t]` | Current input with $M$ features |
| $\mathbf{x}_t$ | `X[t]` | Reservoir state with $N$ coordinates |
| $W_{\mathrm{in}}$ | `Win` | Fixed $M \times N$ input projection |
| $\tau$ | `tau` | Feedback delay in time steps |
| $\mathcal{N}$ | `normalize` | Min–max scaling across the current vector's coordinates to [−1, 1] |
| $\sigma_\alpha$ | `fun` | Elementwise logistic activation with slope parameter `alpha` |
| $S_\lambda$ | Shift in `sigma` | Zero-padded shift by `lamda` state coordinates |

$$
\sigma_\alpha(z) = \frac{1}{1+e^{-\alpha z}}.
$$

**The shift acts across coordinates. The delay acts across time.** With
`lamda=1`, four activations `[a, b, c, d]` become `[0, a, b, c]`. With
`tau=2`, the model feeds that shifted state from step 5 into step 7.
Step 6 uses the state from step 4. Setting `lamda=0` removes the shift
while retaining feedback. Larger shifts also discard more coordinates.

In the alternative `sinewave` mode, the model adds a fixed sinusoidal
vector to the projected input and delayed state in place of min–max scaling.

### How is the readout trained?

Stacking samples as rows gives the training states $X_{\mathrm{train}}$
and targets $Y_{\mathrm{train}}$. PhysRes fits the readout with the
Moore–Penrose pseudoinverse (denoted by $+$). For one state written as
a column, the output is

$$
W_{\mathrm{out}} = X_{\mathrm{train}}^{+}Y_{\mathrm{train}},
\qquad
\hat{\mathbf{y}}_t = W_{\mathrm{out}}^{\mathsf T}\mathbf{x}_t.
$$

The equivalent batch operation in Python is `X_test @ Wout`.

## How does this compare with an echo state network?

A conventional echo state network (ESN) mixes the previous state through a
fixed recurrent weight matrix. **PhysRes needs no explicit recurrent weight
matrix.** It feeds a delayed state directly into the update and uses nonlinear
activation and a coordinate shift to produce history-dependent responses.
The input projection and trained readout still use weights.

This architecture lets researchers study how a material's own hysteresis
could supply memory and nonlinearity. When comparing reservoirs, use the
same inputs, chronological splits, washout periods and readout procedures.

## Applications and limits

- **Time-series prediction.** The original [NARMA10 script](../examples/NARMA10.py)
  fits the readout on all training rows. It skips the first 100 test samples
  when scoring prediction error. The separate training and test runs also
  omit the first 100 samples of each segment when reporting errors.
- **Image classification.** In [MNIST](../examples/MNIST.py), each row is an
  image. The model starts a new sequence for testing, but successive images
  within each sequence share state. Reordering images can change predictions.
- **Sequence boundaries.** For independent sequences, reset the reservoir
  and reuse the same input weights. For one continuous sequence, preserve
  state across the split and fit the readout only on training rows.
- **Numerical stability.** The original [min–max normalization](../scripts/utils.py)
  divides by the coordinate range without guarding against zero. A constant
  vector can produce nonfinite states. Check the state matrix before fitting.
- **Hardware.** [Caremel et al. (2022)](https://doi.org/10.20965/jrm.2022.p0413)
  studied an ESN for soft actuator control. That application is separate
  from the coil-transformer demonstration. Performance on a particular
  device requires measurements on that device.
