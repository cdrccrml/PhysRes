# Reservoir Computing, Physical Reservoirs, and PhysRes

<a name="what-is-reservoir-computing"></a>

## Reservoir Computing

A single temperature measurement of 20 °C does not indicate whether a room
is warming or cooling. A model with access to previous measurements can
distinguish between these two cases. The [PhysRes example](../README.md#recall-the-previous-input)
illustrates this form of temporal memory by reconstructing the previous input.

**Reservoir computing (RC)** is a computational framework in which a
dynamical system transforms sequential inputs into a sequence of
**reservoir states**. A reservoir typically projects low-dimensional inputs
into a higher-dimensional space of nonlinear features. The resulting states
depend on both the current input and its history, enabling a linear
combination of these features to approximate nonlinear functions of input
sequences.

In the conventional training procedure, the reservoir remains fixed, and
only the **readout** that maps the states to the targets is trained. For a
linear readout, training reduces to a regression problem, avoiding
backpropagation through time. Computing and storing the reservoir states
can nevertheless be computationally costly.

<a name="what-makes-a-reservoir-physical"></a>

## Physical Reservoir Computing

**Physical reservoir computing (PRC)** exploits the intrinsic dynamics of
physical systems to perform the reservoir transformation. Inputs are encoded
as physical stimuli, and the resulting system responses are measured and
used to train a readout. The readout can be implemented digitally.
[Tanaka et al. (2019)](https://doi.org/10.1016/j.neunet.2019.03.005)
review examples including mechanical and optical systems.

[Caremel, Kawahara and Nakajima (2024)](https://doi.org/10.1103/PhysRevApplied.22.064045)
demonstrated a **physical hysteretic reservoir** using a coil transformer,
exploiting magnetic hysteresis in the transformer's core. PhysRes implements
the numerical model from that study, enabling the investigation of its
dynamics without requiring the physical hardware.

<a name="how-can-hysteresis-provide-memory"></a>

## Hysteresis and Temporal Memory

**Hysteresis** describes a path-dependent response in which the state of a
system depends on its input history. An actuator, for example, may exhibit
different lengths at the same temperature during heating and cooling.
A readout can exploit this difference to infer the preceding thermal history.

Hysteresis alone does not guarantee effective temporal memory. Two properties
are particularly relevant to temporal processing.

- **Fading memory.** When two input histories agree over a recent interval,
  the influence of differences in their earlier inputs on the output
  diminishes as those differences recede into the past.
- **Echo state property.** For a given driving input sequence, the influence
  of the initial reservoir state vanishes asymptotically. An empirical
  assessment consists of initializing the reservoir in different states,
  applying the same input sequence, and examining state convergence.
  A successful assessment for one sequence does not establish this property
  for all admissible inputs.

The effective memory timescale depends on the task, sampling interval and
noise. A reservoir with a short memory timescale may exhibit limited
capacity to reconstruct inputs from earlier time steps.

<a name="how-does-physres-implement-the-idea"></a>

## PhysRes: Model Formulation

In [`prc/model.py`](../prc/model.py), each row of the input array represents
one time step. With the default initialization (`X=None`), the first
`tau` state rows are initialized to `x0`. The first `tau` input rows do not
undergo the reservoir transformation. For $t \geq \tau$, the default
`minmax` update is expressed in column-vector notation as

$$
\mathbf{x}_t =
S_\lambda\left[
\sigma_\alpha\left(
\mathcal{N}\left(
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

**The shift operates across state coordinates, whereas the delay operates
across time steps.** With `lamda=1`, four activations `[a, b, c, d]` become
`[0, a, b, c]`. With `tau=2`, the shifted state at step 5 enters the update
at step 7. Step 6 uses the state at step 4. Setting `lamda=0` removes the
shift while retaining feedback. Larger shifts also discard more coordinates.

In the alternative `sinewave` mode, the model adds a fixed sinusoidal
vector to the projected input and delayed state in place of min–max scaling.

<a name="how-is-the-readout-trained"></a>

### Readout Training

Arranging samples as rows yields the training state matrix
$X_{\mathrm{train}}$ and target matrix $Y_{\mathrm{train}}$. PhysRes
determines the readout weights using the Moore–Penrose pseudoinverse
(denoted by $+$). For a state represented as a column vector, the
prediction is given by

$$
W_{\mathrm{out}} = X_{\mathrm{train}}^{+}Y_{\mathrm{train}},
\qquad
\hat{\mathbf{y}}_t = W_{\mathrm{out}}^{\mathsf T}\mathbf{x}_t.
$$

The equivalent batch operation in Python is `X_test @ Wout`.

<a name="how-does-this-compare-with-an-echo-state-network"></a>

## Relation to Echo State Networks

A conventional echo state network (ESN) combines the previous state
coordinates through a fixed recurrent weight matrix. **PhysRes does not
require an explicit recurrent weight matrix.** Instead, it incorporates the
delayed state directly into the update and uses nonlinear activation and
a coordinate shift to produce history-dependent responses. The input
projection and trained readout retain their respective weight matrices.

This architecture enables the investigation of how intrinsic material
hysteresis can provide temporal memory and nonlinearity. Comparisons between
reservoir architectures should use consistent inputs, chronological splits,
washout periods and readout procedures.

<a name="applications-and-limits"></a>

## Applications and Limitations

- **Time-series prediction.** The original [NARMA10 script](../examples/NARMA10.py)
  fits the readout on all training rows. The first 100 test samples are
  excluded from the prediction error calculation. The separate training and
  test runs also omit the first 100 samples of each segment when reporting errors.
- **Image classification.** In [MNIST](../examples/MNIST.py), each row
  corresponds to an image. A new sequence is initialized for testing, but
  successive images within each sequence share the reservoir state.
  Consequently, predictions may depend on image ordering.
- **Sequence boundaries.** For independent sequences, the reservoir should
  be reset while retaining the same input weights. For a continuous
  sequence, the state should be preserved across the split, and the readout
  should be trained exclusively on the training rows.
- **Numerical stability.** The original [min–max normalization](../scripts/utils.py)
  divides by the coordinate range without guarding against zero.
  Constant vectors may therefore produce nonfinite states. The state matrix
  should be checked for nonfinite values before readout training.
- **Hardware.** [Caremel et al. (2022)](https://doi.org/10.20965/jrm.2022.p0413)
  studied an ESN for soft actuator control. This application is separate
  from the coil-transformer demonstration. Performance on a specific device
  requires experimental measurements on that device.
