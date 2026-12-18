# Reservoir computing, physical reservoirs and PhysRes

## What is reservoir computing?

Reservoir computing (RC) uses a dynamical system to turn an input sequence
into a sequence of features called **reservoir states**. In a typical setup,
the reservoir stays fixed while a supervised learning algorithm fits a
readout. The readout can use a current state to estimate a past input, predict
a target signal or assign a class.

Consider a sensor that reads 20 °C. To tell whether it is warming or cooling,
a model needs information about earlier readings. A reservoir can preserve
that information in its state. The [PhysRes example](../README.md#recall-the-previous-input)
tests this idea by asking a linear readout to reconstruct the previous input.

## What makes a reservoir physical?

In physical reservoir computing (PRC), a physical process performs the state
transformation. An experimenter encodes inputs as stimuli, measures the
system's response and fits a readout to those observations. The readout can
run on a digital computer. The [review by Tanaka et al.](https://doi.org/10.1016/j.neunet.2019.03.005)
surveys implementations including mechanical and optical systems.

## How can hysteresis provide memory?

Hysteresis means that a system's response depends on the path it took to
reach its present input. For example, an actuator can have different lengths
at the same temperature during heating and cooling. If the measured response
distinguishes those paths, a readout can infer something about prior inputs.
Which past events remain distinguishable depends on the dynamics, the
sampling interval, the measurements and noise.

## How does PhysRes implement the idea?

PhysRes is a numerical implementation of the
[hysteretic reservoir](https://doi.org/10.1103/PhysRevApplied.22.064045).
In [the Python model](../prc/model.py), each input row represents one step.
For the usual initialization and default normalization, the update proceeds
as follows.

1. Initialize the first `tau` rows with `x0`.
2. At step `t`, project the input through fixed weights `Win` and add the
   state from step `t - tau`.
3. Rescale the resulting vector across its coordinates to [−1, 1] and apply
   a sigmoid with slope parameter `alpha`.
4. Shift the activated coordinates by `lamda` positions, dropping the trailing
   values and filling the leading positions with zeros.

For example, shifting four activations `[a, b, c, d]` by one gives
`[0, a, b, c]`. The next update receives this shifted state through feedback.
Setting `lamda=0` removes the shift but keeps the feedback. Increasing the
shift also reduces the number of active coordinates, so a change in memory
cannot be attributed to temporal delay alone. In the alternative `sinewave`
mode, a fixed sinusoidal vector is added in place of min–max scaling.

## How does this compare with an echo state network?

A conventional echo state network (ESN) commonly mixes the preceding state
through a fixed recurrent weight matrix. PhysRes adds a delayed state directly
and shifts activated coordinates. Both can use fixed input projections and a
trained linear readout. To compare their memory, use identical signals, time
splits, washout periods and readout procedures. The comparison depends on
the model parameters and the task.

## Applications and limits

- [NARMA10](../examples/NARMA10.py) tests prediction of a synthetic nonlinear
  signal with memory. [MNIST](../examples/MNIST.py) illustrates classification.
  Each MNIST row is a different image, so recurrence runs across examples.
- [Caremel et al. (2022)](https://doi.org/10.20965/jrm.2022.p0413) studied an
  ESN for soft actuator control. That application is separate from the
  PhysRes scripts, which run without a physical actuator.
- For independent sequences, reset the reservoir and reuse the same input
  weights. For a continuous sequence, preserve the state across the split
  and fit the readout only on training rows. Record seeds and sequence order.
- The original [min–max normalization](../scripts/utils.py) divides by the
  coordinate range. A constant vector can produce nonfinite states. Check
  the state matrix before fitting. A software benchmark alone cannot
  establish performance on a particular physical device.
