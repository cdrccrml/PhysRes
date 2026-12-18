"""One independent sequence per call. No readout or preprocessing."""
import numpy as np
from prc.model import PhysRes


def states(u, *, N=1000, x0=0.1, lamda=1, alpha=1, tau=1,
           Win=None, seed=42, washout=0, normalization="minmax"):
    u = np.asarray(u)
    if u.ndim == 1:
        u = u[:, None]
    if u.ndim != 2 or not 0 <= washout < len(u):
        raise ValueError("Expected (time, inputs) with samples left after washout")
    if Win is None:
        Win = np.random.RandomState(seed).uniform(0, 0.5, (u.shape[1], N))
    reservoir = PhysRes(u, N, x0, lamda, alpha, tau, Win=Win)
    return reservoir.Run(normalization=normalization, verbose=False)[washout:]
