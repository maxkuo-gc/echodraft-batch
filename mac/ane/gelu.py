"""GELU from additions and multiplications.

The Neural Engine evaluates its built-in GELU from a coarse table; one call is off by about 2.5% and the whole encoder by
about 20%. Here gelu(x) = relu(x) - a * q(a) with a = min(|x|, 4), where q approximates 1 - Phi(a) by a polynomial."""
import numpy as np
from numpy.polynomial import chebyshev
from scipy.stats import norm


def coefficients(degree, limit):
    t = np.cos(np.pi * (np.arange(4000) + 0.5) / 4000)
    a = (t + 1) * limit / 2
    fit = chebyshev.chebfit(t, norm.sf(a), degree, w=np.maximum(a, 0.02))
    return chebyshev.cheb2poly(fit).astype(np.float32)


def gelu(mb, x, degree=6, limit=4.0):
    """mb: coremltools' MIL builder."""
    c, f = coefficients(degree, limit), np.float32
    a = mb.minimum(x=mb.abs(x=x), y=f(limit))
    t = mb.add(x=mb.mul(x=a, y=f(2 / limit)), y=f(-1))
    y = mb.add(x=mb.mul(x=t, y=f(c[-1])), y=f(c[-2]))
    for k in c[-3::-1]:
        y = mb.add(x=mb.mul(x=y, y=t), y=f(k))
    return mb.sub(x=mb.relu(x=x), y=mb.mul(x=a, y=y))
