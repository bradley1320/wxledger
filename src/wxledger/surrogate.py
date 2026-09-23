"""Phase-randomised surrogates: a null that keeps a series' own memory.

Shared because two engines need the same null for different questions. motifs
asks whether a SHAPE recurs more than chance allows; ocean asks whether two
series line up more than chance allows. Both are defeated by the same naive
mistake -- treating an autocorrelated series as independent draws -- and both
are answered by comparing the observed statistic against surrogates that keep
the series' own structure and destroy only the thing being claimed.

What an AAFT surrogate preserves, exactly: the marginal distribution (it is a
pure reordering of the observed values, so a zero-inflated skewed series stays
zero-inflated and skewed) and, approximately, the autocovariance of its
Gaussianised rank order. What it destroys: every Fourier phase, hence the
calendar alignment, every nonlinear structure, and every relationship with any
other series.

The limit worth knowing before using this on anything. AAFT preserves the POWER
SPECTRUM, and a monotone trend is not periodic, so a surrogate of a strongly
trending series comes out with large low-frequency swings but no trend of its
own. Against such a series the null is too easy to beat and the test is
anti-conservative. Detrend first, or use a permutation null instead; do not
hand a trending series to this function and read the p as though it were sound.
"""

from __future__ import annotations

import math

import numpy as np


def aaft_ranks(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The rank permutation behind one AAFT surrogate.

    Rank-map to a Gaussian, randomise every Fourier phase (keeping the DC and
    Nyquist terms real, or the inverse transform is not a real series), then
    rank-map back onto the original values.
    """
    n = values.size
    order = np.argsort(values, kind="stable")
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n)
    gauss = np.sort(rng.standard_normal(n))[ranks]
    spec = np.fft.rfft(gauss)
    phases = rng.uniform(0.0, 2.0 * math.pi, spec.size)
    new = np.abs(spec) * np.exp(1j * phases)
    new[0] = spec[0].real
    if n % 2 == 0:
        new[-1] = abs(spec[-1]) * (1.0 if rng.random() < 0.5 else -1.0)
    shaped = np.fft.irfft(new, n)
    order2 = np.argsort(shaped, kind="stable")
    ranks2 = np.empty(n, dtype=np.int64)
    ranks2[order2] = np.arange(n)
    return ranks2


def aaft(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One amplitude-adjusted Fourier transform surrogate: the values of
    `values`, reordered by `aaft_ranks`."""
    return np.sort(values)[aaft_ranks(values, rng)]


def phase_randomize(channels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One surrogate of a (n_channels, n) set, sharing ONE random phase screen.

    Why shared and not one screen per channel. Rotating every channel by the
    SAME phases leaves every cross-spectrum untouched, so the correlations
    among the channels survive exactly, while their alignment with anything
    outside the set is destroyed. Rotating each channel independently would
    also destroy the channels' relationships with each other -- and if the
    statistic is a maximum over the channels, that inflates the null badly,
    because a max over independent draws sits far above a max over correlated
    ones. Measured: independent screens over eight candidates put the mean
    p at 0.60 where a calibrated null gives 0.50.

    This is the plain Fourier surrogate, not the amplitude-adjusted one --
    rank-mapping each channel back onto its own marginal is exactly what would
    break the cross-structure this function exists to keep.
    """
    return phase_randomize_ensemble(channels, 1, rng)[0]


def phase_randomize_ensemble(channels: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, n_channels, length): n independent phase_randomize surrogates.

    Draw for draw the SAME surrogates as n successive phase_randomize calls,
    not merely surrogates from the same distribution. Each draw takes its
    phases and then its Nyquist coin from the generator in that order, and
    a (draws, values) block of uniforms is filled row by row, so a null built
    in blocks of any size -- one at a time included -- sees one sequence of
    surrogates. That is what lets a caller choose a block size for speed
    without moving a single p-value. uniform(0, 2 pi) is computed as
    0.0 + 2 pi * u, and 0.0 + x is x, so scaling the unit draws here is the
    same arithmetic.

    scipy's inverse transform, not numpy's: on this project's 146-year
    basins (2 x 73, a large prime factor) it is about twice as fast, and it
    returned bit-identical series to numpy's when measured.
    """
    from scipy import fft

    if channels.ndim != 2:
        raise ValueError(f"expected (n_channels, n), got shape {channels.shape}")
    length = channels.shape[1]
    spec = np.fft.rfft(channels, axis=1)
    k = spec.shape[1]
    even = length % 2 == 0
    u = rng.random((n, k + int(even)))
    rot = np.exp(1j * ((2.0 * math.pi) * u[:, :k]))
    rot[:, 0] = 1.0  # the DC term stays real or the inverse is not a real series
    if even:
        rot[:, -1] = np.where(u[:, k] < 0.5, 1.0, -1.0)
    return fft.irfft(spec[None, :, :] * rot[:, None, :], length, axis=2)


def aaft_ensemble(values: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, values.size) of independent AAFT surrogates.

    Built one at a time on purpose: the rank map back onto the observed values
    is what makes the marginal exact, and it is per draw.
    """
    sorted_values = np.sort(values)
    out = np.empty((n, values.size), dtype=np.float64)
    for k in range(n):
        out[k] = sorted_values[aaft_ranks(values, rng)]
    return out
