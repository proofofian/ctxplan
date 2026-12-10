"""Simple noise channels for a qutrit."""

from __future__ import annotations

import numpy as np


def depolarize(rho: np.ndarray, lam: float) -> np.ndarray:
    """Mix with the maximally mixed state: (1 - lam) rho + lam I/d."""
    _check(lam)
    d = rho.shape[0]
    return (1 - lam) * rho + lam * np.eye(d) / d


def fourier_basis(d: int = 3) -> np.ndarray:
    w = np.exp(2j * np.pi / d)
    return np.array([[w ** (j * k) for k in range(d)] for j in range(d)]) / np.sqrt(d)


def dephase(rho: np.ndarray, lam: float, basis: np.ndarray | None = None) -> np.ndarray:
    """Shrink off-diagonal terms by (1 - lam) in the given basis (columns).

    lam = 1 removes all coherence in that basis. The default basis is the
    Fourier basis, not the standard one: the ideal KCBS state is a standard
    basis vector, so dephasing in the standard basis would leave it untouched
    and hide the effect being modelled.
    """
    _check(lam)
    d = rho.shape[0]
    U = fourier_basis(d) if basis is None else basis
    r = U.conj().T @ rho @ U
    mask = np.full((d, d), 1 - lam)
    np.fill_diagonal(mask, 1.0)
    return U @ (r * mask) @ U.conj().T


CHANNELS = {"depolarizing": depolarize, "dephasing": dephase}


def _check(lam: float) -> None:
    if not 0.0 <= lam <= 1.0:
        raise ValueError("noise strength must be between 0 and 1")
