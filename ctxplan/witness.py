"""Odd n-cycle noncontextuality witnesses (KCBS is n = 5).

Each observable A_j = 2 P_j - I has outcomes +1 / -1, where P_j projects onto
a unit vector v_j in a qutrit. Neighbouring vectors are orthogonal, so A_j and
A_{j+1} are compatible and can be measured together (a "context").

The witness is S = sum_j <A_j A_{j+1}> with j taken modulo n.
Every noncontextual model satisfies S >= -(n - 2).
Quantum mechanics reaches S = -n (3 cos(pi/n) - 1) / (1 + cos(pi/n)).
For n = 5 those are -3 and 5 - 4 sqrt(5), about -3.944.
"""

from __future__ import annotations

import math

import numpy as np

from .sequential import context_distribution


class CycleWitness:
    def __init__(self, n: int = 5):
        if n < 5 or n % 2 == 0:
            raise ValueError("n must be odd and at least 5 (n = 3 has no quantum violation)")
        self.n = n

    @property
    def nc_bound(self) -> float:
        """Lowest value any noncontextual model can reach."""
        return -(self.n - 2.0)

    @property
    def quantum_bound(self) -> float:
        c = math.cos(math.pi / self.n)
        return -self.n * (3 * c - 1) / (1 + c)

    def vectors(self) -> np.ndarray:
        n = self.n
        c = math.cos(math.pi / n)
        cos_t = math.sqrt(c / (1 + c))
        sin_t = math.sqrt(1 - cos_t**2)
        rows = []
        for j in range(n):
            phi = j * math.pi * (n - 1) / n
            rows.append([cos_t, sin_t * math.cos(phi), sin_t * math.sin(phi)])
        return np.array(rows)

    def projectors(self) -> list[np.ndarray]:
        return [np.outer(v, v) for v in self.vectors()]

    def ideal_state(self) -> np.ndarray:
        """Density matrix of the state that reaches the quantum bound."""
        psi = np.array([1.0, 0.0, 0.0])
        return np.outer(psi, psi)

    def contexts(self) -> list[tuple[int, int]]:
        return [(j, (j + 1) % self.n) for j in range(self.n)]

    def correlators(self, rho: np.ndarray, final: np.ndarray | None = None):
        """Return (E, q): E[j] = <A_j A_{j+1}> for each context, and q[j], the
        fraction of runs kept by post-selection in that context (1.0 without it)."""
        P = self.projectors()
        I = np.eye(3)
        E, q = [], []
        for a, b in self.contexts():
            ma = [P[a], I - P[a]]  # outcome +1, then -1
            mb = [P[b], I - P[b]]
            joint, kept = context_distribution(rho, [ma, mb], final)
            signs = np.array([[1, -1], [-1, 1]])
            E.append(float((joint * signs).sum()))
            q.append(kept)
        return np.array(E), np.array(q)

    def value(self, rho: np.ndarray, final: np.ndarray | None = None) -> float:
        E, _ = self.correlators(rho, final)
        return float(E.sum())
