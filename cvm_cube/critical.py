"""Critical couplings from the divergence of the susceptibility (det of the
Jacobian of the class equations at the paramagnetic solution, h = 0)."""
import numpy as np
from scipy.optimize import brentq


def _detJ(A, K, lw):
    lw, _ = A.solve(K, 0.0, lw)
    n = len(lw); J = np.zeros((n, n)); e = 1e-6
    for i in range(n):
        d = np.zeros(n); d[i] = e
        J[:, i] = (A.residual(lw + d, K, 0) - A.residual(lw - d, K, 0)) / (2 * e)
    return np.linalg.det(J), lw


def Kc_factor(A, lo, hi, n=40):
    """for clusters with equivalent sites (ring, cube, tetrahedron)."""
    Ks = np.linspace(lo, hi, n + 1)
    vals = [_detJ(A, K, None)[0] for K in Ks]
    for i in range(n):
        if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and np.sign(vals[i]) != np.sign(vals[i + 1]):
            return brentq(lambda K: _detJ(A, K, None)[0], Ks[i], Ks[i + 1], xtol=1e-12)
    raise RuntimeError("no sign change")


def Kc_cage(C, lo, hi):
    """for the adamantane cage (CageSolver), by 1/chi = 0 with continuation."""
    u = np.zeros(C.n6 + C.nodd)
    for K in np.linspace(0.0, lo, 30)[1:]:
        u, _ = C.solve(K, 0.0, u)
    st = {"u": u}

    def f(K):
        st["u"], _ = C.solve(K, 0.0, st["u"])
        return C.chi_inv(st["u"], K)
    return brentq(f, lo, hi, xtol=1e-11)
