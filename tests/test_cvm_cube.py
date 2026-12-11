import sys, os, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")
import numpy as np
import pytest
from cvm_cube import *


@pytest.mark.parametrize("A,lo,hi,Kc", [
    (square_plaquette(), 0.40, 0.42, 0.412258),   # arXiv:2612.06364, Table 1
    (triangle(), 0.25, 0.26, 0.255413),
    (hexagon(), 0.60, 0.65, 0.621426),
])
def test_planar_rings_reproduce_closed_form(A, lo, hi, Kc):
    assert abs(Kc_factor(A, lo, hi) - Kc) < 2e-6


def test_tetrahedron_literature():
    # CVM tetrahedron, fcc: Tc ~ 10.03 J (Pelizzola, cond-mat/9402112)
    assert abs(1 / Kc_factor(tetrahedron(), 0.095, 0.105) - 10.03) < 0.01


def _projected_grad(A, p, K, H):
    g = np.zeros(len(p)); e = 1e-7
    for i in range(len(p)):
        d = np.zeros(len(p)); d[i] = e
        g[i] = (A.free_energy(p + d, K, H) - A.free_energy(p - d, K, H)) / (2 * e)
    return np.ptp(g)


@pytest.mark.parametrize("make,K,H", [(cube, 0.2, 0.1), (cube, 0.24, 0.0), (tetrahedron, 0.08, 0.1)])
def test_factor_form_is_stationary(make, K, H):
    A = make()
    lw = None
    for HH in ([0.05, 0.01, 0.0] if H == 0 else [H]):
        lw, err = A.solve(K, HH, lw)
    assert err < 1e-12
    p = A.observables(lw, K, H)["pC"]
    assert _projected_grad(A, p, K, H) < 1e-5


def test_cube_matches_direct_minimization():
    from scipy.optimize import minimize
    A = cube(); K, H = 0.15, 0.1
    lw, _ = A.solve(K, H)
    F0 = A.free_energy(A.observables(lw, K, H)["pC"], K, H)
    # direct minimization over the 22 Oh-classes of cube configurations
    perms = []
    import itertools
    for P in itertools.permutations(range(3)):
        for flips in itertools.product([0, 1], repeat=3):
            perm = []
            for s in range(8):
                b = [(s >> d) & 1 for d in range(3)]
                nb = [b[P[d]] ^ flips[d] for d in range(3)]
                perm.append(nb[0] + 2 * nb[1] + 4 * nb[2])
            perms.append(perm)
    S = A.S
    idx = lambda row: sum(1 << k for k in range(8) if row[k] > 0)
    cls = -np.ones(256, int); n = 0
    for i in range(256):
        if cls[i] < 0:
            for pm in perms:
                cls[idx([S[i][pm.index(k)] for k in range(8)])] = n
            n += 1
    assert n == 22
    f = lambda v: A.free_energy(np.exp(v[cls]) / np.exp(v[cls]).sum(), K, H)
    res = minimize(f, np.zeros(n), method="BFGS", options=dict(gtol=1e-10))
    assert abs(res.fun - F0) < 1e-9


def test_adamantane_constrained():
    C = CageSolver(adamantane())
    u, o = C.solve(0.0, 0.1)
    assert abs(o["m"] - np.tanh(0.1)) < 1e-10
    Kc = Kc_cage(C, 0.36, 0.37)
    assert 0.3466 < Kc < 0.3698          # between Bethe and exact
    assert abs(Kc - 0.365800) < 1e-5
