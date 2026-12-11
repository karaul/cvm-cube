"""Spontaneous magnetization of the three 3D approximations vs the pair
approximation, temperature in units of the best T_c of each lattice."""
import sys, os, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cvm_cube import cube, tetrahedron, adamantane, CageSolver

BEST = {"simple cubic": 0.2216546, "fcc": 0.1020707, "diamond": 0.369775}


def branch_factor(A, Kc, Kmax):
    lw = None
    K0 = Kc * 1.15
    for H in [0.05, 0.01, 0.001, 0.0]:
        lw, _ = A.solve(K0, H, lw)
    out = []
    l = lw
    for K in np.linspace(K0, Kc * 1.00001, 200):     # downwards to Kc
        l, err = A.solve(K, 0.0, l)
        out.append((K, A.observables(l, K, 0.0)["m"]))
    l = lw
    for K in np.linspace(K0, Kmax, 400):
        l, err = A.solve(K, 0.0, l)
        assert err < 1e-9, (K, err)
        out.append((K, A.observables(l, K, 0.0)["m"]))
    out.append((Kc, 0.0))
    return np.array(sorted(out))


def branch_cage(C, Kc, Kmax):
    u = np.zeros(C.n6 + C.nodd)
    K0 = Kc + 0.4 * (Kmax - Kc)
    for K in np.linspace(0.05, K0, 40):
        u, _ = C.solve(K, 0.05, u)
    for H in [0.01, 0.001, 0.0]:
        u, _ = C.solve(K0, H, u)
    out = []
    v = u
    for K in np.linspace(K0, Kc * 1.00001, 120):
        v, o = C.solve(K, 0.0, v); out.append((K, o["m"]))
    v = u
    for K in np.linspace(K0, Kmax, 60):
        v, o = C.solve(K, 0.0, v); out.append((K, o["m"]))
    out.append((Kc, 0.0))
    return np.array(sorted(out))


def bethe(z, Kmax, n=400):
    """pair approximation: m from the Bethe self-consistency."""
    from scipy.optimize import brentq
    Kc = 0.5 * np.log(z / (z - 2))
    res = [(Kc, 0.0)]
    for K in np.linspace(Kc * 1.0001, Kmax, n):
        # cavity field u: tanh-form fixed point  u = (z-1) atanh(tanh K tanh u)
        f = lambda u: u - (z - 1) * np.arctanh(np.tanh(K) * np.tanh(u))
        u = brentq(f, 1e-9, 50)
        H = z * np.arctanh(np.tanh(K) * np.tanh(u))
        res.append((K, np.tanh(H)))
    return np.array(res)


fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
cases = [("simple cubic", 6, lambda: branch_factor(cube(), 0.2182940, 0.6)),
         ("fcc", 12, lambda: branch_factor(tetrahedron(), 0.0997470, 0.3)),
         ("diamond", 4, lambda: branch_cage(CageSolver(adamantane()), 0.365800, 0.9))]
labels = {"simple cubic": "cube", "fcc": "tetrahedron", "diamond": "adamantane"}
for ax, (name, z, fn) in zip(axes, cases):
    d = fn(); b = bethe(z, d[:, 0].max())
    Kb = BEST[name]
    ax.plot(Kb / d[:, 0], d[:, 1], "-", color="C0", label=labels[name] + " CVM")
    ax.plot(Kb / b[:, 0], b[:, 1], "--", color="C1", label="pair approx.")
    ax.axvline(1.0, color="k", lw=0.6, ls=":")
    ax.set_xlim(0.3, 1.15); ax.set_ylim(0, 1.02)
    ax.set_title(f"{name} (z = {z})"); ax.set_xlabel(r"$T/T_c^{\rm best}$")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
axes[0].set_ylabel("spontaneous magnetization $m$")
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "..", "note", "fig_magnetization.pdf")
fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=130)
print("saved", out)
