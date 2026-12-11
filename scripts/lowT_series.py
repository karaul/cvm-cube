"""Low-temperature series of the cube approximation vs the exact series of
the simple cubic Ising model (OEIS A002891: Lambda = exp(-beta f - 3K) in
powers of u = exp(-4K)). 300-digit arithmetic at K = 7."""
import sys, os, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")
import mpmath as mp
from cvm_cube import cube
from cvm_cube.highprec import solve_mp

EXACT = [1, 0, 0, 1, 0, 3, -3, 15, -30, 101, -261, 807, -2308, 7065, -21171, 65337, -200934, 627249]


def free_energy_mp(A, p, K):
    K = mp.mpf(K); n = len(p)
    F = A.NC * sum(p[i] * (-(K / A.bond_share) * int(A.bond_sum[i]) + mp.log(p[i])) for i in range(n) if p[i] > 0)
    for t, ci in zip(A.types, A.copy_idx):
        q = [mp.mpf(0)] * (2 ** len(t["copies"][0]))
        for c in ci:
            for i in range(n):
                q[int(c[i])] += p[i]
        F += t["c"] * sum((x / len(ci)) * mp.log(x / len(ci)) for x in q if x > 0)
    return F


A = cube()
lw = None
for H in [0.05, 0.01, 0.001, 0.0]:
    lw, _ = A.solve(0.25, H, lw)
K = 0.25
while K < 2.0:
    lw, _ = A.solve(K, 0.0, lw); K += 0.01
lwm = [mp.mpf(x) for x in lw]
for Kt in [3, 4, 5, 6]:
    lwm, *_ = solve_mp(A, Kt, 0, lwm, dps=60 + int(Kt * 28))
Kt = 7
lwm, m, err, p = solve_mp(A, Kt, 0, lwm, dps=300)
u = mp.e ** (-4 * mp.mpf(Kt))
L = mp.e ** (-free_energy_mp(A, p, Kt) - 3 * Kt)
mser = m - 1
print(" k   Lambda: cube    exact      magnetization: cube")
for k in range(18):
    c = L / u ** k; L -= mp.nint(c) * u ** k
    cm = mser / u ** k; mser -= mp.nint(cm) * u ** k
    flag = "" if int(mp.nint(c)) == EXACT[k] else "   <-- differs"
    print(f"{k:2d} {int(mp.nint(c)):12d} {EXACT[k]:10d} {int(mp.nint(cm)):14d}{flag}")
