"""Arbitrary-precision solver (mpmath) for the same class equations,
used for low-temperature series checks."""
import mpmath as mp
import numpy as np


def solve_mp(A, K, H, lw0, dps=60, iters=60):
    mp.mp.dps = dps
    K, H = mp.mpf(K), mp.mpf(H)
    nC = 2 ** A.n
    base = [(K / A.bond_share) * int(A.bond_sum[i]) + (H / A.site_share) * int(A.site_sum[i]) for i in range(nC)]
    cls = [int(c) for c in A.cls]
    ntop = len(cls)

    def lower(pt):
        out = []
        for pos in A.sub_of_top:
            q = [mp.mpf(0)] * (2 ** len(pos))
            for i in range(ntop):
                j = sum((1 << b) for b, p in enumerate(pos) if A.Sk[i][p] > 0)
                q[j] += pt[i]
            out.append(q)
        return out

    def F(lw):
        w = [mp.e ** lw[c] for c in cls]
        s = sum(w); pt = [x / s for x in w]
        dists = [pt] + lower(pt)
        logs = [[mp.log(x) for x in d] for d in dists]
        lp = list(base)
        for L, e, ci in zip(logs, A.exps, A.copy_idx):
            e = mp.mpf(e)
            for i in range(nC):
                lp[i] += e * sum(L[int(c[i])] for c in ci)
        mx = max(lp); p = [mp.e ** (x - mx) for x in lp]; Z = sum(p); p = [x / Z for x in p]
        q = [mp.mpf(0)] * ntop
        for ci in A.copy_idx[0]:
            for i in range(nC):
                q[int(ci[i])] += p[i]
        # symmetrize by class average
        r = []
        for k, rep in enumerate(A.reps):
            members = [i for i in range(ntop) if cls[i] == k]
            qk = sum(q[i] for i in members) / len(members) / len(A.copy_idx[0])
            r.append(mp.log(qk) - mp.log(pt[rep]))
        r[-1] = lw[0]
        return r, pt, p, dists

    lw = [mp.mpf(float(x)) for x in lw0]
    n = len(lw)
    for _ in range(iters):
        r, *_ = F(lw)
        if max(abs(x) for x in r) < mp.mpf(10) ** (-dps + 10):
            break
        h = mp.mpf(10) ** (-dps // 2)
        J = mp.matrix(n, n)
        for j in range(n):
            d = list(lw); d[j] += h
            rj, *_ = F(d)
            for i in range(n):
                J[i, j] = (rj[i] - r[i]) / h
        dx = mp.lu_solve(J, mp.matrix(r))
        lw = [lw[i] - dx[i] for i in range(n)]
    r, pt, p, dists = F(lw)
    x = dists[-1]
    return lw, x[1] - x[0], max(abs(v) for v in r), p
