"""Generic CVM for a basic cluster whose stationary probability factorizes
over its subclusters (Kikuchi's form):

    P_C(s) = exp(-beta E_C(s)) * prod_t prod_{copies of t in C} P_t(s_copy)^{e_t} / Z,
    e_t = -c_t / (N_C m_t),

where N_C is the number of basic clusters per site, c_t the Moebius-weighted
number of subclusters of type t per site (entropy s = -N_C S_C - sum_t c_t S_t
... with signs as in F below) and m_t the number of copies of t inside C.

Unknowns: the probabilities of the largest proper subcluster ("top" type,
e.g. the face of the cube, the bond of the tetrahedron), reduced to classes
of its symmetry group. The smaller types are marginals of the top type.
The self-consistency "marginal of P_C on a top-type copy = P_top" gives one
equation per class: 6 for the cube face in a field, 3 for the bond.
"""
from __future__ import annotations

import itertools
import numpy as np
from scipy.optimize import root


def spins(n):
    """All 2^n configurations, rows of +-1, bit k of the index -> site k
    (bit 1 -> spin +1)."""
    idx = np.arange(2 ** n)
    return np.array([[1 if (i >> k) & 1 else -1 for k in range(n)] for i in idx])


def config_index(sig):
    return sum((1 << k) for k, s in enumerate(sig) if s > 0)


class Approximation:
    """
    n         : number of sites of the basic cluster C
    bonds     : nearest-neighbour bonds inside C (pairs of site indices)
    NC        : basic clusters per lattice site
    bond_share: number of basic clusters containing a given bond
    site_share: number of basic clusters containing a given site
    types     : list of dicts {name, copies (list of site tuples), c}
                the first entry is the top subcluster type; every copy lists
                the sites in a canonical order compatible with `sym`
    sym       : list of permutations of the top type's k sites (its symmetry
                group); the top-type distribution is constant on its orbits
    sub_of_top: for each lower type, the positions inside a top copy whose
                marginal gives that type's distribution
    """

    def __init__(self, n, bonds, NC, bond_share, site_share, types, sym, sub_of_top, z):
        self.n, self.bonds, self.NC = n, bonds, NC
        self.bond_share, self.site_share = bond_share, site_share
        self.types, self.sym, self.sub_of_top, self.z = types, sym, sub_of_top, z
        self.S = spins(n)
        self.k = len(types[0]["copies"][0])
        self.Sk = spins(self.k)
        # classes of top-type configurations under sym
        cls = -np.ones(2 ** self.k, dtype=int)
        reps = []
        for i in range(2 ** self.k):
            if cls[i] >= 0:
                continue
            orbit = {config_index(self.Sk[i][list(p)]) for p in sym}
            for j in orbit:
                cls[j] = len(reps)
            reps.append(i)
        self.cls, self.reps = cls, reps
        self.nclass = len(reps)
        self.mult = np.bincount(cls)
        # index of each copy's configuration for every C configuration
        self.copy_idx = []
        for t in types:
            m = []
            for cp in t["copies"]:
                w = 1 << np.arange(len(cp))
                m.append(((self.S[:, list(cp)] > 0) * w).sum(1))
            self.copy_idx.append(np.array(m))       # (m_t, 2^n)
        self.exps = [-t["c"] / (NC * len(t["copies"])) for t in types]
        self.bond_sum = sum(self.S[:, a] * self.S[:, b] for a, b in bonds)
        self.site_sum = self.S.sum(1)

    # --- distributions -------------------------------------------------
    def top_from_classes(self, logw):
        p = np.exp(logw[self.cls])
        return p / p.sum()

    def lower(self, ptop):
        """marginals of the top distribution for every lower type."""
        out = []
        for pos in self.sub_of_top:
            kk = len(pos)
            q = np.zeros(2 ** kk)
            w = 1 << np.arange(kk)
            idx = ((self.Sk[:, list(pos)] > 0) * w).sum(1)
            np.add.at(q, idx, ptop)
            out.append(q)
        return out

    def cluster(self, ptop, K, H):
        """P_C from the top-type distribution (K = beta J, H = beta h)."""
        dists = [ptop] + self.lower(ptop)
        logp = (K / self.bond_share) * self.bond_sum + (H / self.site_share) * self.site_sum
        for d, e, ci in zip(dists, self.exps, self.copy_idx):
            logp = logp + e * np.log(d)[ci].sum(0)
        logp -= logp.max()
        p = np.exp(logp)
        return p / p.sum(), logp

    def top_marginal(self, pC):
        """symmetrized marginal of P_C on the top type (average over copies)."""
        q = np.zeros(2 ** self.k)
        for ci in self.copy_idx[0]:
            np.add.at(q, ci, pC)
        q /= len(self.copy_idx[0])
        # symmetrize over sym
        qs = np.zeros_like(q)
        for p in self.sym:
            perm = [config_index(self.Sk[i][list(p)]) for i in range(2 ** self.k)]
            qs += q[perm]
        return qs / len(self.sym)

    # --- equations ------------------------------------------------------
    def residual(self, logw, K, H):
        """one equation per class: log(marginal / assumed) (gauge fixed by
        normalization, so nclass equations for nclass unknowns with the
        last component replaced by sum(top)=1)."""
        ptop = self.top_from_classes(logw)
        pC, _ = self.cluster(ptop, K, H)
        q = self.top_marginal(pC)
        r = np.log(q[self.reps]) - np.log(ptop[self.reps])
        r[-1] = logw[0]  # gauge: logw[0] = 0 (normalization is in top_from_classes)
        return r

    def solve(self, K, H, logw0=None, tol=1e-13):
        if logw0 is None:
            logw0 = np.zeros(self.nclass)
        # a few natural-iteration steps for robustness, then Newton
        lw = np.array(logw0, float)
        for _ in range(200):
            ptop = self.top_from_classes(lw)
            q = self.top_marginal(self.cluster(ptop, K, H)[0])
            new = np.log(q[self.reps]); new -= new[0]
            if np.max(abs(new - lw)) < 1e-10:
                lw = new; break
            lw = new
        sol = root(self.residual, lw, args=(K, H), method="hybr", tol=tol)
        lw = sol.x - sol.x[0]
        return lw, np.max(abs(self.residual(lw, K, H)))

    # --- observables ----------------------------------------------------
    def observables(self, logw, K, H):
        ptop = self.top_from_classes(logw)
        pC, _ = self.cluster(ptop, K, H)
        x = self.lower(ptop)[-1]                # site distribution (last type)
        m = x[1] - x[0]
        # nearest-neighbour correlation from P_C
        cnn = (pC * self.bond_sum).sum() / len(self.bonds)
        return dict(m=m, cnn=cnn, pC=pC, ptop=ptop)

    def free_energy(self, pC, K, H):
        """beta f per site from the CVM functional, evaluated on P_C and
        on its own marginals (no factorization used)."""
        E = -(K / self.bond_share) * self.bond_sum - (H / self.site_share) * self.site_sum
        F = self.NC * np.sum(pC * (E + np.log(pC)))
        for t, ci in zip(self.types, self.copy_idx):
            k = len(t["copies"][0])
            q = np.zeros(2 ** k)
            for c in ci:
                np.add.at(q, c, pC)
            q /= len(ci)
            # lattice average: symmetrize over the subcluster's symmetry
            # (copies of a subcluster in neighbouring basic clusters are
            # related by lattice symmetries that act on it as these perms)
            perms = self.sym if t is self.types[0] else ([(0, 1), (1, 0)] if k == 2 else [tuple(range(k))])
            Sk = spins(k)
            q = sum(q[[config_index(Sk[i][list(pp)]) for i in range(2 ** k)]] for pp in perms) / len(perms)
            q = q[q > 0]
            F += t["c"] * np.sum(q * np.log(q))
        return F
