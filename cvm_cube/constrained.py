"""Clusters whose sites are not all equivalent (adamantane cage on the
diamond lattice: 4 bridgehead sites, 6 CH2 sites).

The two cage types of the diamond lattice are inversion images of each
other; a hexagon is shared by one cage of each type, and inversion acts on
its ring as I: i -> i+3. Within one cage the hexagon has only the
symmetry C3v, so the plain factor form P_C = e^{-bE} prod P_t^{e_t} must
be completed by a Lagrange multiplier lambda that is C3v-invariant and odd
under I (7-dimensional for the hexagon). All factors are put on the
hexagons:

  psi(s) = 1/2 ln h(s) - 1/12 sum_{6 ring bonds} ln y
           + 1/30 sum_{even pos (bridgeheads)} ln x + 1/20 sum_{odd pos} ln x
           + lambda(s),
  P_C   = exp(-beta E_C + sum_{4 hexagons} psi) / Z.

Unknowns: h on the 13 D6 classes and the 7 coefficients of lambda.
Equations: cage marginal on the hexagon (averaged over the 4 copies)
equals h on the 20 C3v classes."""
import numpy as np
from scipy.optimize import root
from .core import spins, config_index


def orbit_classes(k, perms):
    Sk = spins(k)
    cls = -np.ones(2 ** k, dtype=int); n = 0
    for i in range(2 ** k):
        if cls[i] >= 0:
            continue
        for p in perms:
            cls[config_index(Sk[i][list(p)])] = n
        n += 1
    return cls, n


C3V = [tuple((s * i + r) % 6 for i in range(6)) for r in (0, 2, 4) for s in (1, -1)]


class CageSolver:
    def __init__(self, A, stab=C3V):
        self.A = A
        k = A.k
        self.Sk = Sk = spins(k)
        self.c3, self.n3 = orbit_classes(k, stab)
        self.d6, self.n6 = orbit_classes(k, A.sym)
        Iperm = [config_index(Sk[i][[(j + 3) % 6 for j in range(6)]]) for i in range(2 ** k)]
        # odd basis: pairs of C3v orbits exchanged by I
        basis, seen = [], set()
        for o in range(self.n3):
            if o in seen:
                continue
            mem = np.where(self.c3 == o)[0]
            o2 = self.c3[Iperm[mem[0]]]
            seen |= {o, o2}
            if o2 != o:
                v = np.zeros(2 ** k); v[self.c3 == o] = 1; v[self.c3 == o2] = -1
                basis.append(v)
        self.basis = np.array(basis)
        self.nodd = len(basis)
        self.ci = A.copy_idx[0]
        # coefficient vectors for the subcluster logs inside psi
        self.bond_idx = [((Sk[:, [j, (j + 1) % 6]] > 0) * [1, 2]).sum(1) for j in range(6)]
        self.site_idx = [(Sk[:, j] > 0).astype(int) for j in range(6)]
        self.base = (A.bond_sum / A.bond_share, A.site_sum / A.site_share)

    def unpack(self, u):
        lh = u[:self.n6][self.d6]
        h = np.exp(lh - lh.max()); h /= h.sum()
        lam = u[self.n6:] @ self.basis if self.nodd else 0
        y = np.zeros(4); np.add.at(y, self.bond_idx[0], h)
        x = np.zeros(2); np.add.at(x, self.site_idx[0], h)
        psi = 0.5 * np.log(h) + lam
        for j in range(6):
            psi = psi - np.log(y)[self.bond_idx[j]] / 12
            psi = psi + np.log(x)[self.site_idx[j]] * (1 / 30 if j % 2 == 0 else 1 / 20)
        return h, psi

    def pC(self, u, K, H):
        h, psi = self.unpack(u)
        lp = K * self.base[0] + H * self.base[1]
        for c in self.ci:
            lp = lp + psi[c]
        lp -= lp.max(); p = np.exp(lp)
        return p / p.sum(), h

    def residual(self, u, K, H):
        p, h = self.pC(u, K, H)
        q = np.zeros(2 ** self.A.k)
        for c in self.ci:
            np.add.at(q, c, p)
        q /= len(self.ci)
        r = []
        for o in range(self.n3):
            mem = self.c3 == o
            r.append(np.log(q[mem].mean()) - np.log(h[mem].mean()))
        r = np.array(r)
        r[-1] = u[0]           # gauge
        return r

    def jac(self, u, K, H, e=1e-7):
        n = len(u); J = np.zeros((n, n))
        for i in range(n):
            d = np.zeros(n); d[i] = e
            J[:, i] = (self.residual(u + d, K, H) - self.residual(u - d, K, H)) / (2 * e)
        return J

    def newton(self, u, K, H, tol=1e-13, it=50):
        for _ in range(it):
            r = self.residual(u, K, H)
            if np.max(abs(r)) < tol:
                break
            du = np.linalg.lstsq(self.jac(u, K, H), -r, rcond=None)[0]
            t = 1.0
            while t > 1e-4:
                un = u + t * du
                if np.all(np.isfinite(self.residual(un, K, H))) and \
                        np.max(abs(self.residual(un, K, H))) < np.max(abs(r)):
                    break
                t /= 2
            u = un
        return u

    def site_m(self, u, K, H):
        p, h = self.pC(u, K, H)
        x = np.zeros(2); np.add.at(x, self.site_idx[0], h)
        return x[1] - x[0]

    def solve(self, K, H, u0=None):
        u = np.zeros(self.n6 + self.nodd) if u0 is None else np.array(u0, float)
        u = self.newton(u, K, H)
        p, h = self.pC(u, K, H)
        return u, dict(m=self.site_m(u, K, H), pC=p, err=np.max(abs(self.residual(u, K, H))),
                       F=self.A.free_energy(p, K, H))

    def chi_inv(self, u, K, e=1e-7):
        """inverse susceptibility at h=0 by linear response on the solution u."""
        J = self.jac(u, K, 0.0)
        rH = (self.residual(u, K, e) - self.residual(u, K, -e)) / (2 * e)
        du = -np.linalg.lstsq(J, rH, rcond=None)[0]
        n = len(u)
        gm = np.array([(self.site_m(u + e * np.eye(n)[i], K, 0) - self.site_m(u - e * np.eye(n)[i], K, 0)) / (2 * e)
                       for i in range(n)])
        return 1.0 / (gm @ du)
