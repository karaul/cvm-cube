"""Basic clusters: 2x2x2 cube (simple cubic, z=6), tetrahedron (fcc, z=12),
and the planar rings of arXiv:2612.06364 for cross-checks."""
import itertools
from .core import Approximation

D4 = [(0, 1, 2, 3), (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2),
      (3, 2, 1, 0), (0, 3, 2, 1), (1, 0, 3, 2), (2, 1, 0, 3)]
C2 = [(0, 1), (1, 0)]


def cube():
    """2x2x2 cube; site s = x + 2y + 4z. Per site: 1 cube, 3 faces, 3 bonds,
    1 site; Moebius weights +1, -1, +1, -1 -> c = -3 (faces), +3 (bonds),
    -1 (sites). Stationarity: P_cube = e^{-bE} prod_6 f^{1/2} prod_12 y^{-1/4}
    prod_8 x^{1/8}."""
    faces = []
    for axis in range(3):
        a, b = [d for d in range(3) if d != axis]
        for side in (0, 1):
            base = side << axis
            ring = [(0, 0), (1, 0), (1, 1), (0, 1)]
            faces.append(tuple(base + (i << a) + (j << b) for i, j in ring))
    bonds = [(s, s | (1 << d)) for s in range(8) for d in range(3) if not s & (1 << d)]
    types = [dict(name="face", copies=faces, c=-3),
             dict(name="bond", copies=bonds, c=+3),
             dict(name="site", copies=[(s,) for s in range(8)], c=-1)]
    return Approximation(8, bonds, NC=1, bond_share=4, site_share=8, types=types,
                         sym=D4, sub_of_top=[(0, 1), (0,)], z=6)


def tetrahedron():
    """fcc tetrahedron. Per site: 2 tetrahedra, 6 bonds, 1 site; Moebius
    weights +1, -1, +5 -> c = -6 (bonds), +5 (sites).
    Stationarity: P_tet = e^{-bE} prod_6 y^{1/2} prod_4 x^{-5/8}."""
    bonds = list(itertools.combinations(range(4), 2))
    types = [dict(name="bond", copies=bonds, c=-6),
             dict(name="site", copies=[(s,) for s in range(4)], c=+5)]
    return Approximation(4, bonds, NC=2, bond_share=2, site_share=8, types=types,
                         sym=C2, sub_of_top=[(0,)], z=12)


def square_plaquette():
    """2x2 plaquette on the square lattice (check against arXiv:2612.06364)."""
    bonds = [(0, 1), (1, 2), (2, 3), (3, 0)]
    types = [dict(name="bond", copies=bonds, c=-2),
             dict(name="site", copies=[(s,) for s in range(4)], c=+1)]
    return Approximation(4, bonds, NC=1, bond_share=2, site_share=4, types=types,
                         sym=C2, sub_of_top=[(0,)], z=4)


def triangle():
    """triangle on the triangular lattice (check)."""
    bonds = [(0, 1), (1, 2), (2, 0)]
    types = [dict(name="bond", copies=bonds, c=-3),
             dict(name="site", copies=[(s,) for s in range(3)], c=+1)]
    return Approximation(3, bonds, NC=2, bond_share=2, site_share=6, types=types,
                         sym=C2, sub_of_top=[(0,)], z=6)


D6 = [tuple((s * i + r) % 6 for i in range(6)) for r in range(6) for s in (1, -1)]


def adamantane():
    """Adamantane cage (10 sites, 4 chair hexagons) on the diamond lattice,
    z = 4. The closure of cage intersections (checked on a periodic box,
    scripts/diamond_regions.py) gives per site: 1 cage, 2 hexagons (-1 each),
    6 three-site chains (weight 0), 2 bonds (+1), 1 site (-1). Hence
    c = -2 (hexagons), +2 (bonds), -1 (sites), and
    P_cage = e^{-bE} prod_4 h^{1/2} prod_12 y^{-1/6} prod_10 x^{1/10} * (multiplier).

    The cage sites are not all equivalent (4 bridgeheads, 6 CH2), so the
    plain factor form of Approximation.solve does NOT give the CVM solution
    here: use constrained.CageSolver, which adds the Lagrange multiplier."""
    import numpy as np
    pts = [(1, 1, 1), (3, 3, 1), (3, 1, 3), (1, 3, 3),           # bridgeheads
           (0, 2, 2), (4, 2, 2), (2, 0, 2), (2, 4, 2), (2, 2, 0), (2, 2, 4)]
    bonds = [(i, j) for i in range(10) for j in range(i + 1, 10)
             if sum((a - b) ** 2 for a, b in zip(pts[i], pts[j])) == 3]
    nb = {i: [j for b in bonds for j in b if i in b and j != i] for i in range(10)}
    # 6-rings: cycles of length 6
    rings = set()
    def walk(path):
        if len(path) == 6:
            if path[0] in nb[path[-1]]:
                k = min(range(6), key=lambda t: path[t])
                r = path[k:] + path[:k]
                if r[1] > r[-1]:
                    r = [r[0]] + r[1:][::-1]
                rings.add(tuple(r))
            return
        for j in nb[path[-1]]:
            if j not in path:
                walk(path + [j])
    for s in range(10):
        walk([s])
    hexes = sorted(rings)
    assert len(bonds) == 12 and len(hexes) == 4, (len(bonds), len(hexes))
    types = [dict(name="hexagon", copies=hexes, c=-2),
             dict(name="bond", copies=bonds, c=+2),
             dict(name="site", copies=[(s,) for s in range(10)], c=-1)]
    return Approximation(10, bonds, NC=1, bond_share=6, site_share=10, types=types,
                         sym=D6, sub_of_top=[(0, 1), (0,)], z=4)


def hexagon():
    """hexagon on the honeycomb lattice (check against arXiv:2612.06364)."""
    bonds = [(i, (i + 1) % 6) for i in range(6)]
    types = [dict(name="bond", copies=bonds, c=-1.5),
             dict(name="site", copies=[(s,) for s in range(6)], c=+1)]
    # per site: 1/2 hexagon, 3/2 bonds, 1 site; Moebius: hex 1, bond -1, site +1
    return Approximation(6, bonds, NC=0.5, bond_share=2, site_share=3, types=types,
                         sym=C2, sub_of_top=[(0,)], z=3)
