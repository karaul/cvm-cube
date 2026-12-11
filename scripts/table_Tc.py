"""Critical temperatures: pair (Bethe) approximation, this CVM, exact/MC."""
import sys, os, warnings
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")
import numpy as np
from cvm_cube import *

ref = {  # exact (2D) or best Monte Carlo / series (3D): K_c = J/kT_c
    "honeycomb": 0.658479, "square": 0.440687, "triangular": 0.274653,
    "simple cubic": 0.2216546, "fcc": 0.1020707, "diamond": 0.369775,
}
rows = [
    ("honeycomb", 3, "hexagon", Kc_factor(hexagon(), 0.6, 0.65)),
    ("square", 4, "2x2", Kc_factor(square_plaquette(), 0.40, 0.42)),
    ("triangular", 6, "triangle", Kc_factor(triangle(), 0.25, 0.26)),
    ("diamond", 4, "adamantane", Kc_cage(CageSolver(adamantane()), 0.36, 0.37)),
    ("simple cubic", 6, "2x2x2 cube", Kc_factor(cube(), 0.21, 0.225)),
    ("fcc", 12, "tetrahedron", Kc_factor(tetrahedron(), 0.095, 0.105)),
]
print(f"{'lattice':13s} {'z':>2s} {'cluster':11s} {'Tc pair':>8s} {'Tc CVM':>8s} {'Tc ref':>8s} {'err CVM':>8s} {'err pair':>8s}")
for name, z, cl, Kc in rows:
    Kb = 0.5 * np.log(z / (z - 2))
    Tb, Tc, Tr = 1 / Kb, 1 / Kc, 1 / ref[name]
    print(f"{name:13s} {z:2d} {cl:11s} {Tb:8.4f} {Tc:8.4f} {Tr:8.4f} {100*(Tc/Tr-1):7.2f}% {100*(Tb/Tr-1):7.2f}%")
