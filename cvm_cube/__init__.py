"""cvm_cube: Kikuchi CVM with polyhedral basic clusters in 3D
(cube on simple cubic, tetrahedron on fcc, adamantane cage on diamond),
solved through the subcluster factorization of the cluster probability."""
from .core import Approximation
from .lattices import cube, tetrahedron, adamantane, square_plaquette, triangle, hexagon
from .constrained import CageSolver
from .critical import Kc_factor, Kc_cage

__version__ = "0.1.1"
