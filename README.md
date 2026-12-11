# cvm-cube

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25098722.svg)](https://doi.org/10.5281/zenodo.25098722)

Kikuchi's cluster variation method (CVM) for the Ising model in three
dimensions with polyhedral basic clusters, solved through the factorization
of the cluster probability over its subclusters. This is the 3D continuation
of [cvm-plaquette](https://github.com/karaul/cvm-plaquette)
(arXiv:2612.06364). The note is in [`note/cvm_cube.pdf`](note/cvm_cube.pdf).

| lattice | z | basic cluster | unknowns | kT_c/J (CVM) | best estimate | error | pair approx. |
|---|---|---|---|---|---|---|---|
| diamond | 4 | adamantane cage | 13 hexagon classes + 7 multipliers | 2.7337 | 2.7043 | 1.1% | 6.7% |
| simple cubic | 6 | 2×2×2 cube | 6 face classes (4 at h = 0) | 4.5810 | 4.5115 | 1.5% | 9.3% |
| fcc | 12 | tetrahedron | 2 pair factors | 10.0254 | 9.7971 | 2.3% | 12.0% |

Cube: `P_cube = exp(-βE) · Π_6 f^(1/2) · Π_12 y^(-1/4) · Π_8 x^(1/8) / Z`.
Its free energy reproduces the exact low-temperature series of the simple
cubic lattice through `u^14 = exp(-56 J/kT)`.

## Install and run

```
pip install -e .[figures,test]
python -m pytest -q tests            # 9 tests, a few seconds
python scripts/table_Tc.py           # critical temperatures, incl. the planar rings
python scripts/lowT_series.py        # low-temperature series of the cube, 300 digits
python scripts/make_figure.py        # note/fig_magnetization.pdf
python scripts/diamond_regions.py    # Moebius weights of the adamantane CVM
```

```python
from cvm_cube import cube
A = cube()
lw, err = A.solve(K=0.25, H=0.01)     # K = J/kT, H = h/kT
print(A.observables(lw, 0.25, 0.01)["m"])
```

## Citation

E. V. Votyakov, *cvm-cube: polyhedral cluster variation method in three
dimensions*, Zenodo (2026), https://doi.org/10.5281/zenodo.25098722

See also `CITATION.cff`. MIT licence.
