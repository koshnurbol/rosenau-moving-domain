# Rosenau equation in a moving domain

Reproducibility code for the manuscript

> **The Rosenau Equation in a Noncylindrical Domain: Quintic B-spline
> Galerkin Approximation and Error Estimates**
>
> Nurbol Koshkarbayev

This repository implements a quintic B-spline Galerkin method for the Rosenau
equation on a one-dimensional moving interval. Time integration uses a
linearized Crank--Nicolson method with Rubin--Graves extrapolation.

The programs reproduce the convergence tables, energy experiments, and all
three figures reported in the manuscript.

Repository: <https://github.com/koshnurbol/rosenau-moving-domain>

## Contents

| Path | Purpose |
| --- | --- |
| `experiments.py` | Solver and all numerical experiment suites |
| `make_figures.py` | Generates the moving-domain and energy figures |
| `make_fig3d.py` | Generates the three solution surfaces |
| `requirements.txt` | Python dependencies |
| `tests/test_smoke.py` | Lightweight automated checks |
| `CITATION.cff` | Citation metadata for GitHub and Zenodo |
| `LICENSE` | MIT software license |

## Requirements

- Python 3.10 or newer
- NumPy 2.0 or newer
- SciPy 1.13 or newer
- Matplotlib 3.8 or newer

## Installation

Clone the repository and enter its directory:

```bash
git clone https://github.com/koshnurbol/rosenau-moving-domain.git
cd rosenau-moving-domain
```

Create an isolated Python environment:

```bash
python -m venv .venv
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Quick verification

Run the smoke tests:

```bash
python -m unittest discover -s tests -v
```

Expected result:

```text
Ran 3 tests
OK
```

The tests check the boundary-modified basis, a small manufactured-solution
calculation, and a short unforced energy evolution.

## Reproducing the numerical results

Display the command-line options:

```bash
python experiments.py --help
```

Run an individual suite:

```bash
python experiments.py --suite spatial
python experiments.py --suite temporal
python experiments.py --suite temporal-reference
python experiments.py --suite energy
python experiments.py --suite balance
```

The correspondence with the manuscript is:

| Manuscript output | Command |
| --- | --- |
| Tables 3, 6, and 7: spatial convergence | `python experiments.py --suite spatial` |
| Table 4: temporal convergence | `python experiments.py --suite temporal` |
| Table 5: same-mesh temporal comparison | `python experiments.py --suite temporal-reference` |
| Table 8: physical-energy evolution | `python experiments.py --suite energy` |
| Table 9: energy-balance residual | `python experiments.py --suite balance` |

The spatial suite uses 2,000 time steps by default. A shorter diagnostic run can
be requested explicitly:

```bash
python experiments.py --suite spatial --spatial-steps 100
```

## Reproducing the figures

Generate Figures 1 and 3:

```bash
python make_figures.py
```

This writes:

- `fig_domains.pdf`
- `fig_energy.pdf`

Generate Figure 2:

```bash
python make_fig3d.py
```

This writes `fig_solution3d.pdf`.

## Numerical implementation

- uniform mesh on the fixed reference interval `[0, 1]`;
- quintic B-splines modified to satisfy the homogeneous boundary conditions;
- 14-point elementwise Gauss--Legendre quadrature;
- banded direct solution with `scipy.linalg.solve_banded`;
- contracting (`H1`), expanding (`H2`), and mixed (`H3`) moving geometries.

No symbolic-algebra package is required. The manufactured source term is
evaluated from analytic derivatives of the prescribed exact solution.

## Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). GitHub uses
this file to display **Cite this repository**. A version-specific Zenodo DOI
will be added after release `v1.0.0` has been archived.

## License

The source code is released under the [MIT License](LICENSE).

## Author

- **Nurbol Koshkarbayev**
- Institute of Mathematics and Mathematical Modeling; SDU University
- ORCID: <https://orcid.org/0000-0003-2563-0693>
- Email: <koshkarbaev.nurbol@gmail.com>
