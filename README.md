# TEM Project — Magnetic monopoles

Python simulations and report material for Israel Cupacán's TEM project at USFQ.

## Status
Simulation A integrates charge motion in a fixed magnetic monopole field. Simulation B numerically evaluates static electromagnetic field angular momentum. The report is a working draft: Parts 2 and 3 still require integration of the final numerical discussion and the actual LLM evaluation. Do not treat the draft as a reviewed final submission.

## Structure

| Path | Content |
| --- | --- |
| `notebooks/` | Google Colab notebooks for simulations A and B |
| `src/` | Documented Python simulation code and editable parameters |
| `scripts/reproduce.py` | Runs simulations and saves every figure/table |
| `figures/simulation_a/` | Trajectory, tolerance, conservation plots (PNG/PDF) |
| `figures/simulation_b/` | Four-panel field-integral convergence plot (PNG/PDF) |
| `results/` | Numerical tables (CSV) |
| `report/` | LaTeX draft and space for the final PDF |
| `docs/` | Numerical conventions and supporting documentation |
| `AI LOG.md` | Record of AI assistance, corrections and pending checks |

## Reproduce all figures locally

Use Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/reproduce.py
```

No display server is required. Figures are saved as PNG and PDF under `figures/`, and tables under `results/`. Existing generated files with the same names are overwritten. For one simulation:

```bash
python scripts/reproduce.py --simulation a
python scripts/reproduce.py --simulation b
```

Simulation A exports `figure_01` (trajectory/cone), `figure_02` (tolerance study), and `figure_03` (speed and angular-momentum diagnostics). Simulation B exports `figure_01` (components, resolution, cutoff and separation studies). The notebooks show these same plots inline.

## Google Colab

Open [Simulation A](https://colab.research.google.com/github/israelcup2410/TEM-Project/blob/main/notebooks/Simulation_A.ipynb) or [Simulation B](https://colab.research.google.com/github/israelcup2410/TEM-Project/blob/main/notebooks/Simulation_B.ipynb) in Colab and select **Runtime → Run all**. No local data files are required. Change parameters near the beginning of the code. To export all figures automatically in Colab, upload the repository ZIP, extract it, change into the repository directory and run:

```python
!python -m pip install -r requirements.txt
!python scripts/reproduce.py
```

This repository is public. You can also download and upload either notebook directly to Colab.

## Parameters and interpretation

A uses dimensionless units m=r0=v0=1, kappa=1.46, initial angle 78 degrees, t=0..5 and DOP853 with rtol=1e-4..1e-10, atol=1e-3*rtol. The target is J=r×v-kappa*rhat constant. Mechanical |L| is constant, but its direction changes. Conservation errors are maxima over the sampled output times, not rigorous continuous-time bounds.

B uses positive separations d=0.25,0.5,1,2,4 and reports L/kappa, whose theoretical value is (0,0,-1). Gauss--Legendre panels avoid sampling the source singularities without softening the fields. Separate resolution and cutoff studies distinguish quadrature error from the missing far-field tail. The common physical cutoff is enlarged to test separation independence. See the notebook and `docs/numerical_methods.md` for details.

The dependency file lists the required packages. `docs/validation.md` records the versions used for the initial reproduction check; small floating-point differences between environments are expected.

## Report and AI use

`report/report_draft.tex` preserves the supplied draft. It can be compiled with a standard LaTeX installation using `pdflatex` twice from `report/`. Compilation/pagination and the remaining theory corrections must be checked before submission. `AI LOG.md` is a summarized record of this conversation, not a verbatim transcript or an invented LLM experiment.
