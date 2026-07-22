# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

GNN-based inverse design of arbitrary lattice topologies for conjugate heat transfer (CHT): OpenFOAM CFD dataset
generation, a graph neural network surrogate model, and an inverse design pipeline that searches lattice topology
space using the surrogate.

The repository was just scaffolded — the package layout below exists as empty stubs (`__init__.py` only). There is
no working lattice generator, CFD driver, GNN model, or inverse design logic yet. When implementing a piece, place
it in the corresponding subpackage rather than inventing a new top-level module.

## Environment setup

Managed with conda/mamba, using `environment.yml` at the repo root:

```
conda env create -f environment.yml
conda activate lattice-cht-gnn
```

This creates the `lattice-cht-gnn` conda env (Python 3.11, PyTorch, PyG, numpy/scipy/pandas/networkx, pytest) and
pip-installs this repo in editable mode (`pip install -e .`) so `lattice_cht_gnn` is importable without a separate
install step.

If the environment already exists and `environment.yml` changed:

```
conda env update -f environment.yml --prune
```

OpenFOAM itself is not a conda dependency — it must be installed/sourced separately (e.g. via the system package or
an OpenFOAM Docker image) and its environment (`etc/bashrc`) sourced before running any CFD dataset generation code.

### This Codespace

OpenFOAM 14 is installed here (`source /opt/openfoam14/etc/bashrc`, already added to `~/.bashrc`), so it's sourced
automatically in new shells.

The native Claude Code installer (`curl install.sh`) fails during auth in this Codespace — connection attempts time
out (`ETIMEDOUT`) against a different domain each retry (`api.anthropic.com`, `platform.claude.com`, `claude.ai`).
`npm install -g @anthropic-ai/claude-code` works fine instead. While diagnosing this we also applied an
`/etc/gai.conf` IPv4-preference fix, but the npm install turned out to be what actually fixed it — worth revisiting
that fix (or dropping it) if native install issues resurface.

## Common commands

Run from the repo root with the `lattice-cht-gnn` conda env active.

```
pytest                       # run the full test suite
pytest tests/test_foo.py     # run a single test file
pytest tests/test_foo.py::test_bar   # run a single test
pip install -e .             # reinstall package after changing pyproject.toml
```

## Known design-space constraints

- Single gyroid unit cells have a porosity-dependent solid connectivity limit. Confirmed
  via Module 2 meshing tests: porosity 0.7 (single 5mm unit cell) produces a fully
  connected solid region; porosity 0.8 (same cell) splits into 2 disconnected solid
  islands with no shared face - checkMesh-confirmed, not a meshing artifact. The actual
  connectivity threshold between 0.7-0.8 has not been pinned down.
- This matters for Module 4 (dataset generation): our originally planned porosity range
  (0.7-0.9, set in Module 1's `MIN_POROSITY`/`MAX_POROSITY`) includes porosity values
  that may produce physically disconnected solid regions at single-unit-cell block sizes
  - which is invalid for conjugate heat transfer (a disconnected solid can't conduct heat
  between its islands).
- Before Module 4 generates the real training dataset, this needs a decision: either
  (a) narrow the porosity range for single-cell blocks based on where the actual
  connectivity threshold sits, or (b) use multi-unit-cell blocks (e.g. 2x2x2 or larger)
  for higher porosities, which are more likely to stay globally connected even if a local
  pinch point occurs. Not yet decided - flag this explicitly when Module 4 planning
  starts.

## Architecture

Source lives under `src/lattice_cht_gnn/` (src-layout, installed via `pyproject.toml` /
`tool.setuptools.packages.find`). The package is split into four subpackages that correspond to pipeline stages:

- `lattice/` — generation and parameterization of lattice topologies (the design space being searched).
- `cfd/` — OpenFOAM case generation from a lattice topology and dataset extraction from simulation results. This is
  the bridge between a lattice design and labeled training data for the GNN.
- `gnn/` — the graph neural network surrogate model (built on PyTorch Geometric) that predicts CHT performance from
  a lattice's graph representation, trained on the `cfd/`-generated dataset.
- `inverse_design/` — search/optimization over `lattice/` topology space using the trained `gnn/` surrogate as a
  fast fitness/objective function, in place of running full OpenFOAM simulations for every candidate.

The intended data flow: `lattice` topology → `cfd` case + simulation → labeled dataset → `gnn` surrogate training →
`inverse_design` search loop that proposes new `lattice` topologies scored by the surrogate.

Tests live in `tests/`, mirroring the `src/lattice_cht_gnn/` structure as real modules are added.
