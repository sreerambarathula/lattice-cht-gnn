# Module 2: Meshing — Session Run Log

Branch: `feature/gyroid-meshing`. Companion to `docs/module2-meshing-plan.md` (the design
doc reviewed before implementation).

## What was done

1. Explored Module 1 (`lattice/gyroid.py`, `LOGGING_CONVENTION.md`, existing tests) to
   match style and conventions.
2. Surveyed OpenFOAM 14's own tutorials (`heatedDuct`, `shellAndTubeHeatExchanger`,
   `annularThermalMixer`, `DTCHullProp`) to base the `blockMesh` / `snappyHexMesh` /
   `splitMeshRegions` approach on proven patterns rather than inventing one.
3. Wrote the design doc, `docs/module2-meshing-plan.md`, and got it reviewed.
4. Implemented `src/lattice_cht_gnn/cfd/mesh.py` (the `mesh_gyroid_case` wrapper) and
   `tests/cfd/test_mesh.py`, matching the plan doc exactly.
5. Ran the full pipeline end-to-end against Module 1's own test fixture (porosity 0.8,
   5 mm cube, `unit_cell_size_mm=5.0`, `resolution_per_cell=16`) and inspected the real
   `checkMesh` logs, not just the pass/fail exit code.

**Environment note**: the `lattice-cht-gnn` conda env from `environment.yml` doesn't
exist yet in this Codespace. Rather than build the full PyTorch/PyG env (not needed for
meshing work), I pip-installed just `trimesh`, `scikit-image`, `numpy`, `pytest`, and the
package itself (`pip install -e .`) into the default Python to validate this module.
You'll still want to run the real `conda env create -f environment.yml` before Module 3
touches `gnn/`.

All 4 tests in the suite pass (`pytest -v`), including Module 1's pre-existing ones.

## checkMesh results (porosity 0.8, 5 mm cube test case)

| Region | Cells | Max non-orthogonality (limit 65) | Max skewness (limit 4) | checkMesh verdict |
| --- | --- | --- | --- | --- |
| solid | 752 | 63.8 | 3.37 | OK, but see issue 2 below |
| fluid | 6940 | 58.6 | 4.06 | **Failed 1 check** (1 highly skewed face) |

Overall `MeshResult.success = False` — driven entirely by the single skewed face in the
fluid region above.

## Two flagged issues

**1. Fluid region fails checkMesh on skewness, narrowly.** One face measures 4.06
against the 4.0 threshold; non-orthogonality (58.6/65) and every other check pass
comfortably. This is a plausible, close-to-passing result for a v1 attempt at refinement
level 1 with no boundary layers — a reasonable next lever is bumping the surface
refinement level or the background resolution near that face, not a sign the approach is
wrong.

**2. Solid lattice is topologically disconnected.** `checkMesh -region solid` reports 2
separate regions with no shared face ("the mesh has multiple regions which are not
connected by any face"). This is a real geometric property of a *single* unit cell at
porosity 0.8 (inherited from Module 1's STL), not a meshing bug — but it matters for CHT:
a disconnected solid can't conduct heat between its two islands. Worth keeping in mind
for Module 3 case setup, or revisiting block size / porosity for the eventual training
dataset (e.g. multiple unit cells per block may be needed for a connected lattice).

## Follow-up: is the disconnected-solid issue porosity-specific?

Before touching any `snappyHexMesh` settings, checked whether issue 2 (disconnected
solid) is inherent to a single gyroid unit cell, or specific to porosity 0.8. Ran
`mesh_gyroid_case` unchanged (same `unit_cell_size_mm=5.0`, same 5 mm block, same
`background_cell_size_mm=5/8`, same refinement level 1) against a freshly generated
porosity=0.7 STL — no settings changed.

| Region | Cells | Max non-orthogonality (limit 65) | Max skewness (limit 4) | checkMesh verdict | Number of regions |
| --- | --- | --- | --- | --- | --- |
| solid | 1156 | 55.9 | 3.76 | OK | **1 (connected)** |
| fluid | 8188 | 64.3 | 3.47 | OK | **1 (connected)** |

At porosity 0.7, both regions pass every check *and* both are single connected regions —
`checkMesh` reports `Number of regions: 1 (OK).` for solid, where the porosity=0.8 case
reported 2 disconnected islands.

**Conclusion: this confirms issue 2 is a geometry/porosity property, not a meshing
artifact.** At a single unit cell, porosity 0.8 leaves too little solid material for the
gyroid's minimal-surface network to stay connected across the block; 0.7 has enough. This
also happens to bring the fluid region's skewness comfortably under threshold (3.47 vs.
the 0.8 case's failing 4.06) without any mesh-settings change at all — circumstantial
support that the 0.8 case's near-threshold skewness may be a symptom of the same
thin/pinched solid struts, not an unrelated refinement issue.

This changes the shape of "iterate on mesh quality": the more fundamental fix may be
porosity/block-size choice (for connectivity), with mesh-settings tuning (refinement
level, background resolution) as a secondary lever for skewness — rather than the other
way around.

## Commit / next-step question

Nothing is committed yet on `feature/gyroid-meshing`. Options:

- **Commit as-is** (porosity=0.8 test case, with both flagged issues documented).
- **Switch the test fixture to porosity=0.7** before committing, since it's both
  topologically connected and passes checkMesh cleanly with zero settings changes —
  arguably a more representative "this pipeline works" v1 case.
- **Iterate on mesh quality settings** for the porosity=0.8 case specifically (bump
  `surface_refinement_level`, shrink `background_cell_size_mm`), if there's a reason to
  keep testing at 0.8 (e.g. matching Module 1's existing test fixture) rather than
  switching porosity.

Which would you like?
