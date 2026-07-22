# Module 2: Meshing — Planned Approach

Goal: take a gyroid STL from Module 1 (`lattice/gyroid.py`) and produce an OpenFOAM-ready
mesh with two coupled regions — solid lattice and surrounding/interstitial fluid — for
later use with `chtMultiRegionFoam`.

v1 scope, in order: `blockMesh` → `snappyHexMesh` → `splitMeshRegions -cellZones` →
`checkMesh` per region, driven by a Python wrapper (`cfd/mesh.py`) that follows
`LOGGING_CONVENTION.md`.

Explicitly out of scope for v1: boundary layers (`addLayers`), tuned/finest mesh quality,
and any solver/case setup (fields, BCs) — those come later.

## Reference tutorials consulted

OpenFOAM 14's own tutorials were used to validate this isn't a bespoke pattern:

- `$FOAM_TUTORIALS/multiRegion/CHT/heatedDuct` — single background block, `snappyHexMesh`
  assigns a cellZone to an internal region via a pure zone-tagging `refinementSurfaces`
  entry (no `patchInfo`), then `splitMeshRegions -cellZones all -defaultRegion fluid`.
- `$FOAM_TUTORIALS/multiRegion/CHT/shellAndTubeHeatExchanger` (`Allmesh.noLayers`) — same
  `blockMesh` → `snappyHexMesh` → `splitMeshRegions -cellZones all -defaultRegion solid`
  sequence, no layers.
- `$FOAM_TUTORIALS/fluid/annularThermalMixer`, `incompressibleVoF/DTCHullProp` — confirm
  `mode inside;` works without an explicit `insidePoint` for a single closed, watertight
  STL (which is what Module 1 guarantees).

## blockMesh: background mesh dimensions

The background block is **not** an exact fit to `block_dims_mm`. It's padded on every
side by `domain_padding_cells * background_cell_size_mm` (default `domain_padding_cells
= 2`):

```
lo = (-pad, -pad, -pad)
hi = (block_dims_mm[i] + pad for i in x,y,z)
```

Reasons for padding, both from Module 1's own documented caveats:

1. `generate_gyroid_tpms`'s docstring notes the STL can bulge up to ~1 voxel beyond
   `block_dims_mm`. An exact-fit background block risks the STL poking through the
   domain wall.
2. More importantly: Module 1's marching-cubes extraction *caps* the gyroid surface with
   flat triangles exactly at the block boundary. Without padding, those flat cap faces
   would be geometrically coincident with the background mesh's own outer wall —
   `snappyHexMesh`'s classic "surface coincident with domain boundary" failure mode
   (ambiguous inside/outside, bad snapping). Padding pushes the caps fully interior.

Single hex block, cell counts derived from `background_cell_size_mm`:

```
n_cells[i] = round((block_dims_mm[i] + 2*pad) / background_cell_size_mm)
```

`background_cell_size_mm` is a required parameter of the wrapper (not hardcoded) —
the caller sizes it relative to `unit_cell_size_mm`. Planned test value:
`unit_cell_size_mm / 8`.

The background block's outer boundary is written as a single `defaultPatch` (name
`domain`, type `patch`) — no per-face inlet/outlet/wall split yet; that's a Module 3
(case setup) concern.

## snappyHexMesh settings

`castellatedMesh on; snap on; addLayers off;` (layers deferred, see above).

Base settings (`maxLocalCells`, `nCellsBetweenLevels`, `resolveFeatureAngle`,
`snapControls`, `meshQualityControls` thresholds) are inherited via
`#includeEtc "caseDicts/mesh/generation/snappyHexMeshDict.cfg"`, the same mechanism the
tutorials above use — stock OpenFOAM defaults, nothing custom invented for v1
(`maxNonOrtho 65`, `maxInternalSkewness 4`, `nCellsBetweenLevels 3`, `resolveFeatureAngle
30`, `implicitFeatureSnap true`). We only override what we need on top of that include.

**Surface refinement**: one `refinementSurfaces` entry for the gyroid STL:

```
<stl_stem>
{
    level    (1 1);
    faceZone solid;
    cellZone solid;
    mode     inside;
}
```

Level `(1 1)` — a single modest refinement level at the interface (one extra
castellation level on top of the background resolution), not the finest possible level,
per the "get something working first" instruction. `mode inside` needs no `insidePoint`
because Module 1 guarantees a watertight, closed, correctly-oriented STL.

**Feature edge detection**: none explicit for v1 — no `surfaceFeatureExtract` /
`.eMesh` file, relying on the inherited `implicitFeatureSnap true` from the stock cfg.
The gyroid surface is smooth (no hard edges) except where it meets the flat block-cap
faces; with padding those caps are interior, and implicit feature snapping plus the
default `resolveFeatureAngle 30` should resolve that intersection adequately for v1. If
iteration shows bad snapping there, explicit feature extraction on the STL is the first
thing to add.

**Global `insidePoint`**: since the only `refinementSurfaces` entry has no `patchInfo`,
it's a pure cellZone-tagging surface and does not participate in snappyHexMesh's
outside-cell deletion — deletion is governed only by the background block's own closed
boundary, which already bounds the entire kept region. So `insidePoint` just needs to be
any point inside the padded domain that isn't exactly on the gyroid's implicit-surface
zero-crossing. Chosen as the domain's geometric center, offset by deliberately
asymmetric fractions of one background cell in each axis, to avoid landing exactly on a
symmetric point of the gyroid field for cube-like block/unit-cell combinations.

## splitMeshRegions

```
splitMeshRegions -cellZones all -defaultRegion fluid
```

Cells tagged into the `solid` cellZone become region `solid`; everything else becomes
region `fluid`. This auto-generates a coupled `solid_to_fluid` / `fluid_to_solid`
patch pair at the interface — no separate interface STL or explicit `faceZone`-driven
patch definition needed, matching the tutorial pattern.

After splitting, the wrapper verifies both `constant/solid/polyMesh` and
`constant/fluid/polyMesh` exist before proceeding to `checkMesh`, raising a clear error
(rather than a cryptic `checkMesh` crash) if `snappyHexMesh` failed to tag any cells into
the `solid` zone.

## checkMesh

Run once per region: `checkMesh -region solid`, `checkMesh -region fluid`. Full
stdout/stderr captured to `log.checkMesh.<region>` in the case directory. Parsed via
regex for the specific numbers, not just a pass/fail flag:

- `Mesh non-orthogonality Max: X average: Y`
- `Max skewness = Z`
- cell count (`cells:` line in the mesh stats block)
- terminal `Mesh OK.` vs `Failed N mesh checks.`

These are logged at INFO per `LOGGING_CONVENTION.md` and returned in a
`RegionCheckResult` dataclass (`region`, `n_cells`, `max_non_orthogonality`,
`max_skewness`, `mesh_ok`, `n_failed_checks`).

## Python wrapper (`cfd/mesh.py`)

```
mesh_gyroid_case(
    stl_path, block_dims_mm, case_dir,
    background_cell_size_mm,
    surface_refinement_level=1,
    domain_padding_cells=2.0,
) -> MeshResult
```

Builds the case (`controlDict`, generated `blockMeshDict` / `snappyHexMeshDict` /
`meshQualityDict`, STL copied into `constant/triSurface/`), drives the four stages via
`subprocess.run`, and follows `LOGGING_CONVENTION.md`: INFO at each stage start with
params, stdout/stderr captured to per-stage log files, ERROR + `FAILED: <reason>` raised
as `MeshGenerationError` on a nonzero exit or a `FOAM FATAL ERROR` in output from
`blockMesh`/`snappyHexMesh`/`splitMeshRegions`.

`checkMesh` reporting a quality failure (e.g. skewness over threshold) is **not** treated
as a pipeline error — it's an expected, informative outcome for a first attempt at a hard
geometry. It's surfaced via `MeshResult.success: bool` and the per-region numbers, not by
raising. Final `SUCCESS`/`FAILED` is still logged as the last line, per convention.

Raises `MeshGenerationError` up front if any of `blockMesh`, `snappyHexMesh`,
`splitMeshRegions`, `checkMesh` aren't found on `PATH` — the wrapper assumes OpenFOAM's
`etc/bashrc` is already sourced in the calling shell and doesn't attempt to source it
itself.

## Test plan

`tests/cfd/test_mesh.py`: reuse Module 1's test fixture exactly — porosity 0.8, 5mm cube,
`unit_cell_size_mm=5.0`, `resolution_per_cell=16` — generate the STL, then run
`mesh_gyroid_case` with `background_cell_size_mm=unit_cell_size_mm/8`. Assert both regions
exist with nonzero cells and that `checkMesh` produced real numbers. Deliberately **not**
asserting `result.success is True` — this is a hard geometry and the test's job is to
prove the pipeline runs end-to-end and reports honest metrics, not that v1 quality is
good. Skipped automatically if OpenFOAM isn't on `PATH`, so the suite stays portable
outside an OpenFOAM-provisioned environment.
