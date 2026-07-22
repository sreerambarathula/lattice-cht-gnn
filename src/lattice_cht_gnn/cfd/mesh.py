"""OpenFOAM meshing pipeline: gyroid STL -> coupled solid/fluid region mesh.

Takes a watertight gyroid STL (as produced by `lattice.gyroid.generate_gyroid_tpms`)
and drives blockMesh -> snappyHexMesh -> splitMeshRegions -> checkMesh to produce an
OpenFOAM case with two coupled regions ("solid" for the lattice, "fluid" for the void),
ready for a later chtMultiRegionFoam case setup. This is a v1 scope: modest, fixed
refinement (not the finest possible) and no boundary layers (`addLayers off`) - the
goal is a working, debuggable pipeline, not final mesh quality.

Known caveats:

1. The background block is padded by `domain_padding_cells * background_cell_size_mm`
   beyond `block_dims_mm` on every side. Without this, the gyroid STL's flat "cap"
   faces (where Module 1's marching-cubes extraction closes the surface at the block
   boundary) would be coincident with the background mesh's outer wall - an ambiguous
   inside/outside configuration that is a known snappyHexMesh failure mode. Padding
   also absorbs the up-to-one-voxel bulge documented in `gyroid.generate_gyroid_tpms`,
   and gives the fluid region literal surrounding space around the lattice block.
2. This module assumes OpenFOAM's environment (`etc/bashrc`) is already sourced in the
   calling shell - it does not source it itself. It raises `MeshGenerationError` if the
   required executables are not on PATH rather than silently failing partway through.
"""
from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = ["mesh_gyroid_case", "MeshGenerationError", "MeshResult", "RegionCheckResult"]

_REQUIRED_EXECUTABLES = ("blockMesh", "snappyHexMesh", "splitMeshRegions", "checkMesh")

_SOLID_ZONE_NAME = "solid"
_FLUID_REGION_NAME = "fluid"

# Deliberately asymmetric fractions of one background cell, added to the domain's
# geometric center to pick the snappyHexMesh `insidePoint`. A point placed exactly on
# the block's center could land exactly on the gyroid implicit surface's symmetric
# zero-crossing for some block/unit-cell combinations; the offset avoids that without
# needing to reason about the field per case.
_INSIDE_POINT_OFFSET_FRACTIONS = (0.37, -0.21, 0.13)


class MeshGenerationError(RuntimeError):
    """Raised when a meshing stage fails or required OpenFOAM executables are missing."""


@dataclass(frozen=True)
class RegionCheckResult:
    """checkMesh results for one region, parsed from its captured stdout."""

    region: str
    n_cells: int
    max_non_orthogonality: float
    max_skewness: float
    n_connected_components: int
    mesh_ok: bool
    n_failed_checks: int


@dataclass(frozen=True)
class MeshResult:
    """Outcome of the full blockMesh -> snappyHexMesh -> splitMeshRegions -> checkMesh
    pipeline for one gyroid case."""

    case_dir: Path
    regions: tuple[RegionCheckResult, ...]
    success: bool


def _require_openfoam_on_path() -> None:
    missing = [exe for exe in _REQUIRED_EXECUTABLES if shutil.which(exe) is None]
    if missing:
        msg = (
            f"required OpenFOAM executables not found on PATH: {missing}. "
            "Source OpenFOAM's etc/bashrc in the calling shell before running this pipeline."
        )
        logger.error("FAILED: %s", msg)
        raise MeshGenerationError(msg)


def _foam_header(object_name: str, class_name: str = "dictionary") -> str:
    return (
        "FoamFile\n"
        "{\n"
        "    format      ascii;\n"
        f"    class       {class_name};\n"
        f"    object      {object_name};\n"
        "}\n"
    )


def _write_control_dict(system_dir: Path) -> None:
    content = _foam_header("controlDict") + (
        "\n"
        "application     chtMultiRegionFoam;\n"
        "startFrom       startTime;\n"
        "startTime       0;\n"
        "stopAt          endTime;\n"
        "endTime         1;\n"
        "deltaT          1;\n"
        "writeControl    timeStep;\n"
        "writeInterval   1;\n"
    )
    (system_dir / "controlDict").write_text(content)


def _write_mesh_quality_dict(system_dir: Path) -> None:
    # Stock OpenFOAM defaults (caseDicts/mesh/generation/meshQualityDict.cfg) -
    # snappyHexMeshDict's #includeEtc references this file, so it must exist in the
    # case even though we don't override any of the values.
    content = (
        "maxNonOrtho       65;\n"
        "\n"
        "maxBoundarySkewness 20;\n"
        "\n"
        "maxInternalSkewness 4;\n"
        "\n"
        "maxConcave        80;\n"
        "\n"
        "minVol            -1e30;\n"
        "\n"
        "minTetQuality     -1e30;\n"
        "\n"
        "minTwist          0.02;\n"
        "\n"
        "minDeterminant    0.001;\n"
        "\n"
        "minFaceWeight     0.05;\n"
        "\n"
        "minVolRatio       0.01;\n"
        "\n"
        "nSmoothScale      4;\n"
        "\n"
        "errorReduction    0.75;\n"
        "\n"
        "relaxed\n"
        "{\n"
        "    maxNonOrtho       75;\n"
        "}\n"
    )
    (system_dir / "meshQualityDict").write_text(content)


def _write_block_mesh_dict(
    system_dir: Path,
    block_dims_mm: tuple[float, float, float],
    background_cell_size_mm: float,
    padding_mm: float,
) -> tuple[float, float, float]:
    """Write a single-block hex background mesh spanning block_dims_mm plus padding
    on every side. Returns the padded domain's (x, y, z) extents."""
    lo = (-padding_mm, -padding_mm, -padding_mm)
    hi = tuple(d + padding_mm for d in block_dims_mm)
    extents = tuple(hi[i] - lo[i] for i in range(3))
    n_cells = tuple(max(1, round(extents[i] / background_cell_size_mm)) for i in range(3))

    vertices = [
        (lo[0], lo[1], lo[2]),
        (hi[0], lo[1], lo[2]),
        (hi[0], hi[1], lo[2]),
        (lo[0], hi[1], lo[2]),
        (lo[0], lo[1], hi[2]),
        (hi[0], lo[1], hi[2]),
        (hi[0], hi[1], hi[2]),
        (lo[0], hi[1], hi[2]),
    ]
    vertices_str = "\n".join(f"    ({v[0]:.6f} {v[1]:.6f} {v[2]:.6f})" for v in vertices)

    content = _foam_header("blockMeshDict") + (
        "\n"
        "scale 1;\n"
        "\n"
        "vertices\n(\n"
        f"{vertices_str}\n"
        ");\n"
        "\n"
        "blocks\n(\n"
        f"    hex (0 1 2 3 4 5 6 7) ({n_cells[0]} {n_cells[1]} {n_cells[2]}) simpleGrading (1 1 1)\n"
        ");\n"
        "\n"
        "edges ();\n"
        "\n"
        "defaultPatch\n"
        "{\n"
        "    name    domain;\n"
        "    type    patch;\n"
        "}\n"
        "\n"
        "boundary ();\n"
    )
    (system_dir / "blockMeshDict").write_text(content)
    return extents


def _write_snappy_hex_mesh_dict(
    system_dir: Path,
    stl_filename: str,
    surface_refinement_level: int,
    inside_point: tuple[float, float, float],
) -> None:
    stl_stem = Path(stl_filename).stem
    content = _foam_header("snappyHexMeshDict") + (
        "\n"
        '#includeEtc "caseDicts/mesh/generation/snappyHexMeshDict.cfg"\n'
        "\n"
        "castellatedMesh true;\n"
        "snap            true;\n"
        "addLayers       false;\n"
        "\n"
        "geometry\n"
        "{\n"
        f"    {stl_stem}\n"
        "    {\n"
        "        type triSurface;\n"
        f'        file "{stl_filename}";\n'
        "    }\n"
        "};\n"
        "\n"
        "castellatedMeshControls\n"
        "{\n"
        "    refinementSurfaces\n"
        "    {\n"
        f"        {stl_stem}\n"
        "        {\n"
        f"            level    ({surface_refinement_level} {surface_refinement_level});\n"
        f"            faceZone {_SOLID_ZONE_NAME};\n"
        f"            cellZone {_SOLID_ZONE_NAME};\n"
        "            mode     inside;\n"
        "        }\n"
        "    }\n"
        "\n"
        f"    insidePoint ({inside_point[0]:.6f} {inside_point[1]:.6f} {inside_point[2]:.6f});\n"
        "}\n"
    )
    (system_dir / "snappyHexMeshDict").write_text(content)


def _run_stage(name: str, cmd: list[str], case_dir: Path) -> str:
    logger.info("Running %s: %s", name, " ".join(cmd))
    result = subprocess.run(cmd, cwd=case_dir, capture_output=True, text=True)
    output = result.stdout + result.stderr
    log_path = case_dir / f"log.{name}"
    log_path.write_text(output)

    failed = result.returncode != 0 or "FOAM FATAL ERROR" in output
    if failed:
        tail = "\n".join(output.splitlines()[-30:])
        msg = f"{name} failed (exit {result.returncode}); log tail:\n{tail}"
        logger.error("FAILED: %s", msg)
        raise MeshGenerationError(msg)

    logger.info("%s completed, log written to %s", name, log_path)
    return output


_NON_ORTHO_RE = re.compile(r"Mesh non-orthogonality Max:\s*([\d.eE+-]+)\s*average:\s*([\d.eE+-]+)")
_SKEWNESS_RE = re.compile(r"Max skewness\s*=\s*([\d.eE+-]+)")
_CELLS_RE = re.compile(r"^\s*cells:\s*(\d+)", re.MULTILINE)
_FAILED_CHECKS_RE = re.compile(r"Failed (\d+) mesh checks")
_N_REGIONS_RE = re.compile(r"Number of regions:\s*(\d+)")


def _parse_check_mesh(region: str, output: str) -> RegionCheckResult:
    cells_match = _CELLS_RE.search(output)
    non_ortho_match = _NON_ORTHO_RE.search(output)
    skewness_match = _SKEWNESS_RE.search(output)
    failed_match = _FAILED_CHECKS_RE.search(output)
    n_regions_match = _N_REGIONS_RE.search(output)

    if not (cells_match and non_ortho_match and skewness_match and n_regions_match):
        msg = f"could not parse checkMesh output for region '{region}'"
        logger.error("FAILED: %s", msg)
        raise MeshGenerationError(msg)

    n_connected_components = int(n_regions_match.group(1))
    # checkMesh itself only *warns* ("*Number of regions: N") on a multi-region mesh and
    # still prints "Mesh OK." - it treats topological connectivity as informational, not
    # a quality failure. For a CHT region that's not good enough: a solid split into
    # disconnected islands can't conduct heat between them, so we fold connectivity into
    # our own mesh_ok on top of checkMesh's verdict.
    mesh_ok = "Mesh OK." in output and n_connected_components == 1

    result = RegionCheckResult(
        region=region,
        n_cells=int(cells_match.group(1)),
        max_non_orthogonality=float(non_ortho_match.group(1)),
        max_skewness=float(skewness_match.group(1)),
        n_connected_components=n_connected_components,
        mesh_ok=mesh_ok,
        n_failed_checks=int(failed_match.group(1)) if failed_match else 0,
    )
    logger.info(
        "checkMesh region=%s: cells=%d max_non_orthogonality=%.3f max_skewness=%.3f "
        "n_connected_components=%d mesh_ok=%s",
        result.region, result.n_cells, result.max_non_orthogonality,
        result.max_skewness, result.n_connected_components, result.mesh_ok,
    )
    return result


def mesh_gyroid_case(
    stl_path: str | Path,
    block_dims_mm: tuple[float, float, float],
    case_dir: str | Path,
    background_cell_size_mm: float,
    surface_refinement_level: int = 1,
    domain_padding_cells: float = 2.0,
) -> MeshResult:
    """Build a two-region (solid lattice / fluid void) OpenFOAM mesh from a gyroid STL.

    Args:
        stl_path: path to a watertight gyroid STL (e.g. from `generate_gyroid_tpms`).
        block_dims_mm: overall (x, y, z) dimensions of the lattice block the STL was
            generated with, in mm.
        case_dir: destination OpenFOAM case directory (created if missing).
        background_cell_size_mm: blockMesh background hex cell edge length, in mm.
        surface_refinement_level: snappyHexMesh castellation refinement level applied
            at the gyroid surface, on top of the background resolution. v1 uses a
            single modest level, not the finest possible.
        domain_padding_cells: background mesh is padded by this many
            `background_cell_size_mm`-sized cells beyond block_dims_mm on every side,
            so the STL's block-boundary cap faces end up interior to the domain
            rather than coincident with the outer mesh boundary.

    Returns:
        A `MeshResult` with per-region checkMesh metrics and overall success.

    Raises:
        MeshGenerationError: if OpenFOAM executables are missing, or any meshing
            stage fails.
    """
    stl_path = Path(stl_path)
    case_dir = Path(case_dir)
    logger.info(
        "Meshing gyroid case: stl_path=%s, block_dims_mm=%s, case_dir=%s, "
        "background_cell_size_mm=%.4f, surface_refinement_level=%d, domain_padding_cells=%.2f",
        stl_path, block_dims_mm, case_dir, background_cell_size_mm,
        surface_refinement_level, domain_padding_cells,
    )

    _require_openfoam_on_path()

    system_dir = case_dir / "system"
    triSurface_dir = case_dir / "constant" / "triSurface"
    system_dir.mkdir(parents=True, exist_ok=True)
    triSurface_dir.mkdir(parents=True, exist_ok=True)

    stl_dest = triSurface_dir / stl_path.name
    shutil.copyfile(stl_path, stl_dest)
    logger.info("Copied STL to %s", stl_dest)

    logger.info("Step 1/5: writing case dictionaries")
    _write_control_dict(system_dir)
    _write_mesh_quality_dict(system_dir)
    padding_mm = domain_padding_cells * background_cell_size_mm
    extents = _write_block_mesh_dict(system_dir, block_dims_mm, background_cell_size_mm, padding_mm)
    inside_point = tuple(
        extents[i] / 2.0 - padding_mm + _INSIDE_POINT_OFFSET_FRACTIONS[i] * background_cell_size_mm
        for i in range(3)
    )
    _write_snappy_hex_mesh_dict(system_dir, stl_dest.name, surface_refinement_level, inside_point)

    logger.info("Step 2/5: blockMesh")
    _run_stage("blockMesh", ["blockMesh"], case_dir)

    logger.info("Step 3/5: snappyHexMesh")
    _run_stage("snappyHexMesh", ["snappyHexMesh"], case_dir)

    logger.info("Step 4/5: splitMeshRegions")
    _run_stage(
        "splitMeshRegions",
        ["splitMeshRegions", "-cellZones", "all", "-defaultRegion", _FLUID_REGION_NAME],
        case_dir,
    )

    region_names = (_SOLID_ZONE_NAME, _FLUID_REGION_NAME)
    for region in region_names:
        if not (case_dir / "constant" / region / "polyMesh").is_dir():
            msg = f"splitMeshRegions did not produce region '{region}' - snappyHexMesh likely failed to tag any cells into the '{_SOLID_ZONE_NAME}' cellZone"
            logger.error("FAILED: %s", msg)
            raise MeshGenerationError(msg)

    logger.info("Step 5/5: checkMesh per region")
    results = []
    for region in region_names:
        output = _run_stage(f"checkMesh.{region}", ["checkMesh", "-region", region], case_dir)
        results.append(_parse_check_mesh(region, output))

    success = all(r.mesh_ok for r in results)
    logger.info("Mesh check summary: %s", "SUCCESS" if success else "FAILED")
    if not success:
        failing = [r.region for r in results if not r.mesh_ok]
        logger.error("FAILED: checkMesh reported failures in region(s): %s", failing)
    else:
        logger.info("SUCCESS")

    return MeshResult(case_dir=case_dir, regions=tuple(results), success=success)
