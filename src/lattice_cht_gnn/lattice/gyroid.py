"""Parametric gyroid TPMS unit-cell generator.

Generates a solid-network gyroid triply periodic minimal surface (TPMS) lattice
as a watertight, mesh-ready surface, exported to STL. This is a v1 scope: only
the gyroid TPMS is supported, not arbitrary graph-topology lattices.

Known caveats (record these before generalizing past TPMS to arbitrary lattice
topologies, where they are easy to silently reintroduce):

1. Watertightness relies on a phase-offset retry (see `_PHASE_OFFSET_FRACTIONS`)
   that has been empirically validated across porosity 0.7-0.9, several block
   sizes, and resolution_per_cell 16-20, but is not mathematically proven to
   produce a manifold mesh for arbitrary inputs. `generate_gyroid_tpms` raises
   `GyroidGenerationError` if every attempt fails rather than silently emitting
   a bad mesh, but a caller sweeping far outside the validated ranges could
   still hit a case where all attempts fail.
2. `block_dims_mm` is a close target, not an exact bound: the void-padding trick
   used to cap the surface at the block boundary can bulge the mesh up to about
   one voxel width (~1/resolution_per_cell of a unit cell) beyond the requested
   dimensions.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from skimage import measure

logger = logging.getLogger(__name__)

__all__ = ["generate_gyroid_tpms", "GyroidGenerationError", "GyroidGenerationResult"]

MIN_POROSITY = 0.7
MAX_POROSITY = 0.9

# Tolerance on solid-fraction/porosity, shared between the threshold bisection
# and the post-hoc check of the actual generated mesh against the target.
_POROSITY_TOLERANCE = 1e-3

# Candidate phase offsets (as a fraction of one voxel) tried in order until the
# generated mesh is watertight. A grid sampled at an exact multiple of the
# gyroid's quarter-period lands exactly on the surface's symmetry planes, which
# produces exact floating-point ties in the field and makes marching cubes emit
# duplicate/overlapping (non-manifold) patches. Offsetting the field's phase
# relative to the grid breaks those ties; different block sizes occasionally
# need a different offset, so a few are tried.
_PHASE_OFFSET_FRACTIONS = (0.137, 0.271, 0.359, 0.417, 0.481)


class GyroidGenerationError(RuntimeError):
    """Raised when a gyroid geometry cannot be produced as a valid watertight mesh."""


@dataclass(frozen=True)
class GyroidGenerationResult:
    """Metadata for one generated gyroid case, kept for dataset bookkeeping once
    these feed the CFD pipeline (e.g. logging achieved porosity per case)."""

    output_path: Path
    achieved_porosity: float
    phase_fraction: float


def _gyroid_field(x: np.ndarray, y: np.ndarray, z: np.ndarray, period_mm: float) -> np.ndarray:
    """Evaluate the standard gyroid implicit surface equation on a grid of points."""
    w = 2.0 * np.pi / period_mm
    return (
        np.sin(w * x) * np.cos(w * y)
        + np.sin(w * y) * np.cos(w * z)
        + np.sin(w * z) * np.cos(w * x)
    )


def _solid_fraction_for_threshold(field: np.ndarray, threshold: float) -> float:
    return float(np.count_nonzero(field >= threshold)) / field.size


def _solve_threshold_for_porosity(
    field: np.ndarray, porosity: float, tol: float = _POROSITY_TOLERANCE, max_iter: int = 40
) -> float:
    """Binary-search the level-set threshold t such that the solid region
    {field >= t} has void fraction (porosity) matching the target.

    Solid fraction is monotonically non-increasing in t, so bisection applies.
    """
    target_solid_fraction = 1.0 - porosity
    lo, hi = float(field.min()), float(field.max())
    threshold = 0.5 * (lo + hi)
    for _ in range(max_iter):
        threshold = 0.5 * (lo + hi)
        solid_fraction = _solid_fraction_for_threshold(field, threshold)
        error = solid_fraction - target_solid_fraction
        logger.debug(
            "threshold search: t=%.5f solid_fraction=%.4f target=%.4f",
            threshold, solid_fraction, target_solid_fraction,
        )
        if abs(error) <= tol:
            break
        if error > 0:
            lo = threshold  # solid region too big -> raise threshold
        else:
            hi = threshold  # solid region too small -> lower threshold
    return threshold


def _sample_grid(block_dims_mm: tuple[float, float, float], voxel_size: float):
    """Build a meshgrid spanning [0, block_dims_mm] per axis at ~voxel_size spacing."""
    axes = []
    spacing = []
    for dim in block_dims_mm:
        n = max(2, int(round(dim / voxel_size)) + 1)
        axes.append(np.linspace(0.0, dim, n))
        spacing.append(dim / (n - 1))
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    return xx, yy, zz, tuple(spacing)


def _build_capped_mesh(
    block_dims_mm: tuple[float, float, float],
    unit_cell_size_mm: float,
    threshold: float,
    voxel_size: float,
    phase: float,
) -> trimesh.Trimesh:
    """Extract the {field >= threshold} isosurface, closed off at the block
    boundary by padding the sampled field with a guaranteed-void layer so
    marching cubes caps it with its own manifold triangles."""
    xx, yy, zz, spacing = _sample_grid(block_dims_mm, voxel_size)
    field = _gyroid_field(xx + phase, yy + phase, zz + phase, unit_cell_size_mm)

    void_value = float(field.min()) - 1.0
    padded = np.pad(field, pad_width=1, mode="constant", constant_values=void_value)

    verts, faces, _normals, _values = measure.marching_cubes(padded, level=threshold, spacing=spacing)
    verts = verts - np.array(spacing)  # undo the 1-voxel padding offset
    return trimesh.Trimesh(vertices=verts, faces=faces, process=True)


def generate_gyroid_tpms(
    porosity: float,
    unit_cell_size_mm: float,
    block_dims_mm: tuple[float, float, float],
    output_path: str | Path,
    resolution_per_cell: int = 20,
) -> GyroidGenerationResult:
    """Generate a gyroid TPMS lattice block and export it as a watertight STL.

    Args:
        porosity: target void fraction, in [0.7, 0.9].
        unit_cell_size_mm: gyroid period (unit cell edge length), in mm.
        block_dims_mm: overall (x, y, z) dimensions of the lattice block, in mm.
        output_path: destination path for the STL file.
        resolution_per_cell: number of voxels sampled per unit cell edge; controls
            surface resolution.

    Returns:
        A `GyroidGenerationResult` with the STL path, the porosity actually
        achieved (measured from the final mesh's volume, not the calibration
        estimate used to pick the threshold), and the phase offset that
        produced a watertight mesh (for reproducibility).

    Raises:
        ValueError: if inputs are out of range.
        GyroidGenerationError: if the generated mesh cannot be made watertight.
    """
    logger.info(
        "Generating gyroid TPMS: porosity=%.3f, unit_cell_size_mm=%.3f, "
        "block_dims_mm=%s, resolution_per_cell=%d",
        porosity, unit_cell_size_mm, block_dims_mm, resolution_per_cell,
    )

    if not (MIN_POROSITY <= porosity <= MAX_POROSITY):
        msg = f"porosity must be within [{MIN_POROSITY}, {MAX_POROSITY}], got {porosity}"
        logger.error("FAILED: %s", msg)
        raise ValueError(msg)
    if unit_cell_size_mm <= 0:
        msg = f"unit_cell_size_mm must be positive, got {unit_cell_size_mm}"
        logger.error("FAILED: %s", msg)
        raise ValueError(msg)
    if len(block_dims_mm) != 3 or any(d <= 0 for d in block_dims_mm):
        msg = f"block_dims_mm must be 3 positive values, got {block_dims_mm}"
        logger.error("FAILED: %s", msg)
        raise ValueError(msg)
    if resolution_per_cell < 4:
        msg = f"resolution_per_cell must be >= 4 to resolve the surface, got {resolution_per_cell}"
        logger.error("FAILED: %s", msg)
        raise ValueError(msg)

    block_dims_mm = tuple(float(d) for d in block_dims_mm)
    for axis_name, dim in zip("xyz", block_dims_mm):
        n_cells = dim / unit_cell_size_mm
        if abs(n_cells - round(n_cells)) > 1e-6:
            logger.warning(
                "block_dims_mm[%s]=%.3f is not an exact multiple of unit_cell_size_mm=%.3f "
                "(%.3f cells) - the block will include a partial unit cell at that boundary",
                axis_name, dim, unit_cell_size_mm, n_cells,
            )

    voxel_size = unit_cell_size_mm / resolution_per_cell

    logger.info("Step 1/3: sampling gyroid field to calibrate porosity threshold")
    xx, yy, zz, _spacing = _sample_grid(block_dims_mm, voxel_size)
    calibration_field = _gyroid_field(xx, yy, zz, unit_cell_size_mm)
    threshold = _solve_threshold_for_porosity(calibration_field, porosity)
    calibration_solid_fraction = _solid_fraction_for_threshold(calibration_field, threshold)
    logger.info(
        "Solved threshold=%.5f -> calibration-estimated porosity=%.4f (target=%.4f)",
        threshold, 1.0 - calibration_solid_fraction, porosity,
    )

    logger.info("Step 2/3: extracting isosurface and checking watertightness")
    mesh = None
    watertight = False
    winning_phase_fraction = None
    for attempt, phase_fraction in enumerate(_PHASE_OFFSET_FRACTIONS, start=1):
        mesh = _build_capped_mesh(
            block_dims_mm, unit_cell_size_mm, threshold, voxel_size, phase_fraction * voxel_size
        )
        watertight = mesh.is_watertight
        if not watertight:
            logger.warning(
                "Attempt %d/%d (phase_fraction=%.3f) not watertight, attempting repair",
                attempt, len(_PHASE_OFFSET_FRACTIONS), phase_fraction,
            )
            trimesh.repair.fill_holes(mesh)
            watertight = mesh.is_watertight
        if watertight:
            mesh.fix_normals()
            winning_phase_fraction = phase_fraction
            logger.info("Attempt %d/%d succeeded (phase_fraction=%.3f)", attempt, len(_PHASE_OFFSET_FRACTIONS), phase_fraction)
            break
        logger.warning("Attempt %d/%d (phase_fraction=%.3f) still not watertight", attempt, len(_PHASE_OFFSET_FRACTIONS), phase_fraction)

    logger.info("Watertight check: %s", "PASSED" if watertight else "FAILED")
    if not watertight:
        msg = f"generated mesh is not watertight after {len(_PHASE_OFFSET_FRACTIONS)} attempts"
        logger.error("FAILED: %s", msg)
        raise GyroidGenerationError(msg)

    block_volume = block_dims_mm[0] * block_dims_mm[1] * block_dims_mm[2]
    actual_porosity = 1.0 - (mesh.volume / block_volume)
    logger.info(
        "Achieved porosity (measured from final mesh volume): %.4f (target=%.4f)",
        actual_porosity, porosity,
    )
    if abs(actual_porosity - porosity) > _POROSITY_TOLERANCE:
        logger.warning(
            "Achieved porosity %.4f deviates from target %.4f by more than tolerance %.4f",
            actual_porosity, porosity, _POROSITY_TOLERANCE,
        )

    logger.info("Step 3/3: writing STL")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output_path)
    logger.info("Wrote STL to %s", output_path)

    logger.info("SUCCESS")
    return GyroidGenerationResult(
        output_path=output_path,
        achieved_porosity=actual_porosity,
        phase_fraction=winning_phase_fraction,
    )
