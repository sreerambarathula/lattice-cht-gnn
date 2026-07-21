"""Dev/QA tool: generate one gyroid case and render PNGs for visual inspection.

Not part of the installable package - run directly with the repo's conda env active:

    python scripts/visualize_gyroid.py [output_dir]

Writes, into output_dir (default scripts/output/, gitignored):
    gyroid_example.stl          - the generated mesh
    gyroid_view_<name>.png      - the mesh rendered from a few angles
    gyroid_cross_section.png    - a 2D slice through the middle of the block,
                                   showing the internal solid/void structure
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from lattice_cht_gnn.lattice.gyroid import (
    _gyroid_field,
    _sample_grid,
    _solve_threshold_for_porosity,
    generate_gyroid_tpms,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

# Two unit cells per axis: enough to see the periodic pattern without a slow render.
PARAMS = dict(
    porosity=0.8,
    unit_cell_size_mm=5.0,
    block_dims_mm=(10.0, 10.0, 10.0),
    resolution_per_cell=20,
)

# (name, elevation, azimuth) for matplotlib's 3D view_init
VIEW_ANGLES = [
    ("iso", 30, -60),
    ("front", 0, -90),
    ("top", 90, -90),
]


def render_mesh_views(mesh: trimesh.Trimesh, output_dir: Path) -> None:
    """Render the mesh from a few fixed angles using matplotlib's 3D toolkit.

    Uses matplotlib rather than trimesh's own scene viewer so this doesn't need
    a working OpenGL/pyglet setup - just the plotting stack already in
    environment.yml.
    """
    for name, elev, azim in VIEW_ANGLES:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
        collection = Poly3DCollection(
            mesh.vertices[mesh.faces],
            facecolor=(0.7, 0.75, 0.85, 1.0),
            edgecolor=(0.2, 0.2, 0.2, 0.15),
            linewidths=0.1,
        )
        ax.add_collection3d(collection)

        (xmin, ymin, zmin), (xmax, ymax, zmax) = mesh.bounds
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_zlim(zmin, zmax)
        ax.set_box_aspect((xmax - xmin, ymax - ymin, zmax - zmin))
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(f"Gyroid TPMS - {name} view")

        path = output_dir / f"gyroid_view_{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {path}")


def render_cross_section(output_dir: Path) -> None:
    """Plot a binary solid/void slice through the middle of the block.

    Recomputes the same implicit field and level-set threshold the generator
    used (reusing its private helpers directly, since this is an in-repo QA
    tool, not a consumer of the public API) so the slice matches the exported
    STL exactly, without needing an extra mesh-slicing dependency.
    """
    porosity = PARAMS["porosity"]
    unit_cell_size_mm = PARAMS["unit_cell_size_mm"]
    block_dims_mm = PARAMS["block_dims_mm"]
    resolution_per_cell = PARAMS["resolution_per_cell"]
    voxel_size = unit_cell_size_mm / resolution_per_cell

    xx, yy, zz, _spacing = _sample_grid(block_dims_mm, voxel_size)
    field = _gyroid_field(xx, yy, zz, unit_cell_size_mm)
    threshold = _solve_threshold_for_porosity(field, porosity)

    mid_index = xx.shape[2] // 2
    slice_solid = field[:, :, mid_index] >= threshold

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(
        slice_solid.T,
        origin="lower",
        cmap="Greys",
        extent=(0, block_dims_mm[0], 0, block_dims_mm[1]),
    )
    ax.set_title(f"Gyroid mid-block cross-section (z={block_dims_mm[2] / 2:.1f} mm)")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")

    path = output_dir / "gyroid_cross_section.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def main() -> None:
    output_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    stl_path = output_dir / "gyroid_example.stl"
    result = generate_gyroid_tpms(output_path=stl_path, **PARAMS)
    print(
        f"Generated {result.output_path} "
        f"(achieved_porosity={result.achieved_porosity:.4f}, phase_fraction={result.phase_fraction})"
    )

    mesh = trimesh.load(stl_path)
    render_mesh_views(mesh, output_dir)
    render_cross_section(output_dir)

    print(f"All images written to {output_dir}")


if __name__ == "__main__":
    main()
