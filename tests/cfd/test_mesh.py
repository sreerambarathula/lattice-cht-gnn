import shutil
from pathlib import Path

import pytest

from lattice_cht_gnn.cfd.mesh import MeshResult, mesh_gyroid_case
from lattice_cht_gnn.lattice.gyroid import generate_gyroid_tpms

pytestmark = pytest.mark.skipif(
    shutil.which("blockMesh") is None,
    reason="OpenFOAM not found on PATH (source etc/bashrc before running this test)",
)

_BLOCK_DIMS_MM = (5.0, 5.0, 5.0)
_UNIT_CELL_SIZE_MM = 5.0


def _mesh_single_cell_gyroid(tmp_path: Path, porosity: float) -> MeshResult:
    stl_path = tmp_path / "gyroid.stl"
    generate_gyroid_tpms(
        porosity=porosity,
        unit_cell_size_mm=_UNIT_CELL_SIZE_MM,
        block_dims_mm=_BLOCK_DIMS_MM,
        output_path=stl_path,
        resolution_per_cell=16,
    )
    return mesh_gyroid_case(
        stl_path=stl_path,
        block_dims_mm=_BLOCK_DIMS_MM,
        case_dir=tmp_path / "case",
        background_cell_size_mm=_UNIT_CELL_SIZE_MM / 8,
    )


def test_mesh_gyroid_case_produces_checked_solid_and_fluid_regions(tmp_path):
    # porosity=0.7: a single unit cell at this porosity has enough solid material for
    # the gyroid network to stay connected (see the disconnected test below for the
    # porosity=0.8 counterexample), so this is the clean "pipeline works end-to-end"
    # case, not just a pass/fail smoke test.
    result = _mesh_single_cell_gyroid(tmp_path, porosity=0.7)

    assert result.case_dir == tmp_path / "case"
    assert {r.region for r in result.regions} == {"solid", "fluid"}
    assert result.success is True

    for region_result in result.regions:
        assert region_result.n_cells > 0
        assert region_result.max_non_orthogonality >= 0.0
        assert region_result.max_skewness >= 0.0
        assert region_result.n_connected_components == 1
        assert region_result.mesh_ok is True


def test_mesh_single_cell_high_porosity_disconnected(tmp_path):
    # A single gyroid unit cell has a porosity-dependent solid connectivity limit
    # somewhere between 0.7 (connected, see above) and 0.8: at 0.8 there isn't enough
    # solid material left for the network to stay in one piece, and checkMesh confirms
    # the solid region splits into disconnected islands with no shared face. This is a
    # real geometric property of the design space, not a meshing bug to fix here - it's
    # exactly the kind of constraint that has to be respected when choosing porosity
    # ranges and block sizes for the real training dataset (see CLAUDE.md "Known
    # design-space constraints"). This test documents and locks in that expectation.
    result = _mesh_single_cell_gyroid(tmp_path, porosity=0.8)

    assert result.success is False

    solid_result = next(r for r in result.regions if r.region == "solid")
    assert solid_result.n_connected_components > 1
    assert solid_result.mesh_ok is False
