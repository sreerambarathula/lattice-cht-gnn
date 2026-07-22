import shutil

import pytest

from lattice_cht_gnn.cfd.mesh import mesh_gyroid_case
from lattice_cht_gnn.lattice.gyroid import generate_gyroid_tpms

pytestmark = pytest.mark.skipif(
    shutil.which("blockMesh") is None,
    reason="OpenFOAM not found on PATH (source etc/bashrc before running this test)",
)


def test_mesh_gyroid_case_produces_checked_solid_and_fluid_regions(tmp_path):
    stl_path = tmp_path / "gyroid.stl"
    block_dims_mm = (5.0, 5.0, 5.0)
    unit_cell_size_mm = 5.0

    generate_gyroid_tpms(
        porosity=0.8,
        unit_cell_size_mm=unit_cell_size_mm,
        block_dims_mm=block_dims_mm,
        output_path=stl_path,
        resolution_per_cell=16,
    )

    result = mesh_gyroid_case(
        stl_path=stl_path,
        block_dims_mm=block_dims_mm,
        case_dir=tmp_path / "case",
        background_cell_size_mm=unit_cell_size_mm / 8,
    )

    assert result.case_dir == tmp_path / "case"
    assert {r.region for r in result.regions} == {"solid", "fluid"}

    for region_result in result.regions:
        assert region_result.n_cells > 0
        assert region_result.max_non_orthogonality >= 0.0
        assert region_result.max_skewness >= 0.0
