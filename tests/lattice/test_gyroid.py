import pytest
import trimesh

from lattice_cht_gnn.lattice.gyroid import generate_gyroid_tpms


def test_generate_gyroid_tpms_produces_watertight_stl(tmp_path):
    output_path = tmp_path / "gyroid.stl"
    target_porosity = 0.8

    result = generate_gyroid_tpms(
        porosity=target_porosity,
        unit_cell_size_mm=5.0,
        block_dims_mm=(5.0, 5.0, 5.0),
        output_path=output_path,
        resolution_per_cell=16,
    )

    assert result.output_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert 0.0 < result.achieved_porosity < 1.0
    assert abs(result.achieved_porosity - target_porosity) < 0.05
    assert result.phase_fraction is not None

    mesh = trimesh.load(output_path)
    assert mesh.is_watertight
    assert mesh.volume > 0.0

    block_volume = 5.0 * 5.0 * 5.0
    solid_fraction = mesh.volume / block_volume
    assert abs((1.0 - solid_fraction) - result.achieved_porosity) < 1e-9


def test_generate_gyroid_tpms_rejects_out_of_range_porosity(tmp_path):
    with pytest.raises(ValueError):
        generate_gyroid_tpms(
            porosity=0.5,
            unit_cell_size_mm=5.0,
            block_dims_mm=(5.0, 5.0, 5.0),
            output_path=tmp_path / "gyroid.stl",
        )
