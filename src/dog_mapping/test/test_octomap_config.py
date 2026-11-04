from pathlib import Path

TEXT = (Path(__file__).resolve().parents[1] / 'config' / 'octomap.yaml').read_text()


def test_projection_limits_keep_low_obstacles():
    assert 'frame_id: map' in TEXT
    assert 'base_frame_id: base_link' in TEXT
    assert 'occupancy_min_z: 0.15' in TEXT
    assert 'occupancy_max_z: 0.42' in TEXT
    assert 'incremental_2D_projection: false' in TEXT
    assert 'use_sim_time: true' in TEXT
