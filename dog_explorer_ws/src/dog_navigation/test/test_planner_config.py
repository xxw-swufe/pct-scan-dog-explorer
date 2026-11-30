from pathlib import Path

TEXT = (Path(__file__).resolve().parents[1] / 'config' / 'planner.yaml').read_text()


def test_unknown_space_is_blocked():
    assert 'allow_unknown: false' in TEXT
    assert 'track_unknown_space: true' in TEXT


def test_map_comes_from_traversability():
    assert 'map_topic: /traversability_map' in TEXT
    assert 'map_subscribe_transient_local: true' in TEXT
    assert 'nav2_costmap_2d::StaticLayer' in TEXT
    assert 'nav2_smac_planner::SmacPlanner2D' in TEXT


def test_costmap_does_not_add_a_second_body():
    assert 'robot_radius: 0.01' in TEXT
    assert 'inflation_radius: 0.05' in TEXT
    assert 'map_topic: /traversability_map' in TEXT


def test_no_controller_in_this_stage():
    assert 'DWB' not in TEXT
    assert 'controller_server' not in TEXT
    assert 'cmd_vel' not in TEXT
