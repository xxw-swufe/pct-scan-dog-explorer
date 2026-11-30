import math
from pathlib import Path

TEXT = (Path(__file__).resolve().parents[1] / 'config' / 'traversability.yaml').read_text()


def test_circumscribed_radius_matches_padded_rectangle():
    radius = math.hypot(0.30 + 0.02, 0.20 + 0.02)
    assert abs(radius - 0.3883) < 0.002
    assert 'circumscribed_radius: 0.389' in TEXT


def test_outputs_are_not_the_old_projection():
    assert 'octomap_topic: /octomap_binary' in TEXT
    assert 'robot_height: 0.60' in TEXT
    assert '/projected_map' not in TEXT
