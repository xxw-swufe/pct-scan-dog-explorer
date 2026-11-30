import math
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
XYZ = (0.16, 0.0, 0.50)
RPY = (-0.03189828194992007, -0.4261356106387825, -3.1346908425794666)
FACTORY = (
    (-0.910548, -0.00628453, 0.413355),
    (-0.00628453, -0.999558, -0.0290407),
    (0.413355, -0.0290407, 0.910107),
)


def rotation(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def test_rpy_matches_factory_matrix():
    got = rotation(*RPY)
    error = max(abs(got[i][j] - FACTORY[i][j]) for i in range(3) for j in range(3))
    assert error < 1e-5


def test_urdf_lidar_joint():
    root = ET.parse(ROOT / 'urdf' / 'dog_base.urdf').getroot()
    origin = root.find("./joint[@name='lidar_joint']/origin")
    xyz = tuple(float(v) for v in origin.attrib['xyz'].split())
    rpy = tuple(float(v) for v in origin.attrib['rpy'].split())
    assert xyz == XYZ
    assert rpy == RPY


def test_sdf_lidar_link_pose():
    root = ET.parse(ROOT / 'worlds' / 'indoor_m1.sdf').getroot()
    pose = root.find(".//link[@name='lidar_link']/pose")
    values = tuple(float(v) for v in pose.text.split())
    assert values[:3] == XYZ
    assert values[3:] == RPY


def test_lidar_is_three_dimensional():
    root = ET.parse(ROOT / 'worlds' / 'indoor_m1.sdf').getroot()
    samples = root.find(".//sensor[@name='mid360']//vertical/samples")
    minimum = root.find(".//sensor[@name='mid360']//range/min")
    assert int(samples.text) >= 8
    assert float(minimum.text) == 0.5
