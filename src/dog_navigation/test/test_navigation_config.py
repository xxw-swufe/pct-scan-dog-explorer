from pathlib import Path
import yaml

NAV_PATH = Path(__file__).resolve().parents[1] / 'config' / 'navigation.yaml'
with open(NAV_PATH, 'r') as f:
    CONFIG = yaml.safe_load(f)


def test_rpp_controller_configured():
    cs = CONFIG['controller_server']['ros__parameters']
    assert 'FollowPath' in cs['controller_plugins']
    rpp = cs['FollowPath']
    assert rpp['plugin'] == 'nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController'
    assert rpp['desired_linear_vel'] <= 0.16
    assert rpp['use_rotate_to_heading'] is True


def test_local_costmap_uses_traversability_local():
    lc = CONFIG['local_costmap']['local_costmap']['ros__parameters']
    assert lc['robot_radius'] <= 0.02
    assert lc['rolling_window'] is True
    static = lc['static_layer']
    assert static['map_topic'] == '/traversability_local'


def test_collision_monitor_chain_and_cloud():
    cm = CONFIG['collision_monitor']['ros__parameters']
    assert cm['cmd_vel_in_topic'] == 'cmd_vel_raw'
    assert cm['cmd_vel_out_topic'] == '/cmd_vel'
    assert 'pointcloud' in cm['observation_sources']
    assert cm['pointcloud']['topic'] == '/lidar/points'
    assert 'PolygonStop' in cm['polygons']


def test_lifecycle_nodes_complete():
    nodes = CONFIG['lifecycle_manager_navigation']['ros__parameters']['node_names']
    for req in ['planner_server', 'controller_server', 'collision_monitor', 'bt_navigator']:
        assert req in nodes
