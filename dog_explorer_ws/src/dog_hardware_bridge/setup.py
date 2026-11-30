from setuptools import find_packages, setup

package_name = 'dog_hardware_bridge'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', [
            'launch/hardware_bridge.launch.py',
        ]),
        ('share/' + package_name + '/config', [
            'config/hardware_bridge.yaml',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='w',
    maintainer_email='w@local.dev',
    description='Hardware bridge and safety watchdog for real quadruped robot deployment',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'chassis_safety_bridge = dog_hardware_bridge.chassis_safety_bridge:main',
            'pointcloud_converter = dog_hardware_bridge.pointcloud_converter:main',
            'odom_tf_bridge = dog_hardware_bridge.odom_tf_bridge:main',
        ],
    },
)
