from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'dog_vision'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'models'), glob('models/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='w',
    maintainer_email='developer@example.com',
    description='RGB-D Target Box Detection and 3D Localization for Dog Explorer',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'detector_node = dog_vision.detector_node:main',
            'rtsp_camera_node = dog_vision.rtsp_camera_node:main',
            'vision_web_monitor = dog_vision.vision_web_monitor:main',
        ],
    },
)
