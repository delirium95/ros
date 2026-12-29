from glob import glob

from setuptools import find_packages, setup

package = 'copter_patrol'

setup(
    name=package,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{package}']),
        (f'share/{package}', ['package.xml']),
        (f'share/{package}/config', glob('config/*.yaml')),
        (f'share/{package}/routes', glob('routes/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='delirium95',
    maintainer_email='delirium95@users.noreply.github.com',
    description='Flies a patrol route with PX4 through MAVROS and lands on an ArUco marker.',
    license='MIT',
    entry_points={'console_scripts': [
        'patrol = copter_patrol.patrol_node:main',
        'pad_detector = copter_patrol.pad_detector_node:main',
        'flight_report = copter_patrol.report:main',
    ]},
)
