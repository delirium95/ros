"""ROS ignores a parameter it does not know, without a word. So a typo in a settings file means
flying with the default and never finding out."""
from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from copter_patrol.mission import Plan

CONFIG = Path(__file__).parent.parent / 'config'
SETTINGS = yaml.safe_load((CONFIG / 'patrol.yaml').read_text())


def test_every_setting_of_the_patrol_exists():
    assert set(SETTINGS['patrol']['ros__parameters']) <= {f.name for f in fields(Plan)}


def test_every_setting_of_the_detector_exists():
    source = (CONFIG.parent / 'copter_patrol' / 'pad_detector_node.py').read_text()
    for name in SETTINGS['pad_detector']['ros__parameters']:
        assert f"declare_parameter('{name}'" in source


@pytest.mark.parametrize('clock', ['simulator', 'computer'])
def test_the_clock_is_set_on_the_plugin_and_not_on_the_node(clock):
    """MAVROS runs every plugin as a node of its own. On the main node the setting does nothing:
    the first flight in the simulator landed without the marker because of that."""
    settings = yaml.safe_load((CONFIG / f'clock-{clock}.yaml').read_text())
    assert list(settings) == ['/**/time']
    assert settings['/**/time']['ros__parameters']['timesync_mode'] in ('MAVLINK', 'PASSTHROUGH')
