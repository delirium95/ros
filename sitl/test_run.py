"""Whoever judges the flights must be able to say no."""
import subprocess

import pytest
import run


@pytest.fixture(autouse=True)
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(run, 'OUT', tmp_path)
    for name in run.SCENARIOS:
        (tmp_path / name).mkdir()


@pytest.mark.parametrize('name', run.SCENARIOS)
def test_a_number_that_is_missing_from_the_report_is_no_pass(name, capsys):
    """A copter that never got near the building has no lowest height above it."""
    nothing = {'phases': [], 'landed': False, 'last_mode': '', 'exit_code': 1, 'lowest_over_building_m': None}
    assert not run.judge(name, run.SCENARIOS[name], nothing)
    printed = capsys.readouterr().out
    assert printed.startswith('FAIL') and '    ok ' not in printed


def test_one_flight_that_cannot_be_flown_does_not_stop_the_others(monkeypatch, capsys):
    def no_docker(*_, **__):
        raise FileNotFoundError('docker')

    monkeypatch.setattr(subprocess, 'run', no_docker)
    monkeypatch.setattr('sys.argv', ['run.py', 'nominal', 'wind'])
    assert run.main() == 1
    assert '0 of 2 scenarios passed' in capsys.readouterr().out


def test_a_container_beside_a_flight_is_no_part_of_it(monkeypatch):
    """Compose labels the images it builds, so whatever is started from them counts as a part of the
    project. And a flight ends as soon as the first of its parts does."""
    commands = (run.ROOT / 'Makefile').read_text().splitlines()

    def docker(command, **_):
        commands.append(' '.join(command))
        return subprocess.CompletedProcess(command, 0, stdout='exited 0')

    monkeypatch.setattr(subprocess, 'run', docker)
    monkeypatch.setattr(run.time, 'sleep', lambda _: None)
    run.attempt('nominal')
    started = [c for c in commands if 'docker run' in c]
    assert len(started) > 2  # some in the Makefile, some before and after every flight of sitl/run.py
    assert all('--label com.docker.compose.project=none' in c for c in started)
