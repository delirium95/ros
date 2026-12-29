#!/usr/bin/env python3
"""Fly the patrol in the simulator while things go wrong, and judge every flight.

    sitl/run.py                        all scenarios, two at a time
    sitl/run.py nominal low_battery    only these
    sitl/run.py --jobs 4               more at a time: each needs about 3 CPU cores

Needs Docker, the two images (docker compose build) and nothing else. Every flight gets its own
simulator. What is left of it is in out/<scenario>/: the recording, a picture, report.json, the
output of every container and PX4's own log.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'out'
ROOF_M = 6  # the building in sim/worlds/yard.sdf
DOCKER_RUN = ['docker', 'run', '--rm', '--label', 'com.docker.compose.project=none']  # see the Makefile
Check = tuple[str, Callable[[dict], bool]]  # what is expected, and whether the report shows it


def phases(report: dict) -> list[str]:
    """The phases of the flight in order, the patrol legs taken together."""
    names = [name.split()[0] for name, _ in report['phases']]
    return [n for i, n in enumerate(names) if i == 0 or n != names[i - 1]]


LANDED: Check = ('lands and disarms', lambda r: r['landed'] and r['exit_code'] == 0)
GENTLY: Check = ('touches down gently', lambda r: r['touchdown_speed_mps'] <= 1)
INSIDE: Check = ('stays inside the fence, under the ceiling',
                 lambda r: r['fence_clearance_m'] > 0 and r['ceiling_clearance_m'] > 0)
ON_THE_PAD: Check = ('lands within 0.25 m of the marker', lambda r: r['end_from_pad_m'] <= 0.25)
FIRST_TRY: Check = ('without losing sight of it', lambda r: phases(r).count('descend') == 1)
WHOLE_ROUTE: Check = ('visits every waypoint', lambda r: r['waypoints_reached'] == r['waypoints_planned'])
LEVEL: Check = ('keeps the altitude of the route within 1 m', lambda r: r['altitude_off_m'] <= 1)


@dataclass(frozen=True)
class Scenario:
    story: str
    checks: list[Check]
    env: dict[str, str] = field(default_factory=dict)  # see compose.yaml
    fault: tuple[str, str] | None = None               # phase and fault, see sim/faults.py
    kill_at: str = ''                                  # phase to kill the patrol program in
    then_wait_s: int = 0                               # keep recording after the program is gone


SCENARIOS = {
    'nominal': Scenario(
        'two laps, nothing goes wrong',
        [LANDED, GENTLY, WHOLE_ROUTE, LEVEL, INSIDE, ON_THE_PAD, FIRST_TRY], env={'LAPS': '2'}),
    'wind': Scenario(
        'a steady wind of 8 m/s',
        [LANDED, GENTLY, WHOLE_ROUTE, LEVEL, INSIDE, ON_THE_PAD, FIRST_TRY], env={'WIND': '6.4 4.8 0'}),
    'pad_moved': Scenario(
        'the pad is carried 1.5 m away during the patrol',
        [LANDED, GENTLY, WHOLE_ROUTE, LEVEL, INSIDE, ON_THE_PAD, FIRST_TRY,
         ('lands on the new place, not at home', lambda r: r['end_from_home_m'] > 1.2)],
        fault=('patrol 2', 'move_pad')),
    'pad_gone': Scenario(
        'the pad has disappeared',
        [LANDED, GENTLY, WHOLE_ROUTE, LEVEL, INSIDE,
         ('looks for the marker, then lands without it', lambda r: 'search' in phases(r)),
         ('comes down within 1.5 m of home', lambda r: r['end_from_home_m'] <= 1.5)],
        fault=('patrol 2', 'remove_pad')),
    'low_battery': Scenario(
        'the battery falls to 35% behind the building',
        [LANDED, GENTLY, LEVEL, INSIDE, ON_THE_PAD, FIRST_TRY,
         ('breaks off the patrol', lambda r: 1 <= r['waypoints_reached'] < r['waypoints_planned'])],
        env={'BATTERY_LASTS_S': '65', 'BATTERY_FLOOR': '30'}),
    'pilot': Scenario(
        'a pilot switches to Hold in the middle of a leg',
        [('the program stands down', lambda r: r['exit_code'] == 2 and phases(r)[-1] == 'stood_down'),
         ('and leaves the copter in the pilot\'s mode', lambda r: r['last_mode'] == 'AUTO.LOITER'),
         ('which holds it in the air', lambda r: r['end_from_home_m'] > 5 and not r['landed']), INSIDE],
        fault=('patrol 3', 'pilot'), then_wait_s=10),
    'dead_computer': Scenario(
        'the onboard program is killed behind the building',
        [('PX4 returns and lands on its own', lambda r: r['landed'] and r['last_mode'] == 'AUTO.RTL'), GENTLY,
         ('passes at least 2 m above the building', lambda r: r['lowest_over_building_m'] > ROOF_M + 2),
         ('stays under the ceiling', lambda r: r['ceiling_clearance_m'] > 0),
         ('comes down within 1.5 m of home', lambda r: r['end_from_home_m'] <= 1.5)],
        kill_at='patrol 3', then_wait_s=90),
}


def fly(name: str, scenario: Scenario) -> dict:
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    phase, fault = scenario.fault or ('', '')
    env = {**os.environ, 'OUT': str(out), 'LAPS': '1', **scenario.env, 'FAULT_AT': phase, 'FAULT': fault}

    def compose(*args: str, **kwargs) -> subprocess.CompletedProcess:
        command = ['docker', 'compose', '--project-name', f'sitl-{name.replace("_", "-")}',
                   *(['--profile=faults'] if scenario.fault else []), *args]
        return subprocess.run(command, env=env, cwd=ROOT, text=True, **kwargs)

    def patrol_says(text: str) -> bool:
        return text in compose('logs', '--no-color', 'patrol', capture_output=True).stdout

    def patrol_exit_code() -> int | None:
        state = compose('ps', '-a', '--format', '{{.State}} {{.ExitCode}}', 'patrol',
                        capture_output=True).stdout.split()
        return int(state[1]) if state and state[0] == 'exited' else None

    # An interrupted flight leaves containers that go on running and files that belong to root.
    compose('down', '--timeout', '3', capture_output=True)
    in_out = [*DOCKER_RUN, '-v', f'{out}:/out', 'copter-onboard', 'sh', '-c']
    subprocess.run([*in_out, 'rm -rf /out/*'], capture_output=True, check=True)
    log = (out / 'containers.log').open('w')
    try:
        compose('up', '--detach', '--no-build', stdout=log, stderr=log, check=True)
        deadline = time.monotonic() + 400
        while (code := patrol_exit_code()) is None:
            if time.monotonic() > deadline:
                raise TimeoutError('the flight took more than 400 s')
            if scenario.kill_at and patrol_says(f'phase: {scenario.kill_at}'):
                compose('kill', 'patrol', stdout=log, stderr=log)
            time.sleep(1)
        until = time.monotonic() + scenario.then_wait_s
        while time.monotonic() < until:
            if 'Disarmed by landing' in compose('exec', '-T', 'sim', 'cat', '/tmp/px4.log',
                                                capture_output=True).stdout:
                break
            time.sleep(1)
        time.sleep(2)  # MAVROS reports the last disarming once a second
        compose('stop', 'recorder', stdout=log, stderr=log)
        # The files belong to root, as the containers do: hand them to whoever runs this.
        subprocess.run([*in_out, 'flight_report /out/bag --route $SHARE/routes/yard.yaml '
                                 f'--building 12 -12 18 16 --laps {env["LAPS"]}; '
                                 'chown -R --reference=/out /out'], stdout=log, stderr=log)
        report = json.loads((out / 'report.json').read_text())
        report['exit_code'] = code
        return report
    finally:
        compose('logs', '--no-color', '--timestamps', stdout=log, stderr=log)
        compose('cp', 'sim:/tmp/px4/log', str(out / 'px4-log'), stdout=log, stderr=log)
        compose('down', '--timeout', '3', stdout=log, stderr=log)
        log.close()


def holds(check: Callable[[dict], bool], report: dict) -> bool:
    try:
        return bool(check(report))
    except (LookupError, TypeError):  # the number it needs is not there, or None
        return False


def judge(name: str, scenario: Scenario, report: dict) -> bool:
    lines, passed = [], 'error' not in report
    if not passed:
        lines.append(f'    FAIL  {report["error"]}')
    else:
        for text, check in scenario.checks:
            ok = holds(check, report)
            passed &= ok
            lines.append(f'    {"ok  " if ok else "FAIL"}  {text}')
        (OUT / name / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(f'{"PASS" if passed else "FAIL"}  {name}: {scenario.story}', *lines, sep='\n', flush=True)
    return passed


def attempt(name: str) -> bool:
    try:
        report = fly(name, SCENARIOS[name])
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        report = {'error': f'{type(e).__name__}: {e} (see out/{name}/containers.log)'}
    return judge(name, SCENARIOS[name], report)


def main() -> int:
    parser = argparse.ArgumentParser(description='Fly the scenarios in the simulator and judge them.')
    parser.add_argument('names', nargs='*', metavar='scenario', help=', '.join(SCENARIOS))
    parser.add_argument('--jobs', type=int, default=2, help='flights at a time (default 2)')
    args = parser.parse_args()
    if unknown := set(args.names) - set(SCENARIOS):
        parser.error(f'no such scenario: {", ".join(sorted(unknown))}')
    chosen = args.names or list(SCENARIOS)
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(attempt, chosen))
    print(f'\n{sum(results)} of {len(results)} scenarios passed')
    return 0 if all(results) else 1


if __name__ == '__main__':
    sys.exit(main())
