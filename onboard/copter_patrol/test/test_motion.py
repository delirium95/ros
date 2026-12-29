import math
from itertools import pairwise

import pytest

from copter_patrol.motion import Brake, Fly, Hold, Setpoint, Turn, glide, wrap_pi

DT = 0.01


def samples(move):
    return [move.at(i * DT) for i in range(int(move.duration / DT) + 3)]


def speed(setpoint):
    return math.hypot(*setpoint.velocity)


@pytest.mark.parametrize('length', [0.2, 3.0, 6.0, 30.0])  # too short to cruise, on the edge, long
def test_fly_goes_from_rest_to_rest_within_its_limits(length):
    move = Fly((1, 2, 3), (1, 2 + length, 3), 0.5, speed=3.0, accel=1.5)
    path = samples(move)
    assert path[0].position == (1, 2, 3) and speed(path[0]) == 0
    assert path[-1] == Setpoint((1, 2 + length, 3), 0.5)
    assert max(speed(s) for s in path) <= 3.0 + 1e-9
    assert max(math.hypot(*s.acceleration) for s in path) <= 1.5 + 1e-9


@pytest.mark.parametrize('move', [
    Fly((0, 0, 0), (12, -9, 4), 0.0, 3.0, 1.5),
    Fly((0, 0, 0), (1, 1, 0), 0.0, 3.0, 1.5),
    Brake(Setpoint((5, 5, 5), 1.0, velocity=(2.0, -1.0, 0.5)), 1.5),
])
def test_velocity_and_acceleration_describe_the_same_motion_as_the_position(move):
    """PX4 gets all three. If they disagreed, it would be told to do two things at once."""
    path = samples(move)
    for a, b in pairwise(path):
        for axis in range(3):
            moved = b.position[axis] - a.position[axis]
            assert moved == pytest.approx((a.velocity[axis] + b.velocity[axis]) / 2 * DT, abs=2e-4)
            assert abs(b.velocity[axis] - a.velocity[axis]) <= 1.5 * DT + 1e-9


def test_fly_of_no_length_is_over_at_once():
    move = Fly((1, 1, 1), (1, 1, 1), 0.0, 3.0, 1.5)
    assert move.duration == 0 and move.at(0) == Setpoint((1, 1, 1), 0.0)


def test_brake_stops_ahead_and_never_turns_back():
    moving = Setpoint((10, 0, 5), 0.3, velocity=(3.0, 0.0, 0.0))
    brake = Brake(moving, 1.5)
    path = samples(brake)
    assert path[0].position == pytest.approx(moving.position) and path[0].velocity == moving.velocity
    assert brake.end == Setpoint((13, 0, 5), 0.3)  # v^2 / 2a = 3 m
    east = [s.position[0] for s in path]
    assert east == sorted(east)


def test_brake_from_rest_is_over_at_once():
    assert Brake(Setpoint((1, 2, 3), 0.0), 1.5).duration == 0


def test_braking_in_the_middle_of_a_leg_never_passes_its_end():
    leg = Fly((0, 0, 0), (20, 0, 0), 0.0, 3.0, 1.5)
    for i in range(int(leg.duration * 20)):
        assert Brake(leg.at(i / 20), 1.5).end.position[0] <= 20 + 1e-9


def test_turn_takes_the_short_way_round():
    turn = Turn((0, 0, 0), math.radians(170), math.radians(-170), rate=1.0)
    assert turn.duration == pytest.approx(math.radians(20))
    assert abs(turn.at(turn.duration / 2).yaw) == pytest.approx(math.pi)


def test_a_move_is_done_when_the_copter_is_there_not_only_the_setpoint():
    move = Fly((0, 0, 0), (10, 0, 0), 0.0, 3.0, 1.5)
    assert move.off((9.7, 0, 0), 0.0) < 1
    assert move.off((9.0, 0, 0), 0.0) > 1                  # still on its way
    assert move.off((10, 0, 0), math.radians(20)) > 1      # not facing the right way yet
    assert move.off((10, 0, 0), 2 * math.pi - 0.01) < 1    # the same heading, once round


def test_hold_keeps_the_place_but_not_the_speed():
    hold = Hold(Setpoint((1, 2, 3), 0.4, velocity=(1, 0, 0)), 2.0)
    assert hold.at(1.0) == Setpoint((1, 2, 3), 0.4) and hold.duration == 2.0


def test_glide_bends_the_velocity_within_the_limit():
    s = Setpoint((0, 0, 5), 0.0)
    for _ in range(200):
        after = glide(s, (1.0, 0.0, -0.5), accel=1.5, dt=0.03)
        assert math.dist(after.velocity, s.velocity) <= 1.5 * 0.03 + 1e-9
        s = after
    assert s.velocity == pytest.approx((1.0, 0.0, -0.5))
    assert s.position[0] > 5 and s.position[2] < 3


@pytest.mark.parametrize('angle, same', [(0, 0), (math.pi, -math.pi), (3 * math.pi / 2, -math.pi / 2),
                                         (-5 * math.pi / 2, -math.pi / 2)])
def test_wrap_pi(angle, same):
    assert wrap_pi(angle) == pytest.approx(same)
