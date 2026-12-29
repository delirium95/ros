"""Moves the copter can make, as setpoints over time.

PX4 does not smooth offboard setpoints. Told to be 20 m away, the copter leaps at full tilt
and overshoots. So the setpoint itself travels like a careful driver: it speeds up, cruises
and brakes to a stop. Its velocity and acceleration go to PX4 as well, which then follows
without lagging behind.

Frame: local ENU, metres. Yaw is in radians from east towards north.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

Vec3 = tuple[float, float, float]

ZERO: Vec3 = (0.0, 0.0, 0.0)
CLOSE_ENOUGH_M = 0.5
YAW_TOLERANCE = math.radians(8)
SHARE = math.sqrt(0.5)  # of the acceleration, for sideways and for vertical: together that is all of it


@dataclass(frozen=True)
class Setpoint:
    position: Vec3
    yaw: float
    velocity: Vec3 = ZERO
    acceleration: Vec3 = ZERO


class Move:
    """Something that takes ``duration`` seconds and leaves the setpoint at ``end``."""

    duration: float
    end: Setpoint

    def at(self, t: float) -> Setpoint:
        """The setpoint ``t`` seconds into the move."""
        raise NotImplementedError

    def off(self, position: Vec3, yaw: float) -> float:
        """How far the copter itself, not the setpoint, is from the end. Up to 1 is close enough."""
        return max(math.dist(position, self.end.position) / CLOSE_ENOUGH_M,
                   abs(wrap_pi(yaw - self.end.yaw)) / YAW_TOLERANCE)


class Fly(Move):
    """A straight line from rest to rest."""

    def __init__(self, start: Vec3, end: Vec3, yaw: float, speed: float, accel: float) -> None:
        self.end = Setpoint(end, yaw)
        self._start = start
        self._accel = accel
        self._length = math.dist(start, end)
        # A short leg never reaches the cruise speed: it brakes from halfway.
        self._peak = min(speed, math.sqrt(self._length * accel))
        self._ramp = self._peak / accel  # seconds to speed up, and the same to brake
        self.duration = self._length / self._peak + self._ramp if self._length else 0.0
        self._unit = tuple((e - s) / self._length for s, e in zip(start, end, strict=True)) \
            if self._length else ZERO

    def at(self, t: float) -> Setpoint:
        if t >= self.duration:
            return self.end
        if t < self._ramp:
            t = max(t, 0.0)
            distance, speed, accel = self._accel * t * t / 2, self._accel * t, self._accel
        elif t < self.duration - self._ramp:
            distance, speed, accel = self._peak * (t - self._ramp / 2), self._peak, 0.0
        else:
            left = self.duration - t
            distance = self._length - self._accel * left * left / 2
            speed, accel = self._accel * left, -self._accel
        return Setpoint(_along(self._start, self._unit, distance), self.end.yaw,
                        _scaled(self._unit, speed), _scaled(self._unit, accel))


class Brake(Move):
    """Come to a stop from a setpoint that is still moving."""

    def __init__(self, setpoint: Setpoint, accel: float) -> None:
        speed = math.hypot(*setpoint.velocity)
        self.duration = speed / accel
        self._accel = accel
        self._unit = _scaled(setpoint.velocity, 1 / speed) if speed else ZERO
        self.end = Setpoint(_along(setpoint.position, self._unit, speed * speed / (2 * accel)),
                            setpoint.yaw)

    def at(self, t: float) -> Setpoint:
        left = self.duration - max(t, 0.0)
        if left <= 0:
            return self.end
        return Setpoint(_along(self.end.position, self._unit, -self._accel * left * left / 2),
                        self.end.yaw, _scaled(self._unit, self._accel * left),
                        _scaled(self._unit, -self._accel))


class Turn(Move):
    """Turn on the spot, the short way round."""

    def __init__(self, position: Vec3, start_yaw: float, end_yaw: float, rate: float) -> None:
        self.end = Setpoint(position, end_yaw)
        self._start_yaw = start_yaw
        self._angle = wrap_pi(end_yaw - start_yaw)
        self.duration = abs(self._angle) / rate

    def at(self, t: float) -> Setpoint:
        if t >= self.duration:
            return self.end
        part = max(t, 0.0) / self.duration
        return Setpoint(self.end.position, wrap_pi(self._start_yaw + part * self._angle))


class Hold(Move):
    """Stay where the setpoint is."""

    def __init__(self, setpoint: Setpoint, seconds: float) -> None:
        self.end = Setpoint(setpoint.position, setpoint.yaw)
        self.duration = seconds

    def at(self, t: float) -> Setpoint:
        return self.end


def glide(setpoint: Setpoint, velocity: Vec3, accel: float, dt: float) -> Setpoint:
    """Advance the setpoint by ``dt`` while its velocity bends towards ``velocity``.

    For chasing a target that keeps changing, such as a landing pad the camera sees a
    little better in every frame. The acceleration limit keeps the motion smooth. Sideways and
    vertical have a share of their own, so starting to sink never delays the braking.
    """
    limit = SHARE * accel * dt
    east, north, up = (w - v for w, v in zip(velocity, setpoint.velocity, strict=True))
    sideways = min(1.0, limit / (math.hypot(east, north) or limit or 1.0))
    change = east * sideways, north * sideways, max(-limit, min(limit, up))
    new_velocity = _along(setpoint.velocity, change, 1.0)
    return Setpoint(_along(setpoint.position, new_velocity, dt), setpoint.yaw, new_velocity)


def wrap_pi(angle: float) -> float:
    """The same angle in [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _along(start: Vec3, direction: Vec3, distance: float) -> Vec3:
    return tuple(s + d * distance for s, d in zip(start, direction, strict=True))


def _scaled(v: Vec3, k: float) -> Vec3:
    return tuple(c * k for c in v)
