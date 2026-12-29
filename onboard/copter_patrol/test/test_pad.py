import pytest

from copter_patrol.pad import PadTracker


def tracker_with(*sightings):
    tracker = PadTracker(window_s=1.0, at_least=4, fresh_s=0.5)
    for stamp, position in sightings:
        tracker.add(stamp, position)
    return tracker


def test_a_few_sightings_are_not_enough():
    tracker = tracker_with(*((t / 10, (1, 2, 0)) for t in range(3)))
    assert tracker.fix(0.3) is None
    tracker.add(0.3, (1, 2, 0))
    assert tracker.fix(0.3) == (1, 2, 0)


def test_one_wild_sighting_changes_nothing():
    tracker = tracker_with((0.0, (1.0, 2.0, 0.0)), (0.1, (1.1, 2.0, 0.0)), (0.2, (40.0, -9.0, 7.0)),
                           (0.3, (1.0, 2.1, 0.0)), (0.4, (0.9, 2.0, 0.0)))
    assert tracker.fix(0.4) == pytest.approx((1.0, 2.0, 0.0))


def test_the_fix_goes_stale():
    tracker = tracker_with(*((t / 10, (1, 2, 0)) for t in range(5)))
    assert tracker.fix(0.8) is not None
    assert tracker.fix(0.95) is None


def test_a_moved_pad_is_followed_within_the_window():
    tracker = tracker_with(*((t / 10, (0, 0, 0)) for t in range(10)),
                           *((t / 10, (3, 0, 0)) for t in range(10, 21)))
    assert tracker.fix(2.0) == (3, 0, 0)


def test_a_clock_that_is_set_back_does_not_keep_an_old_pad_alive():
    tracker = tracker_with(*((1000 + t / 10, (1, 2, 0)) for t in range(5)))
    assert tracker.fix(1000.4) is not None
    assert tracker.fix(940.4) is None
    assert tracker.fix(999.9) is None
