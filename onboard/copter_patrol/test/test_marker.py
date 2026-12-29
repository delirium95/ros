"""The detector on pictures drawn from a known camera position, so the right answer is known."""
import cv2
import numpy as np
import pytest

from copter_patrol.marker import Camera, MarkerFinder

SIZE = 0.5
FOCAL = 380.0
CAMERA = Camera(np.array([[FOCAL, 0, 320], [0, FOCAL, 240], [0, 0, 1]]), np.zeros(5))


def marker_picture(marker_id=7, pixels=600):
    if hasattr(cv2.aruco, 'generateImageMarker'):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, pixels)
    else:  # OpenCV 4.6, the one ROS Jazzy comes with
        dictionary = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
        marker = cv2.aruco.drawMarker(dictionary, marker_id, pixels)
    return np.pad(marker, pixels // 6, constant_values=255)


def photo(*markers, tilt_deg=0.0, noise=2.0):
    """What the camera sees: grey ground and markers at (x, y, z) in the camera's frame."""
    picture = np.full((480, 640), 110, np.uint8)
    tilt = np.radians(tilt_deg)
    # The marker lies in a plane facing the camera, tilted about the camera's x axis.
    across = np.array([1.0, 0.0, 0.0])
    down = np.array([0.0, np.cos(tilt), np.sin(tilt)])
    for marker_id, centre in markers:
        texture = marker_picture(marker_id)
        half = SIZE / 2 * 4 / 3  # with the white border
        corners = [np.array(centre) + sx * half * across + sy * half * down
                   for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        seen = [(FOCAL * x / z + 320, FOCAL * y / z + 240) for x, y, z in corners]
        n = texture.shape[0]
        warp = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), np.float32(seen))
        drawn = cv2.warpPerspective(texture, warp, (640, 480), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full_like(texture, 255), warp, (640, 480))
        picture = np.where(mask > 127, drawn, picture)
    grain = np.random.default_rng(0).normal(0, noise, picture.shape)
    return np.clip(picture + grain, 0, 255).astype(np.uint8)


@pytest.fixture
def finder():
    return MarkerFinder('DICT_4X4_50', marker_id=7, size_m=SIZE)


@pytest.mark.parametrize('centre', [
    (0.0, 0.0, 0.8),     # just before touchdown
    (0.0, 0.0, 5.0),     # search altitude
    (1.5, -1.0, 6.0),    # patrol altitude, off to the side: x right, y down
    (-0.4, 0.3, 2.0),
])
def test_position_is_right_within_two_percent_of_the_distance(finder, centre):
    sighting = finder.find(photo((7, centre)), CAMERA)
    assert sighting is not None
    assert sighting.position == pytest.approx(centre, abs=0.02 * centre[2])


def test_position_is_right_when_the_copter_leans(finder):
    centre = (0.3, 0.5, 4.0)
    sighting = finder.find(photo((7, centre), tilt_deg=20), CAMERA)
    assert sighting.position == pytest.approx(centre, abs=0.08)


def test_someone_elses_marker_is_not_our_pad(finder):
    assert finder.find(photo((8, (0, 0, 3))), CAMERA) is None
    both = photo((8, (-1, 0, 3)), (7, (0.8, 0, 3)))
    assert finder.find(both, CAMERA).position == pytest.approx((0.8, 0, 3), abs=0.06)


def test_two_pads_with_our_marker_are_no_pad(finder):
    assert finder.find(photo((7, (-0.8, 0, 3)), (7, (0.8, 0, 3))), CAMERA) is None


def test_after_two_pads_in_one_picture_a_single_one_is_not_trusted_for_a_while(finder):
    """The detector misses a marker now and then. The one that is left is still a guess."""
    one, two = photo((7, (0.8, 0, 3))), photo((7, (-0.8, 0, 3)), (7, (0.8, 0, 3)))
    assert finder.find(one, CAMERA) is not None
    assert finder.find(two, CAMERA) is None
    trusted = [finder.find(one, CAMERA) is not None for _ in range(60)]
    assert not any(trusted[:20]) and all(trusted[40:])


def test_nothing_in_sight(finder):
    assert finder.find(photo(), CAMERA) is None
