"""Object tracking against a synthetic overhead camera: a known pose, drawn frames, no hardware."""
import cv2
import numpy as np
import pytest

from rocky.perception import tracker
from rocky.perception.calibration import CameraTableCalibration, Lens
from rocky.perception.tracker import OverheadCamera, Tracked, scan, solve_camera_position, update
from rocky.sim.scene import ObjectSpec

W, H, PX_PER_M = 640, 480, 1300.0
TABLE_Z, FOOT, CAM_HEIGHT = -0.042, np.array([0.2, 0.0]), 0.45
# pixels -> table metres: x down the image from row 40, y across it from column 90, so the usable mat
# (REGION_X by REGION_Y) covers rows 40-430 and columns 90-545
CAL = CameraTableCalibration(
    np.array([[0.0, 1 / PX_PER_M, tracker.REGION_X[0] - 40 / PX_PER_M],
              [1 / PX_PER_M, 0.0, tracker.REGION_Y[0] - 90 / PX_PER_M],
              [0.0, 0.0, 1.0]]),
    Lens([0, 0], [W / 2, H / 2], 400), (W, H))
CAM = OverheadCamera(CAL, FOOT, CAM_HEIGHT, table_z=TABLE_Z)
BOX = dict(half=(0.03, 0.025), height=0.03)
START = np.array([0.30, 0.07])  # 12 cm from the point under the camera


def outline(xy, half, height, yaw=0.0):
    """Pixels of an upright box's visible outline: the hull of its base and top corners."""
    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[sx * half[0], sy * half[1]] for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]) @ np.array([[c, s], [-s, c]])
    pts = [np.r_[np.asarray(xy) + p, TABLE_Z + z] for z in (0.0, height) for p in corners]
    return cv2.convexHull(CAM.pixels(pts).astype(np.float32)).reshape(-1, 2)


def frame(*boxes):
    """What the camera would see: a dark mat with a bright shape for each (xy, half, height[, yaw])."""
    img = np.full((H, W, 3), 40, np.uint8)
    for box in boxes:
        cv2.fillConvexPoly(img, np.round(outline(*box)).astype(np.int32), (230, 230, 230))
    return img


def box_at(xy, yaw=0.0):
    return (xy, BOX["half"], BOX["height"], yaw)


def arm_over_near_part(xy, keep_m):
    """An arm reaching in from the robot's side (low x, the top of the picture) that covers the object
    up to `keep_m` short of its far end. Returns (mask, the frame with the arm drawn bright)."""
    u, v = CAM.pixels([[xy[0], xy[1], TABLE_Z]])[0]
    far = CAM.pixels([[xy[0] + BOX["half"][0], xy[1], TABLE_Z + BOX["height"]]])[0][1]
    arm = np.zeros((H, W), bool)
    arm[: int(far - keep_m * PX_PER_M), int(u) - 70: int(u) + 70] = True
    img = frame(box_at(xy))
    img[arm] = 230
    return arm, img


def test_synthetic_camera_puts_the_mat_inside_the_picture():
    assert np.allclose(CAL.table_to_pixel(CAL.pixel_to_table([123.0, 321.0])), [123, 321], atol=1e-6)
    corners = np.array([CAL.table_to_pixel([x, y]) for x in tracker.REGION_X for y in tracker.REGION_Y])
    assert corners.min() > 30 and corners[:, 0].max() < W - 30 and corners[:, 1].max() < H - 30
    assert np.linalg.norm(CAL.table_to_pixel([0.2, 0.1]) - CAL.table_to_pixel([0.2, 0.0])) == pytest.approx(0.1 * PX_PER_M)


def test_pixels_and_plane_are_inverses_and_height_leans_away_from_the_foot():
    xy = np.array([[0.10, -0.15], [0.30, 0.07], [0.36, 0.16], [0.2, 0.0]])
    on_table = np.c_[xy, np.full(len(xy), TABLE_Z)]
    assert np.allclose(CAM.plane(CAM.pixels(on_table)), xy, atol=1e-9)
    px = np.array([[100.0, 60.0], [500.0, 400.0]])
    assert np.allclose(CAM.pixels(np.c_[CAM.plane(px), [TABLE_Z, TABLE_Z]]), px, atol=1e-6)
    h = 0.06
    raised = CAM.plane(CAM.pixels(np.c_[xy, np.full(len(xy), TABLE_Z + h)]))
    assert np.allclose(raised - FOOT, (xy - FOOT) * CAM_HEIGHT / (CAM_HEIGHT - h), atol=1e-9)
    assert np.linalg.norm(raised[1] - FOOT) > np.linalg.norm(xy[1] - FOOT)
    assert np.allclose(CAM.base_of(xy[1] + CAM.lean(xy[1], h) / 2, h), xy[1])  # outline centre -> base


def test_camera_position_is_recovered_from_points_in_the_air():
    tips = np.array([[x, y, TABLE_Z + h] for h in (0.05, 0.12) for x, y in ((0.12, -0.12), (0.12, 0.13), (0.33, 0.10), (0.30, -0.14))])
    got = solve_camera_position(tips, CAM.plane(CAM.pixels(tips)), TABLE_Z)
    assert got["points"] == 8 and got["rms_m"] < 1e-6
    assert np.linalg.norm(np.array(got["foot_xy"]) - FOOT) < 1e-3
    assert abs(got["height_above_table_m"] - CAM_HEIGHT) < 1e-3


def test_scan_places_a_tall_box_at_its_base_not_at_its_outline():
    objects, notes = scan(frame(box_at(START)), CAM, when=5.0)
    assert len(objects) == 1 and notes == []
    obj = objects[0]
    assert obj.name == "object_1" and obj.spec.shape == "box" and obj.seen_at == 5.0 and not obj.hidden
    assert np.linalg.norm(obj.xy - START) < 0.003
    assert np.allclose(sorted(obj.spec.size[:2]), sorted(BOX["half"]), atol=0.003)
    assert obj.spec.half_height == tracker.DEFAULT_HEIGHT_M / 2
    # the test bites: the outline's own centre, with no lean correction, is farther off than that
    blob, = tracker.blobs(tracker.bright(frame(box_at(START)), CAM), CAM)
    assert np.linalg.norm(blob["centre"] - START) > 0.004
    assert max(blob["sides"]) / 2 - max(BOX["half"]) > 0.003


def test_a_paper_marker_is_not_an_object():
    marker = ([0.20, -0.10], (0.0075, 0.0075), 0.0)
    assert len(tracker.blobs(tracker.bright(frame(marker), CAM), CAM)) == 1  # seen as a blob, but too small
    assert scan(frame(marker), CAM)[0] == []
    objects, _ = scan(frame(marker, box_at(START)), CAM)
    assert len(objects) == 1 and np.linalg.norm(objects[0].xy - START) < 0.003


def test_update_follows_a_short_move_and_refinds_a_long_one_by_size():
    objects, _ = scan(frame(box_at(START)), CAM, when=1.0)
    near = START + [-0.03, 0.0]
    update(objects, frame(box_at(near)), CAM, when=2.0)
    assert np.linalg.norm(objects[0].xy - near) < 0.003 and objects[0].seen_at == 2.0 and not objects[0].hidden
    far = near + [-0.06, -0.08]  # 10 cm: beyond MATCH_M, so it is lost and then re-found as the blob of its size
    assert np.linalg.norm(far - near) > tracker.MATCH_M
    update(objects, frame(box_at(far)), CAM, when=3.0)
    assert np.linalg.norm(objects[0].xy - far) < 0.003 and objects[0].seen_at == 3.0 and not objects[0].hidden


def test_a_lost_object_is_not_refound_in_a_blob_of_another_size():
    objects, _ = scan(frame(box_at(START)), CAM, when=1.0)
    was = objects[0].xy.copy()
    update(objects, frame(([0.15, -0.08], (0.055, 0.05), 0.03)), CAM, when=2.0)  # nearly twice as big, 21 cm away
    assert objects[0].hidden and np.allclose(objects[0].xy, was) and objects[0].seen_at == 1.0


def test_an_object_under_the_arm_is_marked_hidden_and_keeps_its_place():
    objects, _ = scan(frame(box_at(START)), CAM, when=1.0)
    was = objects[0].xy.copy()
    arm, img = arm_over_near_part(START, keep_m=-0.02)  # the arm covers all of it
    update(objects, img, CAM, arm=arm, when=2.0)
    assert objects[0].hidden and np.allclose(objects[0].xy, was) and objects[0].seen_at == 1.0


def test_a_half_hidden_object_is_followed_by_sliding_its_outline():
    objects, _ = scan(frame(box_at(START)), CAM, when=1.0)
    stale = objects[0].xy.copy()
    now = START + [0.008, 0.0]  # pushed about 10 pixels away from the robot
    arm, img = arm_over_near_part(now, keep_m=0.035)  # the far half of the outline still shows
    assert tracker.blobs(tracker.bright(img, CAM), CAM, arm) == []  # no clean blob: it touches the arm
    update(objects, img, CAM, arm=arm, when=2.0)
    obj = objects[0]
    before, after = np.linalg.norm(stale - now), np.linalg.norm(obj.xy - now)
    assert obj.hidden and obj.seen_at == 2.0, f"no fit: estimate {obj.xy}, truth {now}"
    assert after < before and after < 0.003, f"stale {before * 1000:.1f} mm off, fitted {after * 1000:.1f} mm off"
    assert obj.xy[0] > stale[0] + 0.004 and abs(obj.xy[1] - stale[1]) < 0.002  # moved the right way


@pytest.mark.parametrize("move, yaw", [((0.008, 0.0), 0.0), ((0.05, 0.02), 0.0), ((0.06, -0.03), 0.6), ((0.04, 0.0), 1.2)])
def test_a_pushed_and_turned_object_is_placed_from_the_piece_that_shows(move, yaw):
    """Farther than the outline fit can follow, and turned: only the known size and the visible piece are used."""
    objects, _ = scan(frame(box_at(START - [0.08, 0.0])), CAM, when=1.0)
    now = START - [0.08, 0.0] + move
    u, v = CAM.pixels([[now[0], now[1], TABLE_Z]])[0]
    arm = np.zeros((H, W), bool)
    arm[: int(v) - 4, int(u) - 70: int(u) + 70] = True  # the arm covers the near part, up to just short of the centre
    img = frame(box_at(now, yaw))
    img[arm] = 230
    update(objects, img, CAM, arm=arm, when=2.0)
    obj = objects[0]
    assert obj.seen_at == 2.0 and obj.hidden, f"not placed: {obj.xy} against {now}"
    assert np.linalg.norm(obj.xy - now) < 0.006, f"{np.linalg.norm(obj.xy - now) * 1000:.1f} mm off"


def test_tracked_round_trips_through_a_dict():
    obj = Tracked(ObjectSpec(name="charger", shape="cylinder", size=(0.02, 0.015), pos=(0.21, -0.05)), yaw=0.4, label="a charger", seen_at=12.5)
    again = Tracked.from_dict(obj.to_dict())
    assert again.spec == obj.spec and (again.yaw, again.label, again.seen_at) == (0.4, "a charger", 12.5)
    assert again.name == "charger" and again.template is None and not again.hidden



def test_scan_keeps_an_object_that_only_brushes_the_margin_round_the_arm():
    picture = frame(box_at(START))
    white = tracker.bright(picture, CAM)
    ys, xs = np.nonzero(white)
    arm = np.zeros(white.shape, bool)
    arm[:, : xs.min() + 3] = True  # the grown outline reaches a few pixels into the object's blob
    assert tracker.blobs(white, CAM, arm) == [] and len(tracker.blobs(white, CAM, arm, brush=tracker.SCAN_BRUSH)) == 1
    objects, _ = scan(picture, CAM, arm=arm)
    assert len(objects) == 1 and np.linalg.norm(objects[0].xy - START) < 0.003
    arm[:, : (xs.min() + xs.max()) // 2] = True  # half under the arm: not a clean view, so it is left out
    assert scan(picture, CAM, arm=arm)[0] == []


def _lid(xy, radius, height, rim=True):
    """A dark can seen from above: only its lid is bright, a rim round a middle."""
    img = np.full((H, W, 3), 40, np.uint8)
    ring = [np.r_[np.asarray(xy) + radius * np.array([np.cos(a), np.sin(a)]), TABLE_Z + height] for a in np.linspace(0, 2 * np.pi, 60)]
    px = np.round(CAM.pixels(ring)).astype(np.int32)
    cv2.fillConvexPoly(img, px, (230, 230, 230))
    if rim:
        cv2.polylines(img, [np.round(px.mean(0) + (px - px.mean(0)) * 0.85).astype(np.int32)], True, (40, 40, 40), 2)
    return img


def test_a_lid_with_a_rim_is_one_object_and_a_dark_can_stands_under_its_lid():
    at, height = np.array([0.25, 0.07]), 0.14
    white = tracker.bright(_lid(at, 0.026, height), CAM)
    assert len(tracker.blobs(white, CAM)) == 2 and len(tracker.objects_in(white, CAM)) == 1
    obj = scan(_lid(at, 0.026, height), CAM)[0][0]
    obj.spec = ObjectSpec(name="can", shape="cylinder", size=(0.03, 0.06), pos=obj.spec.pos)
    tracker.resize(obj, CAM, 0.12)  # a guess 2 cm short
    assert obj.top_only and 0.004 < np.linalg.norm(obj.xy - at) < 0.02
    tracker.resize(obj, CAM, height)  # the measured height
    assert obj.spec.half_height == height / 2 and np.linalg.norm(obj.xy - at) < 0.003
    update([obj], _lid(at + [0.0, -0.03], 0.026, height), CAM, when=2.0)  # and it is followed as a lid from then on
    assert np.linalg.norm(obj.xy - (at + [0.0, -0.03])) < 0.003
    again = Tracked.from_dict(obj.to_dict())
    assert again.top_only and np.allclose(again.outline[0], obj.outline[0])


def test_a_bright_tall_cylinder_keeps_the_base_joined_to_top_reading():
    at, height = np.array([0.30, 0.07]), 0.12
    ring = lambda z: [np.r_[at + 0.03 * np.array([np.cos(a), np.sin(a)]), TABLE_Z + z] for a in np.linspace(0, 2 * np.pi, 40)]
    img = np.full((H, W, 3), 40, np.uint8)
    cv2.fillConvexPoly(img, cv2.convexHull(CAM.pixels(ring(0.0) + ring(height)).astype(np.float32)).astype(np.int32), (230, 230, 230))
    obj = scan(img, CAM)[0][0]
    obj.spec = ObjectSpec(name="can", shape="cylinder", size=(0.03, 0.06), pos=obj.spec.pos)
    tracker.resize(obj, CAM, height)
    assert not obj.top_only and np.linalg.norm(obj.xy - at) < 0.008  # the top face is drawn larger than the base, so half the lean is a little out
