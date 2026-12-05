"""Real-rig table calibration against a synthetic overhead camera with a known lens and pose (no hardware)."""
import cv2
import numpy as np
import pytest

from rocky.perception import table_setup
from rocky.perception.calibration import CameraTableCalibration, Lens, TableCalibration

W, H = 1920, 1080
TRUE_LENS = Lens([-0.40, -0.10], [W / 2, H / 2], np.hypot(W, H) / 2)
# straight-lens pixels -> table metres: robot below the picture, x up the image, y to the left, slight tilt
TRUE = TableCalibration(np.array([[2e-6, -5.6e-4, 0.62], [-5.5e-4, 3e-6, 0.50], [1.5e-5, 2.5e-5, 1.0]]))
MAT = np.array([[0.05, -0.30], [0.05, 0.30], [0.40, 0.30], [0.40, -0.30]])
MARKERS = np.array([[0.12, -0.20], [0.15, 0.11], [0.22, -0.03], [0.30, 0.19], [0.33, -0.14], [0.19, 0.24]])


def seen(xy):
    return TRUE_LENS.distort(TRUE.table_to_pixel(xy))


def frame(markers=MARKERS):
    """What the camera would see: a dark mat on a lighter floor, white markers on it, lens distortion applied."""
    straight = np.full((H, W, 3), 150, np.uint8)
    cv2.fillPoly(straight, [np.array([TRUE.table_to_pixel(p) for p in MAT]).astype(np.int32)], (25, 25, 25))
    for p in markers:
        cv2.circle(straight, tuple(np.round(TRUE.table_to_pixel(p)).astype(int)), 12, (255, 255, 255), -1)
    vs, us = np.mgrid[0:H, 0:W]
    src = TRUE_LENS.undistort(np.stack([us, vs], -1).reshape(-1, 2).astype(float)).reshape(H, W, 2).astype(np.float32)
    return cv2.remap(straight, src[..., 0], src[..., 1], cv2.INTER_LINEAR, borderValue=(150, 150, 150))


def test_lens_round_trip_and_view():
    p = np.array([[300.0, 200.0], [1700.0, 900.0]])
    assert np.allclose(TRUE_LENS.distort(TRUE_LENS.undistort(p)), p, atol=1e-6)
    cal = CameraTableCalibration(TRUE.H, TRUE_LENS, (W, H))
    small = cal.for_view(640, 480)  # look() cuts the middle 1440 x 1080 and shrinks it by 2.25
    assert np.allclose(small.pixel_to_table([100, 50]), cal.pixel_to_table([240 + 225, 112.5]))
    assert np.allclose(small.table_to_pixel(small.pixel_to_table([100, 50])), [100, 50], atol=1e-4)


def test_calibration_from_touches_recovers_the_table(tmp_path):
    table_setup.save_lens(frame(MARKERS[:0]), tmp_path / "lens.json")  # once, from the empty mat
    lens = table_setup.load_lens((W, H), tmp_path / "lens.json")
    with pytest.raises(ValueError, match="measured on"):
        table_setup.load_lens((640, 480), tmp_path / "lens.json")
    shot = table_setup.photograph(frame(MARKERS[:0]), frame(), lens)
    assert len(shot["markers"]) == len(MARKERS) and shot["lens_rms_px"] < 1.5
    rng = np.random.default_rng(0)
    stray = np.array([[0.36, -0.27], [0.08, 0.27]])  # bright things that appeared but are not markers
    shot = table_setup.photograph(frame(MARKERS[:0]), frame(np.vstack([MARKERS, stray])), lens)
    assert len(shot["markers"]) == len(MARKERS) + 2
    order = rng.permutation(len(MARKERS))  # touched in any order, with 2 mm of hand error
    touches = np.column_stack([MARKERS[order] + rng.normal(0, 0.002, (len(MARKERS), 2)), np.full(len(MARKERS), -0.225)])
    cal = table_setup.solve(shot, touches, (W, H))
    assert cal.info["fit_rms_m"] < 0.004 and cal.info["runner_up_rms_m"] > 3 * cal.info["fit_rms_m"]
    assert cal.info["table_z_m"] == pytest.approx(-0.225)
    grid = [[x, y] for x in (0.10, 0.20, 0.30, 0.38) for y in (-0.25, 0.0, 0.25)]  # includes points outside the markers
    assert max(np.linalg.norm(cal.pixel_to_table(seen(p)) - p) for p in grid) < 0.008
    again = CameraTableCalibration.load(cal.save(tmp_path / "table.json"))
    assert np.allclose(again.pixel_to_table([900, 500]), cal.pixel_to_table([900, 500])) and again.info["touches"] == 6
    view = again.for_view(640, 480)
    assert np.allclose(view.gemini_point_to_table([500, 500], 640, 480), cal.pixel_to_table([W / 2, H / 2]))


def test_bad_input_is_refused():
    shot = table_setup.photograph(frame(MARKERS[:0]), frame(), table_setup.lens_from_mat(frame(MARKERS[:0])))
    touches = np.column_stack([MARKERS, np.full(len(MARKERS), -0.225)])
    with pytest.raises(ValueError, match="at least 5"):
        table_setup.solve(shot, touches[:4], (W, H))
    moved = touches.copy()
    moved[0, :2] += [0.06, 0.05]  # the tip was nowhere near a marker
    with pytest.raises(ValueError, match="disagree"):
        table_setup.solve(shot, moved, (W, H))
    with pytest.raises(ValueError, match="not the dark mat"):
        table_setup.lens_from_mat(np.full((H, W, 3), 150, np.uint8))
    assert len(table_setup.find_markers(frame(), frame())) == 0  # nothing new, nothing found: what was there before is ignored


def test_joint_offsets_are_recovered_from_two_rounds_of_touches():
    from scipy.optimize import least_squares

    from rocky.io.real import _gripper_range_and_limits

    kin = _gripper_range_and_limits()[2]
    true = np.radians([0.0, -6.0, -2.5, -8.5, 0.0, 0.0])  # what must be added to the readings
    spots = [[0.14, -0.06, -0.04], [0.13, 0.08, -0.04], [0.18, -0.12, -0.04], [0.22, -0.07, -0.04], [0.16, 0.04, -0.04], [0.25, 0.02, -0.04]]
    readings = []
    for wrist in (0.6, 1.3):  # two gripper angles
        for spot in spots:
            def miss(v):
                return table_setup.jaw_tip(kin, [v[0], v[1], v[2], wrist, 0.2, 0.0]) - spot
            starts = [[pan, lift, elbow] for pan in (-0.5, 0.5) for lift, elbow in ((-0.1, 1.2), (0.6, 0.2), (0.3, 0.7))]
            v = min((least_squares(miss, s0).x for s0 in starts), key=lambda v: np.linalg.norm(miss(v)))
            assert np.linalg.norm(miss(v)) < 1e-6
            readings.append(np.array([v[0], v[1], v[2], wrist, 0.2, 0.0]) - true)
    fit = table_setup.fit_joint_offsets(kin, readings, len(spots))
    assert fit["before"]["height_rms_mm"] > 5 and fit["after"]["height_rms_mm"] < 0.2 and fit["after"]["round_gap_mm"] < 0.2
    assert np.allclose(np.degrees(fit["offsets"]), np.degrees(true), atol=0.3)
    with pytest.raises(ValueError, match="two rounds"):
        table_setup.fit_joint_offsets(kin, readings[:7], len(spots))
