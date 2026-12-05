"""Table calibration on the real rig: overhead-camera pixels -> table position in the robot's frame.

    uv run rocky calibrate table

1. The command photographs the work surface as it is (arm parked, no markers yet).
2. You put five to eight small white markers (paper scraps, about 1 to 2 cm) on the surface, spread
   out, in no regular pattern, all where the gripper tip can touch them. The command photographs it
   again; the markers are whatever became bright between the two pictures, so the ruler, the arm
   and the rest of the room do not matter as long as they have not moved.
3. With torque off, hold the gripper tip on each marker and press Enter. The arm's own joint
   readings say where each marker is in the robot's frame, so no tape measure is involved and
   the result is in the coordinates the skills use.

The camera's lens distortion is measured once, from a picture of the flat mat with nothing on it
(`save_lens`), and kept in data/calibration/overhead_lens.json: it belongs to the camera, not the table.
The tip height at the touches is saved as the table's height below the arm's base.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np

from rocky.perception.calibration import REPO, TABLE_FILE, CameraTableCalibration, Lens, TableCalibration

LENS_FILE = TABLE_FILE.with_name("overhead_lens.json")

MIN_MARKERS, MAX_MARKERS = 5, 12
# The physical tip of the fixed jaw, in the gripper body's frame. The model's tip site sits 7 mm short of it.
JAW_TIP = (-0.011, -0.0002, -0.1044)
MAX_BLOBS = 16  # markers plus stray bright spots (a screen, a nudged ruler) the matching can sort out
MAX_LENS_RMS_PX = 3.0  # how straight the mat's edges must come out
MAX_FIT_RMS_M = 0.008  # touches and markers must agree this well, or the calibration is refused


def mat_mask(bgr: np.ndarray) -> np.ndarray:
    """The dark mat under the middle of the frame, with bright things lying on it filled in."""
    import cv2

    h, w = bgr.shape[:2]
    dark = (cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (7, 7), 0) < 70).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    _, labels = cv2.connectedComponents(dark)
    label = labels[h // 2, w // 2]
    if label == 0:
        raise ValueError("the middle of the overhead frame is not the dark mat; clear the mat and check the camera")
    # The mat bulges outward through the lens, so its convex hull follows its edges and bridges anything
    # bright lying on an edge, such as a ruler.
    outline = max(cv2.findContours((labels == label).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    return cv2.fillConvexPoly(np.zeros((h, w), np.uint8), cv2.convexHull(outline), 1)


def mat_sides(mask: np.ndarray) -> dict[str, np.ndarray]:
    """Outline points of the mat's four sides, corners left out."""
    import cv2

    outline = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0, :].astype(float)
    x0, y0, bw, bh = cv2.boundingRect(outline.astype(np.int32))
    x, y, mx, my = outline[:, 0], outline[:, 1], 0.12 * bw, 0.15 * bh
    wide, tall = (x > x0 + mx) & (x < x0 + bw - mx), (y > y0 + my) & (y < y0 + bh - my)
    return dict(top=outline[(y < y0 + 0.25 * bh) & wide], bottom=outline[(y > y0 + 0.75 * bh) & wide],
                left=outline[(x < x0 + 0.25 * bw) & tall], right=outline[(x > x0 + 0.75 * bw) & tall])


def _off_line(points: np.ndarray, length: float | None = None) -> np.ndarray:
    """Distance of each point from the best line through them. With `length`, the points are first scaled to
    that length along the line, so a lens model cannot look good merely by shrinking the picture."""
    q = points - points.mean(0)
    _, sv, vt = np.linalg.svd(q, full_matrices=False)
    with np.errstate(all="ignore"):  # macOS's matrix library raises spurious warnings on this product
        return (q @ vt[1]) * (1.0 if length is None else length / sv[0])


def fit_lens(lines: list[np.ndarray], size) -> tuple[Lens, float]:
    """The lens distortion that makes these point sets straight lines, and how straight they come out (rms, px).

    Points that stay well off their line are dropped and the fit repeated: glare on the mat's glossy
    border hides stretches of an edge, and the outline then cuts across instead of following it.
    """
    from scipy.optimize import least_squares

    centre, radius = np.array([size[0] / 2, size[1] / 2]), float(np.hypot(*size) / 2)
    lines = [np.asarray(p, dtype=float) for p in lines]
    for _ in range(4):
        lengths = [np.linalg.svd(p - p.mean(0), compute_uv=False)[0] for p in lines]

        def per_line(k):
            return [_off_line(Lens(k, centre, radius).undistort(p), n) for p, n in zip(lines, lengths)]

        fit = least_squares(lambda k: np.concatenate(per_line(k)), np.zeros(2), bounds=(-1.0, 1.0), loss="soft_l1", f_scale=2.0)
        off = per_line(fit.x)
        keep = [np.abs(r) <= max(1.5, 2.5 * float(np.sqrt((r ** 2).mean()))) for r in off]
        if all(k.all() for k in keep) or any(k.sum() < 0.5 * len(k) for k in keep):
            break
        lines = [p[k] for p, k in zip(lines, keep)]
    return Lens(fit.x, centre, radius), float(np.sqrt((np.concatenate(off) ** 2).mean()))


def find_markers(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Centres (u, v) of small compact things that are bright in `after` and were not in `before`."""
    import cv2

    grey = [cv2.GaussianBlur(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.int16) for f in (before, after)]
    new = ((grey[1] - grey[0] > 60) & (grey[1] > 140)).astype(np.uint8)
    n, _, stats, centres = cv2.connectedComponentsWithStats(cv2.morphologyEx(new, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    keep = [i for i in range(1, n) if 200 <= stats[i, 4] <= 5000 and max(stats[i, 2], stats[i, 3]) <= 2.5 * min(stats[i, 2], stats[i, 3])]
    return centres[keep]


def lens_from_mat(bgr: np.ndarray) -> tuple[Lens, float]:
    """The lens distortion, from a frame of the dark mat lying flat on a lighter floor with its four edges in view."""
    lens, rms = fit_lens(list(mat_sides(mat_mask(bgr)).values()), (bgr.shape[1], bgr.shape[0]))
    if rms > MAX_LENS_RMS_PX:
        raise ValueError(f"the mat's edges are still {rms:.1f} px from straight after the lens fit; is the whole mat in view and clear?")
    return lens, rms


def save_lens(bgr: np.ndarray, path: Path = LENS_FILE) -> dict:
    lens, rms = lens_from_mat(bgr)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = dict(lens.to_dict(), size=[bgr.shape[1], bgr.shape[0]], edge_rms_px=round(rms, 2), made=time.strftime("%Y-%m-%d %H:%M"))
    path.write_text(json.dumps(out, indent=1))
    return out


def load_lens(size, path: Path = LENS_FILE) -> tuple[Lens, float]:
    if not path.is_file():
        raise FileNotFoundError(f"no lens measurement at {path}; photograph the flat, empty mat and run table_setup.save_lens on it")
    d = json.loads(path.read_text())
    if list(d["size"]) != list(size):
        raise ValueError(f"the lens was measured on {d['size']} frames, this frame is {list(size)}")
    return Lens(d["k"], d["centre"], d["radius"]), d["edge_rms_px"]


def _mirrored(cal: TableCalibration, at) -> bool:
    """Seen from above, with image v pointing down, the robot's x-to-y turn must appear reversed."""
    o = cal.pixel_to_table(at)
    a, b = cal.pixel_to_table(np.add(at, [1, 0])) - o, cal.pixel_to_table(np.add(at, [0, 1])) - o
    return not a[0] * b[1] - a[1] * b[0] < 0


def match(pixels: np.ndarray, touches_xy: np.ndarray) -> dict:
    """Which marker each touch was on. There may be more markers than touches (stray bright spots).

    Four well-spread touches are tried against every ordered choice of four markers; each choice gives
    a homography, under which every other touch takes the marker it lands nearest. The pairing that
    fits best wins. `pixels` are undistorted marker centres; `touches_xy` are tip positions in the
    robot's frame. Pairings that would need a mirrored view are skipped.
    """
    pixels, touches_xy = np.asarray(pixels, dtype=float), np.asarray(touches_xy, dtype=float)
    m = len(touches_xy)
    spread = lambda idx: min(np.linalg.norm(touches_xy[a] - touches_xy[b]) for a, b in itertools.combinations(idx, 2))
    seed = list(max(itertools.combinations(range(m), 4), key=spread))
    fits: dict[tuple, tuple] = {}
    for quad in itertools.permutations(range(len(pixels)), 4):
        try:
            first = TableCalibration.from_points(pixels[list(quad)], touches_xy[seed])
            if not np.all(np.isfinite(first.H)) or _mirrored(first, pixels[list(quad)].mean(0)):
                continue
            landed = np.array([first.table_to_pixel(t) for t in touches_xy])
        except np.linalg.LinAlgError:
            continue
        order = tuple(int(np.argmin(np.linalg.norm(pixels - p, axis=1))) for p in landed)
        if len(set(order)) < m or order in fits:
            continue
        cal = TableCalibration.from_points(pixels[list(order)], touches_xy)
        err = np.linalg.norm([cal.pixel_to_table(p) - t for p, t in zip(pixels[list(order)], touches_xy)], axis=1)
        fits[order] = (float(np.sqrt((err ** 2).mean())), cal, err)
    if not fits:
        raise ValueError("no pairing of touches and markers is consistent with a camera looking down at the table")
    ranked = sorted(fits.items(), key=lambda kv: kv[1][0])
    order, (rms, cal, err) = ranked[0]
    return dict(order=list(order), H=cal.H, rms_m=rms, max_m=float(err.max()), errors_m=err.tolist(),
                runner_up_rms_m=ranked[1][1][0] if len(ranked) > 1 else float("inf"))


def jaw_tip(kin, q) -> np.ndarray:
    """Where the fixed jaw's physical tip is, in the robot's frame, for a joint vector (radians)."""
    kin.fk(q)
    body = kin.model.site_bodyid[kin.site]
    return kin.data.xpos[body] + kin.data.xmat[body].reshape(3, 3) @ np.array(JAW_TIP)


OFFSET_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")  # the joints whose zero error changes the tip's height


def tips(kin, joints, offsets=None) -> np.ndarray:
    """Jaw-tip positions for raw joint readings, with joint offsets (radians, per joint) added first."""
    q = np.asarray(joints, dtype=float)
    return np.array([jaw_tip(kin, row) for row in (q if offsets is None else q + np.asarray(offsets))])


def fit_joint_offsets(kin, joints, per_round: int) -> dict:
    """Joint-zero corrections from two rounds of touches on the same markers at different gripper angles.

    A correctly zeroed arm reports every touch at one height (the table is flat and taken as level with the
    base) and reports a marker at the same place in both rounds. The offsets for the three pitch joints are
    the ones that make that true. The pan joint's zero cannot be seen this way and does not need to be: it
    only turns the whole frame, which the camera calibration absorbs.
    """
    from scipy.optimize import least_squares

    from rocky.sim.scene import ALL_JOINTS

    q = np.asarray(joints, dtype=float)
    if len(q) != 2 * per_round:
        raise ValueError("joint offsets need two rounds of touches on the same markers")
    which = [ALL_JOINTS.index(n) for n in OFFSET_JOINTS]

    def full(v):
        out = np.zeros(q.shape[1])
        out[which] = v
        return out

    def residual(v):
        p = tips(kin, q, full(v))
        return np.concatenate([p[:, 2] - p[:, 2].mean(), (p[per_round:] - p[:per_round]).ravel()])

    def summary(v):
        p = tips(kin, q, full(v))
        return dict(height_rms_mm=float(np.std(p[:, 2]) * 1000), round_gap_mm=float(np.linalg.norm(p[per_round:] - p[:per_round], axis=1).mean() * 1000))

    fit = least_squares(residual, np.zeros(len(which)), bounds=(-0.5, 0.5))
    return dict(offsets=full(fit.x), offsets_deg={n: round(float(np.degrees(v)), 2) for n, v in zip(OFFSET_JOINTS, fit.x)},
                before=summary(np.zeros(len(which))), after=summary(fit.x))


def from_touch_file(raw: Path, out: Path = TABLE_FILE, offsets_out: Path | None = None) -> dict:
    """Joint offsets (when the file holds two rounds) and the table calibration from one saved run of touches."""
    from rocky.io.real import JOINT_OFFSETS_FILE, _gripper_range_and_limits, joint_offsets

    d = json.loads(Path(raw).read_text())
    kin = _gripper_range_and_limits()[2]
    joints, per_round = np.array(d["joints"]), d.get("per_round", len(d["joints"]))
    report = dict(raw=str(raw))
    offsets_out = JOINT_OFFSETS_FILE if offsets_out is None else offsets_out
    if len(joints) == 2 * per_round:
        fit = fit_joint_offsets(kin, joints, per_round)
        offsets_out.parent.mkdir(parents=True, exist_ok=True)
        offsets_out.write_text(json.dumps(dict(offsets_deg=fit["offsets_deg"], before=fit["before"], after=fit["after"],
                                               made=time.strftime("%Y-%m-%d %H:%M"), source=Path(raw).name), indent=1))
        offsets, report["joint_offsets_deg"], report["joint_fit"] = fit["offsets"], fit["offsets_deg"], dict(before=fit["before"], after=fit["after"])
    else:
        offsets = joint_offsets(offsets_out)
    p = tips(kin, joints, offsets)
    touches = p.reshape(-1, per_round, 3).mean(0)  # a marker touched twice counts once, at the mean
    shot = dict(lens=Lens(**d["lens"]), lens_rms_px=d.get("lens_rms_px", 0.0), markers=np.array(d["markers"]))
    cal = solve(shot, touches, d["size"])
    cal.save(out)
    return dict(report, saved=str(out), fit_rms_mm=round(cal.info["fit_rms_m"] * 1000, 1), fit_max_mm=round(cal.info["fit_max_m"] * 1000, 1),
                table_z_m=round(cal.info["table_z_m"], 3), table_z_spread_mm=round(cal.info["table_z_spread_m"] * 1000, 1))


def photograph(before: np.ndarray, after: np.ndarray, lens: tuple[Lens, float] | None = None) -> dict:
    """Lens and markers from two overhead frames: the surface without markers, then with them."""
    lens, rms = lens or load_lens((after.shape[1], after.shape[0]))
    return dict(lens=lens, lens_rms_px=rms, markers=find_markers(before, after))


def solve(shot: dict, touches: np.ndarray, size) -> CameraTableCalibration:
    """The calibration from one `photograph` and the tip positions (x, y, z) of the touches."""
    touches = np.asarray(touches, dtype=float)
    if len(touches) < MIN_MARKERS:
        raise ValueError(f"need at least {MIN_MARKERS} touches, got {len(touches)}")
    m = match(shot["lens"].undistort(shot["markers"]), touches[:, :2])
    if m["rms_m"] > MAX_FIT_RMS_M:
        raise ValueError(f"touches and markers disagree by {m['rms_m'] * 1000:.1f} mm rms (limit {MAX_FIT_RMS_M * 1000:.0f}); "
                         "a marker moved, or the tip was not on a marker")
    info = dict(camera="overhead", made=time.strftime("%Y-%m-%d %H:%M"), touches=len(touches), fit_rms_m=m["rms_m"], fit_max_m=m["max_m"],
                runner_up_rms_m=m["runner_up_rms_m"], lens_rms_px=shot["lens_rms_px"], table_z_m=float(touches[:, 2].mean()),
                table_z_spread_m=float(np.ptp(touches[:, 2])), marker_pixels=shot["markers"][m["order"]].tolist(), touches_xyz=touches.tolist())
    return CameraTableCalibration(m["H"], shot["lens"], size, info=info)


def run(ask=input, say=print, out: Path = TABLE_FILE) -> dict:
    """The whole procedure on the real rig. Torque stays off throughout."""
    import cv2

    from rocky.io.real import Hardware, HardwareError, _feed_frame, _gripper_range_and_limits, _open_bus, to_radians

    def frame():
        bgr = _feed_frame("overhead")
        if bgr is None:
            raise HardwareError("no live overhead frame; start `uv run rocky camera-feed` first")
        return bgr

    lens = load_lens((frame().shape[1], frame().shape[0]))
    ask("Take every marker off the work surface and park the arm where it will stay for a moment, then press Enter ")
    before = frame()
    ask(f"Now put {MIN_MARKERS} to {MAX_MARKERS} white paper scraps on the surface without moving anything else, hands out of view, then press Enter ")
    time.sleep(1.0)
    bgr = frame()
    shot = photograph(before, bgr, lens)
    n = len(shot["markers"])
    picture = REPO / "runs" / "cameras" / "table_markers.jpg"
    marked = bgr.copy()
    for u, v in shot["markers"]:
        cv2.circle(marked, (int(u), int(v)), 14, (0, 255, 0), 2)
    cv2.imwrite(str(picture), marked)
    say(f"Found {n} new bright things (circled in {picture}).")
    if not MIN_MARKERS <= n <= MAX_BLOBS:
        raise ValueError(f"need {MIN_MARKERS} to {MAX_MARKERS} markers, found {n} things; open the picture to see what was counted, then run this again")
    typed = ask(f"How many scraps did you place? (Enter for {min(n, MAX_MARKERS)}) ").strip()
    touches_wanted = int(typed) if typed else min(n, MAX_MARKERS)
    if not MIN_MARKERS <= touches_wanted <= min(n, MAX_MARKERS):
        raise ValueError(f"need {MIN_MARKERS} to {min(n, MAX_MARKERS)} scraps, got {touches_wanted}")
    low, high, kin = _gripper_range_and_limits()
    bus = _open_bus(Hardware.load().follower_port, "follower")
    touches, joints = [], []
    try:
        bus.disable_torque(num_retry=2)
        say("Torque is off. Close the gripper. Touch the tip of the fixed jaw (the one that does not move) to the middle of each marker, in any order, without moving the marker.")
        def touch(label):
            ask(f"  {label}: hold the tip on it, keep still, press Enter ")
            reads = [to_radians(bus.sync_read("Present_Position", num_retry=2), (low[-1], high[-1])) for _ in range(5)]
            q = np.mean(reads, axis=0)
            tip = jaw_tip(kin, q)
            touches.append(tip.tolist())
            joints.append(q.tolist())
            say(f"    tip at x={tip[0]:.3f} y={tip[1]:.3f} z={tip[2]:.3f} m")

        for i in range(touches_wanted):
            touch(f"marker {i + 1} of {touches_wanted}")
        if ask("Second round, to check the arm's joint calibration: the same markers IN THE SAME ORDER, but with the gripper at a clearly "
               "different angle (steeper or flatter than before). Press Enter to start, or type s to skip ").strip().lower() != "s":
            for i in range(touches_wanted):
                touch(f"second round, marker {i + 1} of {touches_wanted}")
    finally:
        bus.disconnect(disable_torque=True)
    raw = REPO / "runs" / "calibration" / f"table_touches_{time.strftime('%Y%m%d_%H%M%S')}.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text(json.dumps(dict(markers=shot["markers"].tolist(), lens=shot["lens"].to_dict(), lens_rms_px=shot["lens_rms_px"], touches=touches, joints=joints, per_round=touches_wanted, size=[bgr.shape[1], bgr.shape[0]])))
    try:
        return from_touch_file(raw, out)
    except ValueError as exc:
        return dict(saved=None, problem=str(exc), raw=str(raw))
