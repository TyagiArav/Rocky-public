"""Camera image -> scene spec: Gemini says what is on the table, geometry says where and how big.

    estimate = scene_from_image(client, png, calibration, width, height, camera_xyz)
    estimate.spec        # a validated SceneSpec the sim lab can build, or None
    estimate.problems    # why objects were dropped or adjusted

Gemini (the spatial job, Robotics-ER) is asked only for what it is good at: a 2-D box around each
loose object, the nearest primitive shape, a colour, and a guess at the height. Position and
footprint come from the table calibration, with a correction for the camera looking at tall
objects from the side. Height cannot be measured from one overhead view, so it stays a guess.

Measure it against the simulator's true scenes:
    uv run python -m rocky.perception.scene_spec --scenes 10 --gemini-mode auto
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rocky.sim.scene import HALF_HEIGHT_MAX_M, SHAPES, SIZE_RANGE_M, TABLE_X, TABLE_Y, SceneSpec

REPO = Path(__file__).resolve().parents[2]
MAX_OBJECTS = 6
HEIGHT_RANGE_CM = (1.0, 200 * HALF_HEIGHT_MAX_M)
# Height is the one size a top-down picture cannot show. When a second camera sees the table from the side, its
# frame goes along and the model reads heights from it.
SIDE_PROMPT = (
    "\nThe second picture shows the same table and the same objects from the side and a little above; the robot arm is "
    "at the back. Use it only for height_cm: in it you can see how tall each object stands. Compare an object's height "
    "with its own width, which both pictures show, and with the other objects. A tall object such as a standing can "
    "or bottle looks short from above, so trust the side picture for it. Detect and box objects in the first picture only."
)
# Box format follows the object-detection example in Google's Robotics-ER docs.
SCENE_PROMPT = (
    "This is a top-down view of a table in front of a robot arm. Detect every loose object lying on the "
    "table. Do not include the robot arm, its base, the table itself, or flat markers drawn on the table. "
    "Return a JSON list with one entry per object, at most {max_objects}:\n"
    '[{{"label": <two or three words, e.g. "red block">, "shape": <"box", "cylinder" or "sphere", whichever '
    'simple solid is closest; "cylinder" means standing upright>, "box_2d": [ymin, xmin, ymax, xmax], '
    '"height_cm": <your estimate of how tall the object stands above the table>, "rgb": [r, g, b]}}, ...]\n'
    "box_2d is normalized to 0-1000 and should fit the whole visible object tightly. rgb is the object's main "
    "colour, 0-255. If there are no objects, return []."
)


@dataclass
class SceneEstimate:
    spec: SceneSpec | None
    detections: list[dict] = field(default_factory=list)  # one per object kept, parallel to spec.objects
    problems: list[str] = field(default_factory=list)  # dropped or adjusted objects, in plain words
    reply_text: str = ""

    @property
    def ok(self) -> bool:
        return self.spec is not None


def parse_detections(text: str) -> tuple[list[dict], list[str]]:
    """Pull the JSON list out of a reply. Returns (well-formed detections, reasons for the rest)."""
    match = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if not match:
        return [], ["reply contained no JSON list"]
    try:
        raw = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        return [], [f"reply was not valid JSON ({exc.msg})"]
    out, problems = [], []
    for i, item in enumerate(raw if isinstance(raw, list) else []):
        if not isinstance(item, dict):
            problems.append(f"entry {i} is not an object")
            continue
        label, box, shape = item.get("label"), item.get("box_2d"), item.get("shape")
        if not isinstance(label, str) or not label.strip():
            problems.append(f"entry {i} has no label")
        elif shape not in SHAPES:
            problems.append(f"{label!r}: shape {shape!r} is not one of {list(SHAPES)}")
        elif not (isinstance(box, list) and len(box) == 4 and all(isinstance(c, (int, float)) and 0 <= c <= 1000 for c in box)
                  and box[2] > box[0] and box[3] > box[1]):
            problems.append(f"{label!r}: bad box_2d {box!r}")
        else:
            h, rgb = item.get("height_cm"), item.get("rgb")
            out.append(dict(
                label=label.strip(), shape=shape, box_2d=[float(c) for c in box],
                height_cm=float(h) if isinstance(h, (int, float)) and h == h and h > 0 else None,
                rgb=[int(c) for c in rgb] if isinstance(rgb, list) and len(rgb) == 3
                and all(isinstance(c, (int, float)) and 0 <= c <= 255 for c in rgb) else None))
    return out, problems


def _name(label: str, taken: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") or "object"
    if base in ("target", "table", "lookat"):
        base += "_object"
    name, n = base, 2
    while name in taken:
        name, n = f"{base}_{n}", n + 1
    taken.add(name)
    return name


def footprint(det: dict, calibration, width: int, height: int, camera_xyz=None, height_m: float | None = None) -> dict:
    """Table position and half-extents of one detection.

    The image box bounds the object's silhouette, and the calibration maps that silhouette onto the
    table plane. An object with height is seen partly from the side, so its silhouette on the table is
    larger than its base and leans away from the point under the camera: an edge at height h lands
    H / (H - h) times as far from that point as it really is (H is the camera's height). With the
    camera position known, each silhouette edge is pulled back by that factor when it belongs to the
    object's top. Without it the silhouette is used as is.
    """
    ymin, xmin, ymax, xmax = det["box_2d"]
    corners = [calibration.pixel_to_table([x / 1000 * width, y / 1000 * height])
               for x, y in ((xmin, ymin), (xmax, ymin), (xmin, ymax), (xmax, ymax))]
    lo, hi = np.min(corners, axis=0), np.max(corners, axis=0)
    if camera_xyz is not None and height_m:
        cam, H = np.asarray(camera_xyz[:2], dtype=float), float(camera_xyz[2])
        if det["shape"] == "sphere":
            # A ball of radius r casts a disc of radius about r H / (H - r) centred H / (H - r) times too far out.
            half = float(np.mean(hi - lo) / 2)
            r = half * H / (H + half)
            centre = cam + ((lo + hi) / 2 - cam) * (H - r) / H
            return dict(pos=centre, half=np.array([r, r]))
        k = (H - height_m) / H
        lo_r, hi_r = lo - cam, hi - cam
        # The edge farther from the camera's foot point is a top edge. The nearer edge is a base edge
        # unless the object sits under the camera, where both visible edges are top edges.
        lo = cam + np.where(lo_r < 0, lo_r * k, lo_r)
        hi = cam + np.where(hi_r > 0, hi_r * k, hi_r)
    return dict(pos=(lo + hi) / 2, half=(hi - lo) / 2)


def detections_to_spec(detections: list[dict], calibration, width: int, height: int, camera_xyz=None) -> SceneEstimate:
    """Turn parsed detections into a validated SceneSpec. Objects that cannot be placed are dropped."""
    objects, kept, problems, taken = [], [], [], set()
    lo, hi = SIZE_RANGE_M
    for det in detections[:MAX_OBJECTS]:
        label = det["label"]
        h_cm = det["height_cm"]
        if h_cm is None:
            h_cm = 3.0
            problems.append(f"{label!r}: no height estimate, assumed {h_cm:g} cm")
        h_cm = float(np.clip(h_cm, *HEIGHT_RANGE_CM))
        fp = footprint(det, calibration, width, height, camera_xyz, h_cm / 100)
        pos, half = fp["pos"], fp["half"]
        if not (np.all(np.isfinite(pos)) and TABLE_X[0] <= pos[0] <= TABLE_X[1] and TABLE_Y[0] <= pos[1] <= TABLE_Y[1]):
            problems.append(f"{label!r}: dropped, centre {np.round(pos, 3).tolist()} is off the usable table area")
            continue
        if det["shape"] == "box":
            size = [half[0], half[1], h_cm / 200]
        elif det["shape"] == "cylinder":
            size = [float(np.mean(half)), h_cm / 200]
        else:
            size = [float(np.mean(half))]
        tall = det["shape"] in ("box", "cylinder")  # their last size is half the height, which may exceed the width range
        clipped = [float(np.clip(s, lo, HALF_HEIGHT_MAX_M if tall and i == len(size) - 1 else hi)) for i, s in enumerate(size)]
        if not np.allclose(clipped, size):
            problems.append(f"{label!r}: size {np.round(size, 3).tolist()} m clipped to the {lo}-{hi} m range the sim supports")
        obj = dict(name=_name(label, taken), shape=det["shape"], size=clipped, pos=[float(pos[0]), float(pos[1])])
        if det["rgb"]:
            obj["rgba"] = [c / 255 for c in det["rgb"]] + [1.0]
        objects.append(obj)
        kept.append(dict(det, name=obj["name"]))
    if len(detections) > MAX_OBJECTS:
        problems.append(f"{len(detections) - MAX_OBJECTS} objects beyond the first {MAX_OBJECTS} were ignored")
    if not objects:
        return SceneEstimate(None, [], problems + ["no usable objects"])
    try:
        spec = SceneSpec.from_dict(dict(objects=objects, target=None, interaction="touch"))
    except ValueError as exc:
        return SceneEstimate(None, [], problems + [f"scene spec rejected: {exc}"])
    return SceneEstimate(spec, kept, problems)


def scene_from_image(client, image_png: bytes, calibration, width: int, height: int, camera_xyz=None,
                     tag: str = "scene_spec", side_png: bytes | None = None, **options) -> SceneEstimate:
    """One Gemini call on one frame, then geometry. `camera_xyz` enables the tall-object correction.
    `side_png`, a view of the same table from the side, is sent along for the height guesses."""
    prompt = SCENE_PROMPT.format(max_objects=MAX_OBJECTS) + (SIDE_PROMPT if side_png else "")
    reply = client.call("spatial", prompt, images=[image_png] + ([side_png] if side_png else []), tag=tag, **options)
    detections, problems = parse_detections(reply.text)
    estimate = detections_to_spec(detections, calibration, width, height, camera_xyz)
    estimate.problems = problems + estimate.problems
    estimate.reply_text = reply.text
    return estimate


# ---- measurement against sim ground truth -----------------------------------------------
def _extent(obj) -> tuple[np.ndarray, float]:
    """(xy half-extents, height) of an object spec."""
    if obj.shape == "box":
        return np.array(obj.size[:2]), 2 * obj.size[2]
    if obj.shape == "cylinder":
        return np.array([obj.size[0]] * 2), 2 * obj.size[1]
    return np.array([obj.size[0]] * 2), 2 * obj.size[0]


def compare(truth: SceneSpec, estimate: SceneEstimate, match_radius_m: float = 0.04) -> dict:
    """Match estimated objects to true ones by position and report the errors."""
    est = list(estimate.spec.objects) if estimate.ok else []
    rows, used = [], set()
    for t in truth.objects:
        cands = [(float(np.hypot(e.pos[0] - t.pos[0], e.pos[1] - t.pos[1])), j) for j, e in enumerate(est) if j not in used]
        d, j = min(cands, default=(np.inf, None))
        if j is None or d > match_radius_m:
            rows.append(dict(object=t.name, shape=t.shape, found=False))
            continue
        used.add(j)
        e = est[j]
        (t_half, t_h), (e_half, e_h) = _extent(t), _extent(e)
        rows.append(dict(object=t.name, shape=t.shape, found=True, estimated_name=e.name, estimated_shape=e.shape,
                         shape_correct=e.shape == t.shape, position_error_m=d,
                         footprint_error_m=float(np.mean(np.abs(e_half - t_half))),
                         height_true_m=t_h, height_estimated_m=e_h, height_error_m=abs(e_h - t_h)))
    return dict(rows=rows, extra_objects=len(est) - len(used))


def measure(client, n_scenes: int = 10, seed: int = 0, width: int = 640, height: int = 480, out_dir: Path | None = None) -> dict:
    """Scene-spec quality over random sim scenes: valid specs, builds, and errors against the truth."""
    import mujoco

    from rocky.io.backends import SimBackend
    from rocky.perception.calibration import sim_calibration
    from rocky.perception.pointing import png_bytes, random_scene
    from rocky.sim.scene import build_scene

    rng = np.random.default_rng(seed)
    rows, scenes = [], []
    for i in range(n_scenes):
        truth, _ = random_scene(rng)
        robot = SimBackend(truth)
        robot.data.qpos[robot.qadr[:5]] = [1.6, -1.6, 1.5, 1.0, 0.0]  # swing the arm aside so it does not hide objects
        mujoco.mj_forward(robot.model, robot.data)
        frame = robot.look("overhead", width, height)
        cal = sim_calibration(robot.model, robot.data, "overhead", width, height)
        cam = robot.data.cam_xpos[robot.model.camera("overhead").id].copy()
        est = scene_from_image(client, png_bytes(frame), cal, width, height, cam, tag=f"scene_spec_sim/scene{i}")
        builds = False
        if est.ok:
            try:
                build_scene(est.spec)
                builds = True
            except Exception as exc:  # a spec that passes validation should always build; record it if not
                est.problems.append(f"scene did not build: {exc}")
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"scene_{i}_truth.png").write_bytes(png_bytes(frame))
            if builds:
                rebuilt = SimBackend(est.spec)
                rebuilt.data.qpos[rebuilt.qadr[:5]] = [1.6, -1.6, 1.5, 1.0, 0.0]
                mujoco.mj_forward(rebuilt.model, rebuilt.data)
                (out_dir / f"scene_{i}_rebuilt.png").write_bytes(png_bytes(rebuilt.look("overhead", width, height)))
        cmp = compare(truth, est)
        scenes.append(dict(scene=i, true_objects=len(truth.objects), valid_spec=est.ok, builds=builds,
                           estimated_objects=len(est.spec.objects) if est.ok else 0, extra_objects=cmp["extra_objects"],
                           problems=est.problems, spec=est.spec.to_dict() if est.ok else None, truth=truth.to_dict()))
        rows += [dict(r, scene=i) for r in cmp["rows"]]

    found = [r for r in rows if r["found"]]

    def stats(key, scale=100.0, subset=None):
        a = np.array([r[key] for r in (found if subset is None else subset)]) * scale
        return dict(mean=float(a.mean()), median=float(np.median(a)), max=float(a.max())) if len(a) else {}

    return dict(
        model=client.jobs["spatial"], scenes=n_scenes, image=[width, height],
        valid_specs=sum(s["valid_spec"] for s in scenes), specs_that_build=sum(s["builds"] for s in scenes),
        scenes_with_exact_object_count=sum(s["estimated_objects"] == s["true_objects"] for s in scenes),
        true_objects=len(rows), found=len(found), extra_objects=sum(s["extra_objects"] for s in scenes),
        shape_correct=sum(r["shape_correct"] for r in found),
        position_error_cm=stats("position_error_m"), footprint_half_extent_error_cm=stats("footprint_error_m"),
        height_error_cm=stats("height_error_m"),
        height_error_cm_excluding_spheres=stats("height_error_m", subset=[r for r in found if r["estimated_shape"] != "sphere"]),
        objects=rows, per_scene=scenes)


def main(argv=None):
    from rocky.brain.gemini import GeminiClient

    p = argparse.ArgumentParser(description="Measure camera-to-scene-spec quality against sim ground truth")
    p.add_argument("--scenes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gemini-mode", choices=["replay", "live", "auto"])
    args = p.parse_args(argv)
    out = REPO / "experiments" / "results" / "perception_sim"
    client = GeminiClient.from_config(mode=args.gemini_mode)
    result = measure(client, args.scenes, args.seed, out_dir=out / "scene_spec_frames")
    (out / f"scene_spec_{client.jobs['spatial']}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("objects", "per_scene")}, indent=1))


if __name__ == "__main__":
    main()
