"""Object pointing with Gemini Robotics-ER: an image in, named points on the table out.

    points = point_objects(client, png_bytes, ["red block", "blue can"])
    xy = calibration.gemini_point_to_table(points[0]["point"], width, height)

Also measures pointing error against the simulator's true positions:
    uv run python -m rocky.perception.pointing --scenes 10 --gemini-mode auto
"""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path

import numpy as np

from rocky.perception.calibration import sim_calibration

REPO = Path(__file__).resolve().parents[2]
# Wording follows the pointing example in Google's Robotics-ER docs (points are [y, x], 0 to 1000).
POINT_PROMPT = (
    "Point to the following items in the image: {names}. Point to the centre of each item. "
    'The answer should follow the json format: [{{"point": <point>, "label": <label1>}}, ...]. '
    "The points are in [y, x] format normalized to 0-1000. Use exactly the labels given. "
    "If an item is not visible, leave it out."
)


def png_bytes(frame: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="PNG")
    return buf.getvalue()


def parse_points(text: str) -> list[dict]:
    """Pull the JSON list out of a reply and keep only well-formed, in-range points."""
    match = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if not match:
        return []
    try:
        raw = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for item in raw if isinstance(raw, list) else []:
        p = item.get("point") if isinstance(item, dict) else None
        if (isinstance(p, list) and len(p) == 2 and all(isinstance(c, (int, float)) for c in p)
                and all(0 <= c <= 1000 for c in p) and isinstance(item.get("label"), str)):
            out.append(dict(point=[float(p[0]), float(p[1])], label=item["label"]))
    return out


def point_objects(client, image_png: bytes, names: list[str], tag: str = "pointing", **options) -> list[dict]:
    reply = client.call("spatial", POINT_PROMPT.format(names=", ".join(names)), images=[image_png], tag=tag, **options)
    return parse_points(reply.text)


# ---- measurement against sim ground truth -----------------------------------------------
PALETTE = [("red", (0.85, 0.15, 0.15, 1)), ("blue", (0.15, 0.3, 0.85, 1)), ("orange", (0.95, 0.5, 0.1, 1)),
           ("purple", (0.55, 0.2, 0.7, 1)), ("white", (0.95, 0.95, 0.95, 1)), ("black", (0.08, 0.08, 0.08, 1))]
NOUN = {"box": "block", "cylinder": "cylinder", "sphere": "ball"}


def random_scene(rng: np.random.Generator):
    """1 to 3 objects of different colours, not overlapping. Returns (SceneSpec, {object name: spoken label})."""
    from rocky.sim.scene import ObjectSpec, SceneSpec

    n = int(rng.integers(1, 4))
    colours = rng.permutation(len(PALETTE))[:n]
    objects, labels, placed = [], {}, []
    for ci in colours:
        colour, rgba = PALETTE[ci]
        shape = str(rng.choice(["box", "cylinder", "sphere"]))
        r = float(rng.uniform(0.0125, 0.025))
        size = {"box": tuple(rng.uniform(0.0125, 0.025, 3)), "cylinder": (r, float(rng.uniform(0.015, 0.035))), "sphere": (r,)}[shape]
        for _ in range(200):
            pos = (float(rng.uniform(0.16, 0.36)), float(rng.uniform(-0.2, 0.2)))
            if all(np.hypot(pos[0] - q[0], pos[1] - q[1]) > 0.07 for q in placed):
                break
        placed.append(pos)
        name = f"{colour}_{NOUN[shape]}"
        objects.append(ObjectSpec(name=name, shape=shape, size=size, pos=pos, rgba=rgba))
        labels[name] = f"{colour} {NOUN[shape]}"
    return SceneSpec(objects=objects, target=None, interaction="touch"), labels


def measure(client, n_scenes: int = 10, seed: int = 0, width: int = 640, height: int = 480, out_dir: Path | None = None) -> dict:
    """Pointing error in table coordinates over random sim scenes."""
    from rocky.io.backends import SimBackend

    rng = np.random.default_rng(seed)
    rows, missed, asked = [], 0, 0
    for i in range(n_scenes):
        spec, labels = random_scene(rng)
        robot = SimBackend(spec)
        robot.data.qpos[robot.qadr[:5]] = [1.6, -1.6, 1.5, 1.0, 0.0]  # swing the arm aside so it does not hide objects
        import mujoco

        mujoco.mj_forward(robot.model, robot.data)
        frame = robot.look("overhead", width, height)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"scene_{i}.png").write_bytes(png_bytes(frame))
        cal = sim_calibration(robot.model, robot.data, "overhead", width, height)
        points = {p["label"]: p["point"] for p in point_objects(client, png_bytes(frame), list(labels.values()),
                                                                   tag=f"pointing_sim/scene{i}")}
        for name, label in labels.items():
            asked += 1
            truth = robot.locate(name)
            if label not in points:
                missed += 1
                rows.append(dict(scene=i, object=name, found=False))
                continue
            est = cal.gemini_point_to_table(points[label], width, height)
            # The point lands on the object's top face, which the overhead camera sees shifted outward.
            cam = robot.data.cam_xpos[robot.model.camera("overhead").id]
            top = 2 * robot.object_spec(name).half_height
            corrected = cam[:2] + (est - cam[:2]) * (cam[2] - top) / cam[2]
            rows.append(dict(scene=i, object=name, found=True, truth=truth[:2].tolist(), estimate=est.tolist(),
                             error_m=float(np.linalg.norm(est - truth[:2])),
                             error_height_corrected_m=float(np.linalg.norm(corrected - truth[:2]))))
    err = np.array([r["error_m"] for r in rows if r["found"]])
    corr = np.array([r["error_height_corrected_m"] for r in rows if r["found"]])
    stats = lambda a: dict(mean_cm=float(a.mean() * 100), median_cm=float(np.median(a) * 100), p90_cm=float(np.percentile(a, 90) * 100),
                           max_cm=float(a.max() * 100)) if len(a) else {}
    return dict(model=client.jobs["spatial"], scenes=n_scenes, objects=asked, missed=missed, image=[width, height],
                error=stats(err), error_height_corrected=stats(corr),
                within_2cm=float(np.mean(err <= 0.02)) if len(err) else None, rows=rows)


def main(argv=None):
    from rocky.brain.gemini import GeminiClient

    p = argparse.ArgumentParser(description="Measure Gemini pointing error against sim ground truth")
    p.add_argument("--scenes", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gemini-mode", choices=["replay", "live", "auto"])
    p.add_argument("--spatial-model", help="override the configured spatial model for this measurement")
    args = p.parse_args(argv)
    out = REPO / "experiments" / "results" / "perception_sim"
    client = GeminiClient.from_config(mode=args.gemini_mode)
    if args.spatial_model:
        client.jobs["spatial"] = args.spatial_model
    result = measure(client, args.scenes, args.seed, out_dir=out / "frames")
    (out / f"pointing_{client.jobs['spatial']}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
