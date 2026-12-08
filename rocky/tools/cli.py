"""`rocky` command-line tool: the tool layer from a shell.

    rocky reset                 fresh sim scene (also clears a stop)
    rocky look --out frame.png  save the current camera frame
    rocky joints                joint positions
    rocky locate block          object position on the table
    rocky skills                list skills and their arguments
    rocky run-skill push --args '{"object": "block"}'
    rocky stop                  cut torque
    rocky say "push the block to the target" --gemini-mode auto
    rocky do "pick up the block and tap it on the table" --gemini-mode auto   any task: Gemini writes a plan, sim practises it
    rocky curious --gemini-mode auto --steps 1000000   learn to push an object no learned skill covers
    rocky train-skill --spec '{"reward_file": "experiments/rewards/manual.py", "steps": 200000}'
    rocky calibrate leader      by-hand calibration of one arm (also: follower); `calibrate table` maps the overhead camera to the table
    rocky teleop                the leader arm drives the simulated follower (run under mjpython)
    rocky teleop --follower real   the leader arm drives the real follower
    rocky --backend real joints    read the real follower (also: look --camera wrist|overhead|...)
    rocky camera-feed              publish every camera so programs without camera permission can look
    rocky stream                   phone page with every camera live (see rocky/tools/stream.py)

The sim backend keeps its state in runs/sim_state.json between calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rocky.io.backends import RealBackend, SimBackend
from rocky.sim.scene import SceneSpec
from rocky.tools.api import Rocky

REPO = Path(__file__).resolve().parents[2]
STATE = REPO / "runs" / "sim_state.json"


def _scene_from_file(path: Path) -> SceneSpec:
    return SceneSpec.from_dict(json.loads(path.read_text()))


def _load(backend: str, state_path: Path, max_speed: float | None = None):
    if backend == "real":
        return RealBackend(max_joint_speed=max_speed)
    if state_path.exists():
        return SimBackend.from_state(json.loads(state_path.read_text()))
    return SimBackend()


def _save(robot, state_path: Path) -> None:
    if isinstance(robot, SimBackend):
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(robot.save_state()))


def _note(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _learner(a, rocky, client):
    """The learning step for `say --learn` and `listen --learn`, or None without the flag or on a dry run.
    A real arm is put down first: the search takes minutes and the arm should not hold a pose for them."""
    if not a.learn or a.dry_run:
        return None
    from rocky.brain.command import learner_for

    real = a.backend == "real"
    return learner_for(rocky, client, log=_note, before=(lambda: rocky.run_skill("rest", {})) if real else None)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rocky", description="Rocky tool layer")
    p.add_argument("--backend", choices=["sim", "real"], default="sim")
    p.add_argument("--state", type=Path, default=STATE, help="sim state file")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("reset", help="fresh sim scene; clears a stop")
    s.add_argument("--scene", type=Path, help="scene spec JSON: {objects: [{name, shape, size, pos, mass, friction}], target: [x, y]}")
    s = sub.add_parser("look", help="save the current camera frame")
    s.add_argument("--camera", help="sim: overhead (default) or front; real: wrist (default) or a name in data/hardware.json")
    s.add_argument("--out", type=Path, default=Path("frame.png"))
    sub.add_parser("joints", help="joint positions (rad)")
    s = sub.add_parser("locate", help="object position on the table (m)")
    s.add_argument("name")
    sub.add_parser("skills", help="list skills")
    s = sub.add_parser("run-skill", help="run a skill through the safety shim")
    s.add_argument("name")
    s.add_argument("--args", default="{}", help="skill arguments as JSON")
    s.add_argument("--record", type=Path, help="save a GIF of the run (sim only)")
    s.add_argument("--arm", action="store_true", help="real arm only: turn torque on for this skill (it goes limp again when the skill ends)")
    s.add_argument("--max-speed", type=float, help="real arm only: joint speed cap in rad/s (default: the starting cap)")
    sub.add_parser("stop", help="cut torque")
    s = sub.add_parser("say", help="typed command: Gemini sees a frame and calls skills")
    s.add_argument("text")
    s.add_argument("--gemini-mode", choices=["replay", "live", "auto"])
    s.add_argument("--dry-run", action="store_true", help="show the skill calls without running them")
    s.add_argument("--arm", action="store_true", help="real arm only: turn torque on so the skill calls can run")
    s.add_argument("--max-speed", type=float, help="real arm only: joint speed cap in rad/s (default: the starting cap)")
    s.add_argument("--learn", action="store_true", help="let Gemini ask for a missing skill to be learned in sim, then use it")
    s = sub.add_parser("listen", help="spoken command: record a clip (or read --wav), transcribe it, then as `say`")
    s.add_argument("--seconds", type=float, default=5, help="how long to record from the microphone")
    s.add_argument("--wav", type=Path, help="use this WAV clip instead of the microphone")
    s.add_argument("--gemini-mode", choices=["replay", "live", "auto"])
    s.add_argument("--dry-run", action="store_true", help="show the skill calls without running them")
    s.add_argument("--arm", action="store_true", help="real arm only: turn torque on so the skill calls can run")
    s.add_argument("--max-speed", type=float, help="real arm only: joint speed cap in rad/s (default: the starting cap)")
    s.add_argument("--learn", action="store_true", help="let Gemini ask for a missing skill to be learned in sim, then use it")
    s = sub.add_parser("scan", help="real arm: find the objects on the table with the overhead camera and start following them")
    s.add_argument("--gemini-mode", choices=["replay", "live", "auto"])
    s.add_argument("--no-gemini", action="store_true", help="geometry only: objects are boxes called object_1, ...")
    s = sub.add_parser("scene-spec", help="Gemini turns the overhead frame into a scene spec for the sim lab")
    s.add_argument("--gemini-mode", choices=["replay", "live", "auto"])
    s.add_argument("--out", type=Path, help="write the spec JSON here (usable with `rocky reset --scene`)")
    s = sub.add_parser("curious", help="curiosity pass: find an unfamiliar object and train a push skill for it in sim")
    s.add_argument("--gemini-mode", choices=["replay", "live", "auto"])
    s.add_argument("--steps", type=int, default=1_000_000)
    s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("do", help="typed or spoken command, any task: Gemini writes a step plan, sim practises it, then it runs (real arm: after a sim rehearsal)")
    s.add_argument("text", nargs="?", help="the command; leave it out to speak it (--wav or the microphone)")
    s.add_argument("--wav", type=Path, help="a spoken command: transcribe this WAV clip")
    s.add_argument("--seconds", type=float, default=5, help="how long to record from the microphone when no text or --wav is given")
    s.add_argument("--gemini-mode", choices=["replay", "live", "auto"])
    s.add_argument("--dry-run", action="store_true", help="work the plan out and practise it, but do not run it")
    s.add_argument("--arm", action="store_true", help="real arm only: turn torque on so the plan can run")
    s.add_argument("--max-speed", type=float, help="real arm only: joint speed cap in rad/s (default: the starting cap)")
    s.add_argument("--relearn", action="store_true", help="write a new plan even if the plan library has one for this command")
    s = sub.add_parser("learn", help="learn a skill for one object on the table in sim (what `say --learn` does when Gemini asks)")
    s.add_argument("interaction", choices=["pick_place"])
    s.add_argument("object", help="object name, as `scan` (real) or the scene (sim) has it")
    s.add_argument("--gemini-mode", choices=["replay", "live", "auto"])
    s.add_argument("--no-gemini", action="store_true", help="default mass and friction ranges, no revision")
    s = sub.add_parser("train-skill", help="train a policy in sim and score it on the held-out set")
    s.add_argument("--spec", required=True, help='JSON: {"reward_file": ..., "steps": ..., "seed": ...}')
    s = sub.add_parser("calibrate", help="calibrate one real arm by hand, or the table against the overhead camera (torque stays off)")
    s.add_argument("role", choices=["leader", "follower", "table"])
    s = sub.add_parser("teleop", help="the leader arm drives the follower through the safety shim")
    s.add_argument("--follower", choices=["sim", "real"], default="sim")
    s.add_argument("--seconds", type=float, help="stop after this long (default: until Ctrl-C)")
    s = sub.add_parser("cameras", help="save one frame per camera index, to find the follower's camera")
    s.add_argument("--out", type=Path, default=REPO / "runs" / "cameras")
    s = sub.add_parser("camera-feed", help="keep the follower's camera open and publish frames for other programs")
    s.add_argument("--hz", type=float, default=5.0)
    s = sub.add_parser("stream", help="serve a live page of every camera feed, for a phone")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--cameras", nargs="+", help="camera names (default: from data/hardware.json)")
    s.add_argument("--demo", action="store_true", help="moving test pictures instead of the feed files")
    a = p.parse_args(argv)

    robot = None
    try:
        if a.cmd == "stop" and a.backend == "real":
            from rocky.io.real import cut_torque

            cut_torque()
            print(json.dumps(dict(stopped=True)))
            return 0
        if a.cmd == "look" and a.backend == "real":
            from PIL import Image

            from rocky.io.real import grab_frame

            camera = a.camera or "wrist"
            Image.fromarray(grab_frame(camera)).save(a.out)
            print(json.dumps(dict(saved=str(a.out), camera=camera)))
            return 0
        if a.cmd == "camera-feed":
            from rocky.io.real import serve_camera

            print("Publishing the cameras. Ctrl-C to stop.", file=sys.stderr)
            print(json.dumps(serve_camera(a.hz)))
            return 0
        if a.cmd == "stream":
            from rocky.tools.stream import serve

            serve(a.host, a.port, a.cameras, a.demo)
            return 0
        if a.cmd == "cameras":
            from rocky.io.real import snapshot_cameras

            print(json.dumps(snapshot_cameras(a.out), indent=1))
            return 0
        if a.cmd in ("calibrate", "teleop"):
            from rocky.tools import teleop

            if a.cmd == "calibrate" and a.role == "table":
                from rocky.perception import table_setup

                out = table_setup.run()
            elif a.cmd == "calibrate":
                out = teleop.calibrate(a.role)
            else:
                out = (teleop.teleop_real if a.follower == "real" else teleop.teleop_sim)(a.seconds)
            print(json.dumps(out, indent=1))
            return 0
        if a.cmd == "reset":
            if a.backend == "real":
                raise ValueError("reset is for the sim scene; the real arm has no scene to reset")
            robot = SimBackend(_scene_from_file(a.scene) if a.scene else None)
            _save(robot, a.state)
            print(json.dumps(dict(reset=True, objects=robot.object_names())))
            return 0

        robot = _load(a.backend, a.state, getattr(a, "max_speed", None))
        rocky = Rocky(robot)
        if a.cmd in ("run-skill", "say", "listen", "do") and a.backend == "real" and not getattr(a, "dry_run", False):
            if not a.arm:
                raise ValueError("running a skill on the real arm turns its torque on; pass --arm to allow that")
            robot.arm()
        if a.cmd == "look":
            camera = a.camera or "overhead"
            rocky.look(camera, a.out)
            out = dict(saved=str(a.out), camera=camera)
        elif a.cmd == "joints":
            out = rocky.joints()
        elif a.cmd == "locate":
            out = rocky.locate(a.name)
        elif a.cmd == "skills":
            out = rocky.skills()
        elif a.cmd == "run-skill":
            frames = []
            if a.record and a.backend == "sim":
                from PIL import Image

                def grab():
                    if round(robot.data.time / robot.control_dt) % 2 == 0:
                        frames.append(Image.fromarray(robot.look("front", 480, 360)))

                robot.on_step = grab
            out = rocky.run_skill(a.name, json.loads(a.args))
            if frames:
                frames[0].save(a.record, save_all=True, append_images=frames[1:], duration=100, loop=0)
                out["recording"] = str(a.record)
        elif a.cmd == "stop":
            out = rocky.stop()
        elif a.cmd == "say":
            from rocky.brain.command import run_command
            from rocky.brain.gemini import GeminiClient

            client = GeminiClient.from_config(mode=a.gemini_mode)
            if a.backend == "real":
                robot.scan(client)  # what is on the table now, named by Gemini
            out = run_command(a.text, rocky, client, execute=not a.dry_run, learner=_learner(a, rocky, client))
        elif a.cmd == "do":
            from rocky.brain import author
            from rocky.brain.gemini import GeminiClient
            from rocky.perception.pointing import png_bytes

            client = GeminiClient.from_config(mode=a.gemini_mode)
            real = a.backend == "real"
            text = a.text
            if not text:
                from rocky.brain import voice

                text = voice.transcribe(client, a.wav.read_bytes() if a.wav else voice.record(a.seconds))
                _note(f"heard: {text!r}")
                if not text:
                    raise ValueError("nothing was heard")
            if real:
                robot.scan(client)
            out = author.do(text, robot, client, png_bytes(rocky.look("overhead")), execute=not a.dry_run, relearn=a.relearn, log=_note,
                            before_learning=(lambda: rocky.run_skill("rest", {})) if real and not a.dry_run else None,
                            after_run=(lambda: rocky.run_skill("rest", {})) if real else None)
        elif a.cmd == "listen":
            from rocky.brain.gemini import GeminiClient
            from rocky.brain.voice import listen_and_run

            client = GeminiClient.from_config(mode=a.gemini_mode)
            if a.backend == "real":
                robot.scan(client)
            out = listen_and_run(rocky, client, seconds=a.seconds, wav_path=a.wav, execute=not a.dry_run,
                                 learner=_learner(a, rocky, client))
        elif a.cmd == "scan":
            if a.backend != "real":
                raise ValueError("scan is for the real table; the sim scene already knows its objects")
            client = None
            if not a.no_gemini:
                from rocky.brain.gemini import GeminiClient

                client = GeminiClient.from_config(mode=a.gemini_mode)
            out = robot.scan(client)
        elif a.cmd == "scene-spec":
            from rocky.brain.gemini import GeminiClient

            out = rocky.scene_spec(GeminiClient.from_config(mode=a.gemini_mode))
            if a.out and out["spec"]:
                a.out.write_text(json.dumps(out["spec"], indent=1))
        elif a.cmd == "curious":
            if a.backend != "sim":
                raise ValueError("the curiosity loop is sim only")
            from rocky.brain.curiosity import explore
            from rocky.brain.gemini import GeminiClient

            out = explore(rocky, GeminiClient.from_config(mode=a.gemini_mode), steps=a.steps, seed=a.seed,
                          log=lambda m: print(m, file=sys.stderr, flush=True))
        elif a.cmd == "learn":
            from rocky.brain.command import learner_for
            from rocky.perception.pointing import png_bytes

            client = None
            if not a.no_gemini:
                from rocky.brain.gemini import GeminiClient

                client = GeminiClient.from_config(mode=a.gemini_mode)
            out = learner_for(rocky, client, log=_note)(a.interaction, a.object, png_bytes(rocky.look("overhead")))
        elif a.cmd == "train-skill":
            out = rocky.train_skill(json.loads(a.spec))
        if a.backend == "real" and robot.armed and not robot.shim.stopped and not (a.cmd == "run-skill" and a.name == "rest"):
            # torque goes off when this command ends, and a limp arm falls onto whatever is under it
            out["rest"] = rocky.run_skill("rest", {})
        _save(robot, a.state)
    except (NotImplementedError, KeyError, ValueError, LookupError, RuntimeError, ConnectionError) as exc:
        print(json.dumps(dict(error=str(exc.args[0] if exc.args else exc))))
        return 1
    finally:
        if isinstance(robot, RealBackend):
            robot.close()
    print(json.dumps(out, indent=1))
    return 0 if out.get("success", True) else 2


if __name__ == "__main__":
    sys.exit(main())
