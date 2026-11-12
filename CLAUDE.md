# Rocky

SO-101 arm with a camera. A command loop (Gemini Robotics ER 2 calls existing skills) and a
curiosity loop (sim lab trains new skills) share one skill library. Full plan: `Rocky Build Plan v2.md`.

## Rules

1. Sim first. Every new motion runs in the MuJoCo viewer before it runs on hardware.
2. No motor writes outside the safety shim (`rocky/io/safety.py`). The shim and its tests come first.
3. Real-arm runs happen only while Arav is at the desk.
4. Generated reward code runs in the sandbox and in sim. It never runs against the arm.
5. Every Gemini call is logged with its prompt, image, and reply (`data/gemini_logs/`), so experiments can be replayed.
6. The Gemini key lives in `.env` and is a restricted key (unrestricted keys get a 403).

When the arm is not connected, all work is sim-only and nothing may assume hardware.
Success is always measured by the fixed success check, never by the reward.

## Commands

- `uv sync` — install (Python 3.12)
- `uv run pytest` — tests
- `uv run python -m rocky.learn.train --config experiments/configs/push_manual.yaml --seed 0` — train SAC
- `uv run python -m rocky.learn.evaluate <policy.zip>` — score on `experiments/heldout.json`
- `uv run python -m rocky.learn.plots --results experiments/results/push_rewards` — report figures
- `uv run rocky --help` — tool layer CLI (`look`, `joints`, `run-skill`, `stop`)

## Layout

```
rocky/io/          safety shim, robot backends (sim, real stub)
rocky/perception/  table calibration, Gemini pointing, tracker
rocky/skills/      scripted skills, policy loader, registry
rocky/sim/         scene builder, Gymnasium envs, randomization, vendored SO-101 model
rocky/learn/       SAC training, reward loop, sandbox, eval
rocky/brain/       voice session, function declarations, curiosity
rocky/tools/       CLI and MCP server
experiments/       configs, seeds, results for EC518
data/              calibration, demos, Gemini logs
```
