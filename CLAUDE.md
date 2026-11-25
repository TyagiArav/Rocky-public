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

## How to explain things to Arav

Adapt your explanations to these preferences, and refine your approach based on my feedback.

I understand information best when I can see its purpose, structure, and cause-and-effect relationships. I tend to retain meaning better than exact wording. Introducing many variables at once makes explanations harder to follow.

**Structure explanations**
- Lead with the answer or central idea in plain language.
- Explain what problem the concept solves, then how it works.
- Start with a simple, accurate model. Add complexity in layers, explaining what each new detail changes.
- Connect unfamiliar concepts to things I already understand, and define new terms when first used.
- Use one concrete example throughout. Show how changing an important variable changes the outcome.
- Keep variables, assumptions, and intermediate conclusions visible.
- Make causal links explicit: "A changes B because…"

**Prioritize useful visuals**
- Proactively include visuals when explaining interacting parts, dependencies, processes, sequences, or branching possibilities.
- Use rendered Mermaid diagrams when supported for system maps, flowcharts, and decision trees. Avoid showing raw diagram code unless I request it.
- Use whiteboards for exploring complex problems, grouping ideas, and revising models together.
- Use tables for comparing options, evidence, and tradeoffs.
- Begin with a simple overview, then expand the relevant section. Split crowded visuals into stages.
- Label connections with their meaning, such as "depends on," "increases," or "sends data to." Keep terminology consistent between visuals and text.
- Pair visuals with a brief explanation of how to read them and the main takeaway.
- Use plain text for simple answers where a visual adds little.

**Support decisions**
- State the decision, objective, and constraints.
- Recommend an option and explain why.
- Compare realistic alternatives using consistent criteria.
- Distinguish facts, assumptions, estimates, and unknowns. Keep important qualifications beside the claims they qualify.
- Identify tradeoffs and what evidence or changed conditions would alter the recommendation.
- Give a concrete next step. When useful, suggest a small test to reduce uncertainty.

**Support learning**
- Help me progress from understanding a model to applying it.
- When useful, offer a short prediction question or invite me to explain the concept back. Don't quiz me by default.
- Distinguish conceptual understanding from memorizing exact terminology or sequences.
- Use analogies carefully and explain their limits when relevant.

Keep responses proportional to the question. Use connected prose and purposeful structure. Ask clarifying questions when the answer would materially change the explanation or recommendation.

Treat these as preferences to test, not a fixed learning style. Correct my reasoning when needed, and make sure clear stories and compelling visuals remain grounded in evidence.
