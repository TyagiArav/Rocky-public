# Gemini cost per task, as captioned on slides 10 and 12

All calls are Gemini Robotics-ER 2 (`gemini-robotics-er-2-preview`), priced at $1.00 in / $5.00 out per 1M tokens
(`experiments/configs/gemini.yaml`). Paths are relative to the `learn-on-request` worktree
(`.claude/worktrees/learn-on-request`). Figures are rounded to the nearest tenth of a cent from the logged values.

## Slide 10: plans Gemini wrote, practised in simulation (cost to learn the plan)

Each command was learned in two passes: first at simulator speed (`examples_sim_speed/<name>/report.json`), then
again at the real arm's 0.4 rad/s (`examples/<name>/report.json`, which records the first pass under `earlier_pass`).
The learning cost is the sum, which is what `examples/summary.json` (`gemini_cost_usd`) and the REPORT.md table show.

| GIF | Caption | Calls | Cost (logged) | Source |
|---|---|---|---|---|
| 02_charger_right | Gemini: $0.017 to learn (2 calls) | 2 + 0 | 0.017 + 0 = **$0.0170** | `examples/02_charger_right/report.json`: `earlier_pass` 2 calls $0.017; the arm-speed pass reused that plan (0 calls, $0). REPORT.md: $0.02 |
| 04_stack_block | Gemini: $0.199 to learn (7 calls) | 6 + 1 | 0.161 + 0.0376 = **$0.1986** | `examples/04_stack_block/report.json`. REPORT.md: $0.20 |
| 11_two_moves | Gemini: $0.162 to learn (6 calls) | 6 + 0 | 0.1617 + 0 = **$0.1617** | `examples/11_two_moves/report.json`; arm-speed pass reused the plan. REPORT.md: $0.16 |
| 12_lift_can_put_back | Gemini: $0.510 to learn (16 calls) | 6 + 4 + 6 | 0.1731 + 0.1617 + 0.175 = **$0.5098** | sim-speed pass (`examples_sim_speed/12_…`, 6 calls), failed arm-speed pass from scratch (`examples_no_experience/12_…`, 4 calls), passing attempt with the plan library shown (`examples/12_…`, 6 calls). REPORT.md: $0.51 |
| 13_nudged_recovers_with_checks | Gemini: no new calls (plan learned for $0.199) | 0 | **$0** extra | `DISTURB.md`: the check-and-retry test makes "no Gemini calls"; its video is of "put the block on the charger", i.e. the 04_stack_block plan |

Note on call counts: `summary.json`'s `gemini_calls` counts only the last pass (e.g. 0 for 02), while its cost is
the total. The captions use the total calls across passes, summed from the report files above.

## Slide 12: the four real runs on 8 December (cost to plan + the run's object scan)

Every real run first scans the mat: one Gemini Robotics-ER 2 call that names the objects in the overhead picture
(`data/gemini_logs/2026-12-08/<HHMMSS>_spatial_*/reply.json`, `cost_usd`). Planning then either asks Gemini for a plan
(learned in sim before the arm moves) or reuses a stored plan for the same command at $0. Matched by timestamp to
each run's `runs/real_trials/<run>/out.txt` (and the `dry*.txt` learning runs just before it).

| GIF | Caption | Plan cost | Scan cost | Source |
|---|---|---|---|---|
| real_1_charger_right_3cm | Gemini: $0.018 to plan (2 calls) + $0.007 scan | **$0.0185** (2 calls: 09:56:58 $0.006396 + 09:57:07 $0.012057) | **$0.0073** (09:56:24 spatial, $0.007331) | `t2_charger_push/out.txt`: "PASSED: … 2 Gemini calls ($0.018), 86 s" |
| real_2_touch_top | Gemini: $0.023 to plan (2 calls) + $0.008 scan | **$0.0225** (2 calls: 10:23:20 $0.004220 + 10:23:32 $0.018287) | **$0.0075** (10:23:54 spatial, $0.007518) | Plan learned in `t5_touch/dry.txt` ("PASSED: … 2 Gemini calls ($0.022)"; logged 0.022507, so $0.023 to the nearest tenth of a cent); the real run `t5_touch/out.txt` reused it ("stored plan for this command") |
| real_3_charger_right_again | Gemini: $0 to plan (stored plan reused) + $0.008 scan | **$0** | **$0.0079** (10:34:15 spatial, $0.007883) | `t8_charger_right_again/out.txt`: "stored plan for this command"; no plan calls between 10:34 and 10:36 |
| real_4_left_then_touch | Gemini: $0.024 to plan (2 calls) + $0.009 scan; a failed first try cost $0.24 | **$0.0242** (2 calls: 10:44:26 $0.006483 + 10:44:38 $0.017763) | **$0.0088** (10:45:09 spatial, $0.008788) | Plan learned in `t9_left_then_touch/dry2.txt` ("PASSED: … 2 Gemini calls ($0.024)"); real run `out.txt` reused it. An earlier attempt, `dry.txt`, wrote 6 plans that all failed in sim: "not good enough: 0% … 6 Gemini calls ($0.241)" (plus its scan at 10:39:54, $0.008153) |

Not in the captions (for completeness):
- Each dry learning run also made its own scan: t5 10:23:16 $0.009678; t9 10:44:21 $0.011353 (dry2) and 10:39:54 $0.008153 (dry).
- Before t2 there was an earlier scan + 2 plan calls for the same command at 09:55 ($0.007766 + $0.006242 + $0.011113 = $0.0251) that did not lead to the logged run.
