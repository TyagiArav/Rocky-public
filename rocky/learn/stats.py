"""Statistics for the reward experiment, from the per-seed held-out scores on disk.

    uv run python -m rocky.learn.stats

Each group is one reward file with every seed it was trained on at full budget. Spread is the
sample standard deviation (n - 1), intervals are 95% t intervals on the mean, and comparisons are
Welch's t-test (two-sided, unequal variances). Writes experiments/results/push_rewards_stats/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "experiments" / "results"

# group -> (description, [results folder/label, ...]); every seed*.json under those folders is one run
GROUPS = {
    "manual": ("hand-written", ["push_rewards_3seed/A_manual", "push_rewards_firmup_manual/manual"]),
    "oneshot_0": ("Gemini one-shot used by the experiment", ["push_rewards_3seed/B_oneshot", "push_rewards_confirm/oneshot"]),
    "oneshot_1": ("Gemini one-shot, resample 1", ["push_rewards_firmup_oneshot_1/oneshot_1"]),
    "oneshot_2": ("Gemini one-shot, resample 2", ["push_rewards_firmup_oneshot_2/oneshot_2"]),
    "oneshot_3": ("Gemini one-shot, resample 3", ["push_rewards_firmup_oneshot_3/oneshot_3"]),
    "oneshot_4": ("Gemini one-shot, resample 4", ["push_rewards_firmup_oneshot_4/oneshot_4"]),
    "video_r1_rev4": ("video loop, repeat 1, revision 4 (judge-selected)",
                      ["push_rewards_3seed/D_iter_video", "push_rewards_confirm/video_rev4"]),
    "video_r2_rev4": ("video loop, repeat 2, revision 4 (discarded by the judge)",
                      ["push_rewards_firmup_video_r2_rev4/video_r2_rev4"]),
    "numbers_r1_rev4": ("numbers loop, repeat 1, revision 4 (discarded by the judge)",
                        ["push_rewards_firmup_numbers_r1_rev4/numbers_r1_rev4"]),
    "numbers_r2_rev4": ("numbers loop, repeat 2, revision 4 (discarded by the judge)",
                        ["push_rewards_firmup_numbers_r2_rev4/numbers_r2_rev4"]),
}
ONESHOTS = ["oneshot_0", "oneshot_1", "oneshot_2", "oneshot_3", "oneshot_4"]
# (a, b, seeds or None for all): is a's mean different from b's? Seeds restrict both sides to the same set.
COMPARISONS = [
    ("oneshot_0", "manual", None),
    ("video_r1_rev4", "oneshot_0", None),
    ("video_r1_rev4", "oneshot_3", range(5)),
    ("video_r2_rev4", "oneshot_0", range(5)),
    ("numbers_r1_rev4", "oneshot_0", range(5)),
    ("numbers_r2_rev4", "oneshot_0", range(5)),
]


def load(group: str) -> dict[int, float]:
    """seed -> held-out success for every finished run of a group."""
    out = {}
    for src in GROUPS[group][1]:
        for f in sorted((RESULTS / src).glob("seed*.json")):
            j = json.loads(f.read_text())
            out[int(j["seed"])] = float(j["heldout_success"])
    return dict(sorted(out.items()))


def describe(values) -> dict:
    v = np.asarray(list(values), dtype=float)
    n = len(v)
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
    return dict(n=n, mean=float(v.mean()), sd=sd, ci95=[float(v.mean() - half), float(v.mean() + half)])


def welch(a, b) -> dict:
    a, b = np.asarray(list(a), dtype=float), np.asarray(list(b), dtype=float)
    r = stats.ttest_ind(a, b, equal_var=False)
    return dict(diff=float(a.mean() - b.mean()), t=float(r.statistic), df=float(r.df), p=float(r.pvalue),
                n_a=len(a), n_b=len(b))


def main() -> dict:
    data = {g: load(g) for g in GROUPS}
    groups = {g: dict(description=GROUPS[g][0], seeds=list(d), per_seed=list(d.values()), **describe(d.values()))
              for g, d in data.items() if d}
    comparisons = []
    for a, b, seeds in COMPARISONS:
        xa = [v for s, v in data[a].items() if seeds is None or s in seeds]
        xb = [v for s, v in data[b].items() if seeds is None or s in seeds]
        if len(xa) > 1 and len(xb) > 1:
            comparisons.append(dict(a=a, b=b, seeds="all" if seeds is None else f"{min(seeds)}-{max(seeds)}", **welch(xa, xb)))
    # How much do one-shot rewards differ from each other? Compared on the seeds they all share.
    shared = sorted(set.intersection(*(set(data[g]) for g in ONESHOTS))) if all(data[g] for g in ONESHOTS) else []
    resample = None
    if shared:
        means = {g: float(np.mean([data[g][s] for s in shared])) for g in ONESHOTS}
        f = stats.f_oneway(*([data[g][s] for s in shared] for g in ONESHOTS))
        resample = dict(seeds=shared, mean_per_reward=means, **describe(means.values()),
                        anova_F=float(f.statistic), anova_p=float(f.pvalue))
        if all(s in data["video_r1_rev4"] for s in shared):
            resample["video_r1_rev4_mean_same_seeds"] = float(np.mean([data["video_r1_rev4"][s] for s in shared]))
    out = dict(groups=groups, comparisons=comparisons, oneshot_resampling=resample)
    d = RESULTS / "push_rewards_stats"
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=1))
    pct = lambda x: f"{100 * x:.0f}%"
    lines = ["| Reward | Seeds | Mean | Sample SD | 95% CI | Per seed |", "| --- | --- | --- | --- | --- | --- |"]
    for g, r in groups.items():
        lines.append(f"| {g}: {r['description']} | {r['seeds'][0]}-{r['seeds'][-1]} (n={r['n']}) | {pct(r['mean'])} | "
                     f"{100 * r['sd']:.1f} | {pct(r['ci95'][0])} to {pct(r['ci95'][1])} | "
                     f"{', '.join(pct(x) for x in r['per_seed'])} |")
    lines += ["", "| Comparison (Welch) | Seeds | Difference | t | df | p |", "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {c['a']} vs {c['b']} | {c['seeds']} (n={c['n_a']}, {c['n_b']}) | {100 * c['diff']:+.1f} points | "
              f"{c['t']:.2f} | {c['df']:.1f} | {c['p']:.3f} |" for c in comparisons]
    if resample:
        lines += ["", f"One-shot rewards on seeds {shared[0]}-{shared[-1]}: " +
                  ", ".join(f"{g} {pct(m)}" for g, m in resample["mean_per_reward"].items()) +
                  f". Between-reward sample SD {100 * resample['sd']:.1f} points; one-way ANOVA F = "
                  f"{resample['anova_F']:.2f}, p = {resample['anova_p']:.3f}."]
    (d / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return out


if __name__ == "__main__":
    main()
