"""Report figures for a finished reward experiment.

    uv run python -m rocky.learn.plots --results experiments/results/push_rewards

Reads only the committed result files (no run directories needed) and writes PNG and PDF
figures to <results>/plots/:

  learning_curves   validation success over training, manual vs one-shot Gemini reward
  heldout           held-out success per seed and mean, every condition
  judging           scores of the short runs that judged each reward in the iterative conditions

With --rescore <combined.json> (from rocky.learn.rescore --combine), next to that file under plots/:

  rescore_rewards   success on the larger held-out set per seed and mean, every reward
  rescore_upright   mean success under the fixed check against counting only blocks that end upright
  rescore_failures  failed episodes per 100 by failure category, every reward

Colour encodes which reward trained the policy (hand-written, Gemini one-shot, Gemini revised),
not the condition, because conditions that fall back to the one-shot reward share its runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
MANUAL, ONESHOT, REVISED = "#2a78d6", "#eb6834", "#1baf7a"  # validated together (colour-blind safe)
REWARD_NAMES = {MANUAL: "Hand-written reward", ONESHOT: "Gemini one-shot reward", REVISED: "Gemini revised reward"}
CONDITION_NAMES = {"A_manual": "A  Manual", "B_oneshot": "B  One-shot", "C_iter_numbers": "C  Iterative, numbers",
                   "D_iter_video": "D  Iterative, numbers + video"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.edgecolor": GRID, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42,
})


def _load(results: Path) -> dict:
    summary = json.loads((results / "summary.json").read_text())
    seeds = {}
    for c in summary["conditions"]:
        seeds[c["condition"]] = [json.loads((results / c["condition"] / f"seed{s}.json").read_text()) for s in c["seeds"]]
    return dict(config=summary["config"], conditions={c["condition"]: c for c in summary["conditions"]}, seeds=seeds)


def _reward_colour(condition: str, summary: dict) -> str:
    if condition == "A_manual":
        return MANUAL
    return REVISED if summary.get("chosen_index", 0) > 0 else ONESHOT


def _legend(ax, colours, **kw):
    handles = [Line2D([], [], marker="o", linestyle="", markersize=7, color=c, label=REWARD_NAMES[c]) for c in colours]
    ax.legend(handles=handles, handletextpad=0.2, borderaxespad=0, **kw)


def _save(fig, out: Path, name: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=200, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def _mean_mark(ax, mean: float, row: float) -> None:
    """A black triangle just under the row's dots, pointing at the mean, so dots never hide it."""
    ax.plot(mean, row + 0.36, marker="^", color=INK, markersize=7, linestyle="", zorder=4, clip_on=False)


def _title(fig, ax, text: str) -> None:
    """Title at the figure's left edge: row labels can be wide, and a title over the axes alone overflows."""
    fig.canvas.draw()
    left = min(t.get_window_extent().x0 for t in ax.get_yticklabels()) / fig.bbox.width
    fig.suptitle(text, x=left, y=0.98, ha="left", va="bottom", fontsize=11, fontweight="bold")


def _stack(values, step: float) -> np.ndarray:
    """Vertical offsets that fan out dots sharing a value, so none hides another."""
    offsets, seen = np.zeros(len(values)), {}
    for i, v in enumerate(values):
        k = round(float(v), 4)
        seen.setdefault(k, []).append(i)
    for idx in seen.values():
        offsets[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2) * step
    return offsets


def learning_curves(data: dict, out: Path) -> list[Path]:
    """Validation success against training steps for the manual and one-shot rewards."""
    if not any(data["seeds"].get(c) for c in ("A_manual", "B_oneshot")):
        return []  # a repeat of the iterative conditions only has no manual or one-shot runs to draw
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    n_val = data["config"].get("feedback_episodes", 20)
    ends = []
    for condition, colour in (("A_manual", MANUAL), ("B_oneshot", ONESHOT)):
        runs = data["seeds"].get(condition)
        if not runs:
            continue
        steps = np.array([r["steps"] for r in runs[0]["curve"]])
        curves = np.array([[r["success_rate"] for r in run["curve"]] for run in runs])
        for c in curves:
            ax.plot(steps, c, color=colour, linewidth=0.9, alpha=0.28, solid_capstyle="round")
        mean = curves.mean(axis=0)
        ax.plot(steps, mean, color=colour, linewidth=2, solid_capstyle="round", solid_joinstyle="round")
        ax.plot(steps[-1], mean[-1], "o", color=colour, markersize=7, markeredgecolor=SURFACE, markeredgewidth=2)
        ends.append((mean[-1], REWARD_NAMES[colour].replace(" reward", "")))
    if len(ends) == 2 and abs(ends[0][0] - ends[1][0]) < 0.07:  # keep the two end labels from colliding
        lo, hi = sorted(ends)
        mid = (lo[0] + hi[0]) / 2
        ends = [(mid - 0.035, lo[1]), (mid + 0.035, hi[1])]
    for y, label in ends:
        ax.annotate(label, (steps[-1], y), xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    threshold = data["config"].get("success_threshold")
    if threshold:
        ax.axhline(threshold, color=INK_2, linewidth=0.8)
        ax.annotate(f"{threshold:.0%} threshold", (steps[0], threshold), xytext=(0, 4), textcoords="offset points",
                    color=INK_2, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_xlim(0, steps[-1])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else (f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k")))
    ax.set_xlabel("Training steps")
    ax.set_ylabel(f"Validation success ({n_val} fixed setups)")
    ax.set_title("Learning curves: thin lines are seeds, thick line is their mean")
    ax.grid(axis="x", visible=False)
    _legend(ax, [MANUAL, ONESHOT], loc="upper left", bbox_to_anchor=(0.01, 0.99))
    fig.subplots_adjust(right=0.8)
    return _save(fig, out, "learning_curves")


def heldout(data: dict, out: Path) -> list[Path]:
    """Held-out success: one dot per seed, a triangle and number for the mean, one row per condition."""
    conditions = list(data["conditions"])
    fig, ax = plt.subplots(figsize=(7.0, 0.62 * len(conditions) + 1.5))
    used = []
    for row, condition in enumerate(conditions):
        s = data["conditions"][condition]
        colour = _reward_colour(condition, s)
        if colour not in used:
            used.append(colour)
        values = np.array(s["heldout_success_per_seed"])
        ax.scatter(values, row + _stack(values, 0.2), s=64, color=colour, edgecolor=SURFACE, linewidth=1.6, zorder=3)
        _mean_mark(ax, values.mean(), row)
        ax.annotate(f"{values.mean():.0%}", (1.0, row), xytext=(10, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=10, fontweight="bold", annotation_clip=False)
        note = None
        if condition in ("C_iter_numbers", "D_iter_video"):
            note = "kept the one-shot reward" if s.get("chosen_index", 0) == 0 else f"chose revision {s['chosen_index']}"
        if note:
            ax.annotate(note, (0.02, row), va="center", color=INK_2, fontsize=8.5)
    ax.set_yticks(range(len(conditions)), [CONDITION_NAMES.get(c, c) for c in conditions])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(len(conditions) - 0.45, -0.55)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    n_seeds = len(next(iter(data["conditions"].values()))["seeds"])
    ax.set_xlabel(f"Held-out success (50 unseen setups) after {data['config']['full_steps'] / 1e6:g}M steps")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.annotate("mean", (1.0, -0.55), xytext=(10, 2), textcoords="offset points", color=INK_2, fontsize=8.5,
                annotation_clip=False, va="bottom")
    _legend(ax, used, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=len(used), columnspacing=1.6)
    _title(fig, ax, f"Held-out success: dots are the {n_seeds} seeds, triangle marks the mean")
    return _save(fig, out, "heldout")


def _at_steps(curve: list[dict], steps: int) -> float | None:
    hits = [r["success_rate"] for r in curve if int(r["steps"]) == steps]
    return hits[0] if hits else None


def judging(results: Path, data: dict, out: Path) -> list[Path]:
    """Scores of the short judging runs in the iterative conditions.

    With one judging run per reward the figure pools the starting reward's runs at the judging
    budget (its judging run plus condition B's seeds at the same step count) against each
    revision's single run, which shows whether a revision's score lies outside seed-to-seed
    variation. With several judging runs per reward it shows every reward's runs and mean.
    All points are validation success on the same fixed setups at the same training step.
    """
    cfg = data["config"]
    budget, multi = cfg["revision_steps"], cfg.get("judge_seeds", 1) > 1
    iterative = [c for c in ("C_iter_numbers", "D_iter_video") if (results / c / "iteration.json").exists()]
    if not iterative:
        return []
    feedback = {c: [json.loads(p.read_text()) for p in sorted((results / c / "rewards").glob("feedback_*.json"))]
                for c in iterative}

    rows = []  # (label, values, colour, mean shown)
    if multi:
        for c in iterative:
            chosen = data["conditions"][c].get("chosen_index", 0)
            for i, fb in enumerate(feedback[c]):
                name = "one-shot reward" if i == 0 else f"revision {i}"
                label = f"{CONDITION_NAMES[c][0]}  {name}" + ("  (chosen)" if i == chosen else "")
                rows.append((label, [r["success_rate"] for r in fb["runs"]], ONESHOT if i == 0 else REVISED, True))
        title = f"Judging runs at {budget / 1e3:g}k steps: {cfg['judge_seeds']} seeds per reward, triangle marks the mean"
    else:
        first = [_at_steps(run["curve"], budget) for run in data["seeds"].get("B_oneshot", [])]
        first += [_at_steps(feedback[iterative[0]][0]["curve"], budget)]
        first = [v for v in first if v is not None]
        rows.append((f"One-shot reward\n{len(first)} runs, different seeds", first, ONESHOT, False))
        for c in iterative:
            vals = [_at_steps(fb["curve"], budget) for fb in feedback[c][1:]]
            kind = "numbers + video" if c == "D_iter_video" else "numbers only"
            rows.append((f"Revisions 1 to {len(vals)}, {kind}\none run each", vals, REVISED, False))
        title = f"After {budget / 1e3:g}k steps, revisions score inside the one-shot reward's own spread"

    fig, ax = plt.subplots(figsize=(7.0, (0.42 if multi else 0.8) * len(rows) + 1.5))
    if not multi:
        lo, hi = min(rows[0][1]), max(rows[0][1])
        ax.axvspan(lo, hi, color=GRID, alpha=0.55, zorder=0, linewidth=0)
        ax.annotate("range of the one-shot reward across seeds", ((lo + hi) / 2, -0.62), ha="center", va="bottom",
                    color=INK_2, fontsize=8.5, annotation_clip=False)
    for row, (label, values, colour, show_mean) in enumerate(rows):
        values = np.array(values, dtype=float)
        ax.scatter(values, row + _stack(values, 0.22), s=64, color=colour, edgecolor=SURFACE, linewidth=1.6, zorder=3)
        if show_mean:
            _mean_mark(ax, values.mean(), row)
            ax.annotate(f"{values.mean():.0%}", (1.0, row), xytext=(10, 0), textcoords="offset points", va="center",
                        color=INK, fontsize=9.5, fontweight="bold", annotation_clip=False)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel(f"Validation success ({cfg.get('feedback_episodes', 20)} fixed setups; one episode is "
                  f"{100 / cfg.get('feedback_episodes', 20):g} points)")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    _legend(ax, [ONESHOT, REVISED], loc="upper center", bbox_to_anchor=(0.5, -0.12 if multi else -0.2), ncols=2,
            columnspacing=1.6)
    _title(fig, ax, title)
    return _save(fig, out, "judging")


RESCORE_ROWS = {  # group in rocky.learn.stats -> (row label, colour of the reward that trained it)
    "manual": ("Hand-written", MANUAL),
    "oneshot_0": ("One-shot 0 (used in the experiment)", ONESHOT),
    "oneshot_1": ("One-shot 1", ONESHOT), "oneshot_2": ("One-shot 2", ONESHOT),
    "oneshot_3": ("One-shot 3", ONESHOT), "oneshot_4": ("One-shot 4", ONESHOT),
    "video_r1_rev4": ("Video revision, kept by the judge", REVISED),
    "video_r2_rev4": ("Video revision, discarded", REVISED),
    "numbers_r1_rev4": ("Numbers revision 1, discarded", REVISED),
    "numbers_r2_rev4": ("Numbers revision 2, discarded", REVISED),
}
OTHER = "#8a8984"
# Failure categories get their own colours: the reward colours above already mean something else in these figures.
FAILURE_PARTS = [("tipped", "Tipped over", "#6b4fc8", "white"), ("overshot", "Overshot", OTHER, "white"),
                 ("near_miss", "Near miss", "#b5b4ae", INK), (None, "Other", "#d6d5cf", INK)]  # None: every remaining category


def _rescore_rows(summary: dict) -> list[tuple[str, str, str, dict]]:
    return [(g, *RESCORE_ROWS.get(g, (g, OTHER)), r) for g, r in summary["groups"].items()]


def _rows_axis(ax, labels: list[str]) -> None:
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)


def rescore_rewards(summary: dict, out: Path) -> list[Path]:
    """Success on all held-out setups: one dot per seed, a triangle and number for the mean, one row per reward."""
    rows = _rescore_rows(summary)
    fig, ax = plt.subplots(figsize=(7.4, 0.56 * len(rows) + 1.5))
    used = []
    for row, (_, _, colour, r) in enumerate(rows):
        if colour not in used:
            used.append(colour)
        values = np.array(r["per_seed_200"])
        ax.scatter(values, row + _stack(values, 0.16), s=52, color=colour, edgecolor=SURFACE, linewidth=1.4, zorder=3)
        _mean_mark(ax, values.mean(), row)
        ax.annotate(f"{100 * values.mean():.1f}%", (1.0, row), xytext=(10, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=10, fontweight="bold", annotation_clip=False)
        ax.annotate(f"n = {len(values)}", (0.42, row), va="center", color=INK_2, fontsize=8.5)
    _rows_axis(ax, [label for _, label, _, _ in rows])
    ax.set_xlim(0.4, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel(f"Held-out success ({summary['n_setups']} unseen setups) after 1M steps; axis starts at 40%")
    ax.annotate("mean", (1.0, -0.55), xytext=(10, 2), textcoords="offset points", color=INK_2, fontsize=8.5,
                annotation_clip=False, va="bottom")
    _legend(ax, used, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=len(used), columnspacing=1.6)
    _title(fig, ax, "Held-out success of every reward: dots are seeds, triangle marks the mean")
    return _save(fig, out, "rescore_rewards")


def rescore_upright(summary: dict, out: Path) -> list[Path]:
    """Mean success under the fixed check against success counting only blocks that end upright, per reward."""
    rows = _rescore_rows(summary)
    fig, ax = plt.subplots(figsize=(7.4, 0.56 * len(rows) + 1.5))
    for row, (_, _, colour, r) in enumerate(rows):
        fixed, upright = r["mean"], r["upright"]["mean"]
        ax.plot([upright, fixed], [row, row], color=colour, linewidth=2, solid_capstyle="round", zorder=2)
        ax.scatter(fixed, row, s=64, color=colour, edgecolor=SURFACE, linewidth=1.6, zorder=3)
        ax.scatter(upright, row, s=56, facecolor=SURFACE, edgecolor=colour, linewidth=2, zorder=3)
        ax.annotate(f"{100 * upright:.1f}%", (upright, row), xytext=(-9, 0), textcoords="offset points", ha="right",
                    va="center", color=INK_2, fontsize=9)
        ax.annotate(f"{100 * fixed:.1f}%", (fixed, row), xytext=(9, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=9, fontweight="bold")
    _rows_axis(ax, [label for _, label, _, _ in rows])
    ax.set_xlim(0.5, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel(f"Mean success over seeds ({summary['n_setups']} held-out setups); axis starts at 50%")
    handles = [Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=SURFACE, markeredgecolor=INK_2,
                      markeredgewidth=2, label="Block must also end upright"),
               Line2D([], [], marker="o", linestyle="", markersize=7, color=INK_2, label="Fixed success check (within 2 cm)")]
    handles += [Line2D([], [], marker="s", linestyle="", markersize=7, color=c, label=REWARD_NAMES[c])
                for c in dict.fromkeys(c for _, _, c, _ in rows) if c in REWARD_NAMES]
    ax.legend(handles=handles, handletextpad=0.2, borderaxespad=0, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncols=2, columnspacing=1.6)
    _title(fig, ax, "Success with and without blocks that end tipped over")
    return _save(fig, out, "rescore_upright")


def rescore_failures(summary: dict, out: Path) -> list[Path]:
    """Failed episodes per 100, split by failure category, one stacked bar per reward."""
    rows = _rescore_rows(summary)
    named = {c for c, *_ in FAILURE_PARTS if c}
    fig, ax = plt.subplots(figsize=(7.4, 0.56 * len(rows) + 1.5))
    for row, (_, _, _, r) in enumerate(rows):
        left = 0.0
        for cat, _, colour, ink in FAILURE_PARTS:
            k = r["categories"][cat] if cat else sum(v for c, v in r["categories"].items() if c not in named)
            width = 100 * k / r["episodes"]
            ax.barh(row, width, left=left, height=0.62, color=colour, edgecolor=SURFACE, linewidth=2)
            if width >= 2.2:
                ax.annotate(f"{width:.0f}", (left + width / 2, row), ha="center", va="center", color=ink, fontsize=8.5,
                            fontweight="bold")
            left += width
        ax.annotate(f"{left:.1f}", (left, row), xytext=(6, 0), textcoords="offset points", va="center", color=INK,
                    fontsize=9.5, fontweight="bold")
    _rows_axis(ax, [label for _, label, _, _ in rows])
    ax.set_xlim(0, 32)
    ax.set_xlabel(f"Failed episodes per 100 (all seeds, {summary['n_setups']} held-out setups each)")
    handles = [Line2D([], [], marker="s", linestyle="", markersize=8, color=c, label=label) for _, label, c, _ in FAILURE_PARTS]
    ax.legend(handles=handles, handletextpad=0.2, borderaxespad=0, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncols=len(handles), columnspacing=1.6)
    _title(fig, ax, "How episodes fail: tipping is the largest category for every reward")
    return _save(fig, out, "rescore_failures")


def make_rescore(combined: Path, out: Path | None = None) -> list[Path]:
    """Figures from rescore's combined.json (all rewards on the larger held-out set)."""
    combined = Path(combined)
    summary = json.loads(combined.read_text())
    out = Path(out) if out else combined.parent / "plots"
    return rescore_rewards(summary, out) + rescore_upright(summary, out) + rescore_failures(summary, out)


def make_all(results: Path, out: Path | None = None) -> list[Path]:
    results = Path(results)
    data = _load(results)
    out = Path(out) if out else results / "plots"
    return learning_curves(data, out) + heldout(data, out) + judging(results, data, out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", type=Path, help="experiment results directory with summary.json")
    p.add_argument("--rescore", type=Path, metavar="COMBINED_JSON",
                   help="rescore's combined.json: figures for all rewards on the larger held-out set")
    args = p.parse_args(argv)
    if not args.results and not args.rescore:
        p.error("give --results or --rescore")
    paths = (make_all(args.results) if args.results else []) + (make_rescore(args.rescore) if args.rescore else [])
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
