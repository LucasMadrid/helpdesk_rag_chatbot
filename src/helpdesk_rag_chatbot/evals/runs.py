"""Repeated eval runs: collect each run's scores and summarize them across runs.

LLM-backed evals are not deterministic, so a baseline is several runs of the same
experiment; ``summarize_runs`` reports how far the scores move between them.
"""

import argparse
import subprocess
from typing import NamedTuple

from langfuse.experiment import ExperimentResult


class ScoreSummary(NamedTuple):
    """One score summarized across runs: its mean, its range and how many runs had it."""

    mean: float
    low: float
    high: float
    runs: int


def run_scores(result: ExperimentResult) -> dict[str, float]:
    """Return the run-level scores of one experiment run.

    :param result: The finished experiment; only its ``run_evaluations`` are read.
    :return: Each run evaluation's name mapped to its value.
    """
    return {evaluation.name: evaluation.value for evaluation in result.run_evaluations}


def summarize_runs(runs: list[dict[str, float]]) -> dict[str, ScoreSummary]:
    """Summarize each score across several runs.

    A score missing from some runs is summarized over the runs that have it,
    and its ``runs`` count says how many that was.

    :param runs: One ``run_scores`` dict per run.
    :return: Each score name mapped to its ``ScoreSummary``; empty if ``runs`` is.
    """
    summary: dict[str, ScoreSummary] = {}

    for run in runs:
        for name, value in run.items():
            if name not in summary:
                summary[name] = ScoreSummary(mean=0.0, low=value, high=value, runs=0)
            current = summary[name]
            new_mean = (current.mean * current.runs + value) / (current.runs + 1)
            new_low = min(current.low, value)
            new_high = max(current.high, value)
            summary[name] = ScoreSummary(
                mean=new_mean, low=new_low, high=new_high, runs=current.runs + 1
            )
    return summary


def format_summary_table(summary: dict[str, ScoreSummary]) -> str:
    """Format the summary as a markdown table.

    :param summary: The summary to format.
    :return: The formatted table as a string.
    """
    rows = []
    for name, score in sorted(summary.items()):
        rows.append(
            f"| {name} | {score.mean:.3f} | {score.low:.3f} | {score.high:.3f} | {score.runs} |"
        )

    header = "| Run score | Mean | Min | Max | Runs |"
    separator = "| --- | --- | --- | --- | --- |"

    return "\n".join([header, separator] + rows)


def make_run_name(name: str, tag: str | None, index: int) -> str | None:
    """Return the Langfuse run name for one of several repeated runs.

    :param name: The experiment name, e.g. ``"answers"``.
    :param tag: A label shared by the runs of one baseline, e.g. ``"baseline"``;
        ``None`` or ``""`` for an untagged run.
    :param index: The run's 1-based position among the repeated runs.
    :return: ``"<name>/<tag>/<index>"``, or ``None`` when the tag is empty, so
        the SDK falls back to its own ``"<name> - <timestamp>"`` run name.
    """
    if not tag:
        return None
    return f"{name}/{tag}/{index}"


def parse_eval_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the ``--runs`` and ``--tag`` options of the eval scripts.

    :param argv: The arguments to parse; ``None`` reads ``sys.argv[1:]``.
    :return: The options: ``runs`` (at least 1) and ``tag`` (``None`` if not given).
    :raises SystemExit: If an option is invalid, e.g. ``--runs 0``.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--tag")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return args


def current_git_sha() -> str:
    """Return the short commit SHA of the working tree, to tag eval runs with.

    :return: The short SHA, with ``-dirty`` appended if there are uncommitted
        changes; ``"unknown"`` if git is missing or this is not a git repo.
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except FileNotFoundError, subprocess.CalledProcessError:
        return "unknown"
    return f"{sha}-dirty" if status.strip() else sha
