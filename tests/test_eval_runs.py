import subprocess
from types import SimpleNamespace

import pytest
from langfuse import Evaluation

from helpdesk_rag_chatbot.evals.runs import (
    ScoreSummary,
    current_git_sha,
    format_summary_table,
    make_run_name,
    parse_eval_args,
    run_scores,
    summarize_runs,
)


def test_run_scores_maps_each_run_evaluation_name_to_its_value() -> None:
    result = SimpleNamespace(
        run_evaluations=[
            Evaluation(name="mrr", value=0.9),
            Evaluation(name="hit_rate", value=0.8),
        ]
    )

    assert run_scores(result) == {"mrr": 0.9, "hit_rate": 0.8}


def test_summarize_runs_mean_min_max() -> None:
    runs = [{"mrr": 0.5}, {"mrr": 0.75}, {"mrr": 1.0}]

    assert summarize_runs(runs) == {
        "mrr": ScoreSummary(mean=0.75, low=0.5, high=1.0, runs=3)
    }


def test_summarize_runs_skips_missing_scores() -> None:
    # "faithfulness" is missing from the middle run; averaging it with a 0
    # would give 0.5 and low=0.0 instead of 0.75 over 2 runs.
    runs = [
        {"mrr": 0.5, "faithfulness": 0.5},
        {"mrr": 0.75},
        {"mrr": 1.0, "faithfulness": 1.0},
    ]

    summary = summarize_runs(runs)

    assert summary["faithfulness"] == ScoreSummary(mean=0.75, low=0.5, high=1.0, runs=2)
    assert summary["mrr"].runs == 3


def test_format_summary_table_is_markdown() -> None:
    # Unsorted on purpose: rows must come out sorted by score name.
    summary = {
        "mrr": ScoreSummary(mean=0.8333333, low=0.75, high=0.9, runs=3),
        "hit_rate": ScoreSummary(mean=1.0, low=1.0, high=1.0, runs=3),
    }

    assert format_summary_table(summary) == (
        "| Run score | Mean | Min | Max | Runs |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| hit_rate | 1.000 | 1.000 | 1.000 | 3 |\n"
        "| mrr | 0.833 | 0.750 | 0.900 | 3 |"
    )


def test_make_run_name_without_tag_is_none() -> None:
    # No tag: return None so the SDK keeps its "<name> - <timestamp>" run name.
    assert make_run_name("answers", None, 1) is None


def test_make_run_name_with_empty_tag_is_none() -> None:
    # --tag "" must not give "answers//1".
    assert make_run_name("answers", "", 1) is None


def test_make_run_name_with_tag_numbers_runs() -> None:
    assert make_run_name("answers", "baseline", 2) == "answers/baseline/2"


def test_parse_eval_args_defaults() -> None:
    args = parse_eval_args([])

    assert args.runs == 1
    assert args.tag is None


def test_parse_eval_args_reads_runs_and_tag() -> None:
    args = parse_eval_args(["--runs", "3", "--tag", "baseline"])

    assert args.runs == 3
    assert args.tag == "baseline"


def test_parse_eval_args_rejects_zero_runs() -> None:
    with pytest.raises(SystemExit):
        parse_eval_args(["--runs", "0"])


def test_current_git_sha_without_git_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", fake)

    assert current_git_sha() == "unknown"


def test_current_git_sha_marks_dirty_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(args, **kwargs):
        if args[1] == "rev-parse":
            return SimpleNamespace(stdout="a18b670\n")
        return SimpleNamespace(stdout=" M x.py\n")

    monkeypatch.setattr(subprocess, "run", fake)

    assert current_git_sha() == "a18b670-dirty"
