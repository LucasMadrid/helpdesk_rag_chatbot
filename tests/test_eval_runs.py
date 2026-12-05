from types import SimpleNamespace

from langfuse import Evaluation

from helpdesk_rag_chatbot.evals.runs import (
    ScoreSummary,
    format_summary_table,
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
