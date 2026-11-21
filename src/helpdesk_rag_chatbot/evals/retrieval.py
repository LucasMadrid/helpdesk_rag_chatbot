"""Retrieval evals: score the retriever against the tune dataset's expected sources.

Each item's expected documents come from ``expected_docs``; per-item scores are
aggregated into the run-level metrics named in ``RUN_SCORE_NAMES``.
"""

from typing import Any

from helpdesk_rag_chatbot.evals.dataset import DATASET_NAMES

# Retrieval is tuned against the tune split only; the holdout stays untouched.
RETRIEVAL_DATASET = DATASET_NAMES["tune"]
# Per-item score name -> name of the run-level aggregate shown in Langfuse.
RUN_SCORE_NAMES = {
    "hit": "hit_rate",
    "reciprocal_rank": "mrr",
    "doc_recall": "doc_recall",
    "retrieved_nothing": "abstain_empty_rate",
}


def expected_docs(expected_output: dict[str, Any]) -> set[tuple[str, str]]:
    """Return the documents a dataset item expects the retriever to find.

    Sources are compared at document level, so the section is dropped and
    several sections of the same document collapse into one entry.

    :param expected_output: A dataset item's ``expected_output``, as built by
        ``to_dataset_item``; its ``sources`` is a list of ``ExpectedSource`` dicts.
    :return: The distinct ``(doc_id, version)`` pairs; empty for unanswerable items.
    """
    return {
        (source["doc_id"], source["version"]) for source in expected_output["sources"]
    }


def hit(retrieved: list[tuple[str, str]], expected: set[tuple[str, str]]) -> float:
    """Return 1.0 if any retrieved document is an expected one, else 0.0."""
    return float(any(doc in expected for doc in retrieved))


def reciprocal_rank(
    retrieved: list[tuple[str, str]], expected: set[tuple[str, str]]
) -> float:
    """Return 1 / rank of the first retrieved document that is expected.

    Ranks start at 1, so a match in first place scores 1.0 and in second 0.5.
    Only the first match counts; later ones don't change the score.

    :param retrieved: ``(doc_id, version)`` pairs in the order the retriever ranked them.
    :param expected: The ``(doc_id, version)`` pairs from ``expected_docs``.
    :return: The reciprocal rank, or 0.0 when no retrieved document is expected.
    """
    for rank, doc in enumerate(retrieved, start=1):
        if doc in expected:
            return 1 / rank
    return 0.0


def doc_recall(
    retrieved: list[tuple[str, str]], expected: set[tuple[str, str]]
) -> float | None:
    """Return the share of expected documents that the retriever found.

    :param retrieved: ``(doc_id, version)`` pairs the retriever returned.
    :param expected: The ``(doc_id, version)`` pairs from ``expected_docs``.
    :return: Found / expected, from 0.0 to 1.0; ``None`` when nothing is
        expected (unanswerable items), so the run average leaves them out.
    """
    if not expected:
        return None

    found = set(retrieved).intersection(expected)
    return len(found) / len(expected)
