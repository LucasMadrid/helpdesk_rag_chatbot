from helpdesk_rag_chatbot.evals.dataset import (
    EvalQuestion,
    ExpectedSource,
    to_dataset_item,
)
from helpdesk_rag_chatbot.evals.retrieval import (
    doc_recall,
    expected_docs,
    hit,
    reciprocal_rank,
)

A = ("doc-a", "1.0")
A_V2 = ("doc-a", "2.0")
B = ("doc-b", "1.0")
C = ("doc-c", "1.0")


def test_reciprocal_rank_counts_only_the_first_match() -> None:
    # Ranks 2 and 3 both match; only rank 2 counts.
    assert reciprocal_rank([A, B, C], {B, C}) == 0.5


def test_reciprocal_rank_is_one_for_a_top_match() -> None:
    assert reciprocal_rank([B, A], {B}) == 1.0


def test_reciprocal_rank_is_zero_without_a_match() -> None:
    assert reciprocal_rank([A, B], {C}) == 0.0


def test_hit_is_one_when_any_retrieved_doc_is_expected() -> None:
    assert hit([A, B], {B}) == 1.0


def test_hit_is_zero_without_a_match() -> None:
    assert hit([A, B], {C}) == 0.0


def test_doc_recall_is_the_share_of_expected_docs_found() -> None:
    assert doc_recall([A, C], {A, B}) == 0.5


def test_doc_recall_is_none_when_nothing_is_expected() -> None:
    # Unanswerable items: no division by zero, and no score to average.
    assert doc_recall([A], set()) is None


def test_wrong_version_of_the_right_doc_is_a_miss() -> None:
    # The version trap: same doc_id, outdated version, must not count.
    assert hit([A], {A_V2}) == 0.0
    assert reciprocal_rank([A], {A_V2}) == 0.0


def test_expected_docs_reads_what_to_dataset_item_uploads() -> None:
    question = EvalQuestion(
        id="Q01",
        split="tune",
        type="version",
        question="How do I connect to the VPN?",
        answer="Use the v2.0 client.",
        sources=[
            ExpectedSource(doc_id="doc-a", version="2.0", section="Setup"),
            ExpectedSource(doc_id="doc-a", version="2.0", section="Troubleshooting"),
        ],
    )
    expected_output = to_dataset_item(question)["expected_output"]
    assert expected_docs(expected_output) == {A_V2}


def test_expected_docs_collapses_sections_of_one_document() -> None:
    sources = [
        {"doc_id": "doc-a", "version": "1.0", "section": "Setup"},
        {"doc_id": "doc-a", "version": "1.0", "section": "Troubleshooting"},
        {"doc_id": "doc-b", "version": "2.0", "section": "Intro"},
    ]
    assert expected_docs({"sources": sources}) == {A, ("doc-b", "2.0")}
