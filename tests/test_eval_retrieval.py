from types import SimpleNamespace

from fakes import FakeRetriever
from langchain_core.documents import Document

from helpdesk_rag_chatbot.evals.dataset import (
    EvalQuestion,
    ExpectedSource,
    to_dataset_item,
)
from helpdesk_rag_chatbot.evals.retrieval import (
    doc_recall,
    expected_docs,
    hit,
    make_retrieval_task,
    reciprocal_rank,
    retrieval_evaluator,
    retrieval_run_evaluator,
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


def scores_of(evaluations) -> dict:
    return {evaluation.name: evaluation.value for evaluation in evaluations}


def test_retrieval_evaluator_scores_an_answerable_item() -> None:
    # Shapes as Langfuse passes them: the task's output is the retrieved
    # chunks, best first; expected_output is what to_dataset_item uploaded.
    output = [
        {"doc_id": "it-vpn-guide", "version": "1.0"},
        {"doc_id": "it-password-mfa-policy", "version": "2.0"},
        {"doc_id": "it-password-mfa-policy", "version": "2.0"},
    ]
    expected_output = {
        "sources": [
            {
                "doc_id": "it-password-mfa-policy",
                "version": "2.0",
                "section": "Password requirements",
            }
        ],
        "should_abstain": False,
    }

    evaluations = retrieval_evaluator(
        input={"question": "What is the minimum length for my Corvane ID password?"},
        output=output,
        expected_output=expected_output,
    )

    # Exactly these three: no retrieved_nothing, which belongs to abstain items.
    assert scores_of(evaluations) == {
        "hit": 1.0,
        "reciprocal_rank": 0.5,  # first match is at rank 2
        "doc_recall": 1.0,
    }


def test_retrieval_evaluator_scores_abstain_items_only_on_retrieving_nothing() -> None:
    # No hit / reciprocal_rank of 0 here, or abstain items would drag hit_rate down.
    evaluations = retrieval_evaluator(
        input={"question": "What is the CEO's home address?"},
        output=[],
        expected_output={"sources": [], "should_abstain": True},
    )

    assert scores_of(evaluations) == {"retrieved_nothing": 1.0}


def test_retrieval_evaluator_flags_an_abstain_item_that_retrieved_chunks() -> None:
    evaluations = retrieval_evaluator(
        input={"question": "What is the CEO's home address?"},
        output=[{"doc_id": "it-vpn-guide", "version": "1.0"}],
        expected_output={"sources": [], "should_abstain": True},
    )

    assert scores_of(evaluations) == {"retrieved_nothing": 0.0}


def test_retrieval_evaluator_matches_a_numeric_version() -> None:
    # An unquoted "version: 2.0" in a doc's metadata comes back as a float.
    evaluations = retrieval_evaluator(
        input={"question": "How do I connect to the VPN?"},
        output=[{"doc_id": "it-vpn-guide", "version": 2.0}],
        expected_output={
            "sources": [
                {"doc_id": "it-vpn-guide", "version": "2.0", "section": "Setup"}
            ],
            "should_abstain": False,
        },
    )

    assert scores_of(evaluations)["hit"] == 1.0


def run_scores(*item_evaluations) -> dict:
    # Stand-in for Langfuse's ExperimentItemResult: only .evaluations is read.
    item_results = [SimpleNamespace(evaluations=e) for e in item_evaluations]
    return scores_of(retrieval_run_evaluator(item_results=item_results))


def test_retrieval_run_evaluator_averages_each_score_over_items_that_have_it() -> None:
    answerable = {
        "sources": [{"doc_id": "doc-a", "version": "1.0", "section": "S"}],
        "should_abstain": False,
    }
    abstain = {"sources": [], "should_abstain": True}
    found_at_1 = retrieval_evaluator(
        input={},
        output=[{"doc_id": "doc-a", "version": "1.0"}],
        expected_output=answerable,
    )
    missed = retrieval_evaluator(
        input={},
        output=[{"doc_id": "doc-b", "version": "1.0"}],
        expected_output=answerable,
    )
    abstained = retrieval_evaluator(input={}, output=[], expected_output=abstain)

    # hit_rate is 1/2, not 1/3: the abstain item is not counted as a miss.
    assert run_scores(found_at_1, missed, abstained) == {
        "hit_rate": 0.5,
        "mrr": 0.5,
        "doc_recall": 0.5,
        "abstain_empty_rate": 1.0,
    }


def test_retrieval_run_evaluator_returns_nothing_for_an_empty_run() -> None:
    assert run_scores() == {}


def test_retrieval_task_returns_docs_in_rank_order() -> None:
    retriever = FakeRetriever(
        docs=[
            Document(page_content="b", metadata={"doc_id": "doc-b", "version": "1.0"}),
            Document(page_content="a", metadata={"doc_id": "doc-a", "version": "2.0"}),
        ]
    )
    task = make_retrieval_task(retriever)

    output = task(
        item=SimpleNamespace(input={"question": "How do I reset my password?"})
    )

    assert output == [
        {"doc_id": "doc-b", "version": "1.0"},
        {"doc_id": "doc-a", "version": "2.0"},
    ]
    # The question text, not the whole {"question": ...} input dict.
    assert retriever.queries == ["How do I reset my password?"]


def test_retrieval_task_returns_empty_list_when_nothing_retrieved() -> None:
    task = make_retrieval_task(FakeRetriever(docs=[]))

    output = task(
        item=SimpleNamespace(input={"question": "What is the CEO's address?"})
    )

    # The evaluator reads [] as "retrieved nothing".
    assert output == []
