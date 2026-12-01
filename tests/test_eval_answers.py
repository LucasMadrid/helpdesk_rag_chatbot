import asyncio
from types import SimpleNamespace

import pytest
from fakes import FakeRetriever
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda
from langfuse import Evaluation

from helpdesk_rag_chatbot.evals.answers import (
    JUDGE_PROMPT,
    JudgeVerdict,
    answer_run_evaluator,
    citation_claims,
    citation_precision,
    current_version_rate,
    make_answer_evaluator,
    make_answer_task,
)
from helpdesk_rag_chatbot.services.chat import ChatService


def test_citation_claims_strips_markers_from_each_sentence() -> None:
    answer = "Use at least 14 characters [1]. Reset it in the portal [2]."

    assert citation_claims(answer) == [
        ("Use at least 14 characters.", 1),
        ("Reset it in the portal.", 2),
    ]


def test_citation_claims_gives_one_pair_per_marker() -> None:
    answer = "Passphrases are allowed [1][2]."

    assert citation_claims(answer) == [
        ("Passphrases are allowed.", 1),
        ("Passphrases are allowed.", 2),
    ]


def test_citation_claims_is_empty_without_markers() -> None:
    answer = "I don't know based on the available documents."

    assert citation_claims(answer) == []


def test_citation_claims_keeps_a_marker_after_the_period_with_its_sentence() -> None:
    # Models sometimes put the marker after the punctuation; it must not
    # attach to the next sentence or merge the two.
    answer = "Use 14 characters. [1] Rotate it yearly.[2]"

    assert citation_claims(answer) == [
        ("Use 14 characters.", 1),
        ("Rotate it yearly.", 2),
    ]


def test_current_version_rate_counts_superseded_chunks() -> None:
    cited_chunks = [
        {
            "doc_id": "it-password-mfa-policy",
            "version": "2.0",
            "status": "current",
            "text": "...",
        },
        {
            "doc_id": "it-password-mfa-policy",
            "version": "1.0",
            "status": "superseded",
            "text": "...",
        },
    ]

    assert current_version_rate(cited_chunks) == 0.5
    # Nothing cited: None, not 0.0, so the run mean leaves the item out.
    assert current_version_rate([]) is None


def test_judge_prompt_needs_only_claim_and_chunk() -> None:
    assert set(JUDGE_PROMPT.input_variables) == {"claim", "chunk"}


def test_judge_prompt_puts_claim_and_chunk_in_the_human_message() -> None:
    messages = JUDGE_PROMPT.format_messages(
        claim="Use at least 14 characters.",
        chunk="Passwords must be at least 14 characters long.",
    )

    assert [m.type for m in messages] == ["system", "human"]
    assert "Use at least 14 characters." in messages[1].content
    assert "Passwords must be at least 14 characters long." in messages[1].content


CHUNKS = [
    {
        "doc_id": "it-password-policy",
        "version": "2.0",
        "status": "current",
        "text": "14 chars",
    },
    {"doc_id": "it-vpn-setup", "version": "1.0", "status": "current", "text": "VPN"},
]


def keyword_judge(calls: list[dict]) -> RunnableLambda:
    """A judge that supports a claim when the chunk text appears in it."""

    def judge(inputs: dict) -> JudgeVerdict:
        calls.append(inputs)
        return JudgeVerdict(supported=inputs["chunk"] in inputs["claim"], reason="")

    return RunnableLambda(judge)


def test_citation_precision_scores_each_claim_against_its_chunk() -> None:
    calls: list[dict] = []
    answer = "Use 14 chars [1]. Use 14 chars too [2]."

    score = asyncio.run(citation_precision(answer, CHUNKS, keyword_judge(calls)))

    assert score == 0.5
    # The judge calls run concurrently, so their order is not fixed.
    assert sorted(calls, key=lambda c: c["claim"]) == [
        {"claim": "Use 14 chars too.", "chunk": "VPN"},
        {"claim": "Use 14 chars.", "chunk": "14 chars"},
    ]


def test_citation_precision_counts_out_of_range_markers_without_judging() -> None:
    calls: list[dict] = []
    answer = "Use 14 chars [1]. Connect to the VPN [3]. Nothing here [0]."

    score = asyncio.run(citation_precision(answer, CHUNKS, keyword_judge(calls)))

    assert score == 1 / 3
    assert [c["chunk"] for c in calls] == ["14 chars"]


def test_citation_precision_is_none_without_citations() -> None:
    calls: list[dict] = []

    score = asyncio.run(
        citation_precision("I don't know.", CHUNKS, keyword_judge(calls))
    )

    assert score is None
    assert calls == []


def test_citation_precision_judges_each_marker_on_one_sentence() -> None:
    # One sentence citing two chunks, only one of which supports it.
    calls: list[dict] = []
    answer = "Use 14 chars [1][2]."

    score = asyncio.run(citation_precision(answer, CHUNKS, keyword_judge(calls)))

    assert score == 0.5
    assert sorted(calls, key=lambda c: c["chunk"]) == [
        {"claim": "Use 14 chars.", "chunk": "14 chars"},
        {"claim": "Use 14 chars.", "chunk": "VPN"},
    ]


MFA_CHUNK = {
    "doc_id": "it-password-mfa-policy",
    "version": "2.0",
    "status": "current",
    "text": "Passwords",
}
VPN_CHUNK = {
    "doc_id": "it-vpn-guide",
    "version": "1.0",
    "status": "current",
    "text": "VPN",
}
MFA_SOURCE = {"doc_id": "it-password-mfa-policy", "version": "2.0"}
VPN_SOURCE = {"doc_id": "it-vpn-guide", "version": "1.0"}
ANSWERABLE = {"sources": [MFA_SOURCE], "should_abstain": False}
ABSTAIN = {"sources": [], "should_abstain": True}


def evaluate(output: dict, expected_output: dict, calls: list[dict]) -> dict:
    """Run the answer evaluator on one item and return its scores by name."""
    evaluator = make_answer_evaluator(keyword_judge(calls))
    evaluations = asyncio.run(
        evaluator(input={}, output=output, expected_output=expected_output)
    )
    return {e.name: e.value for e in evaluations}


def test_evaluator_scores_abstain_item_with_abstained_only() -> None:
    declined = {"answer": "I don't know.", "sources": [], "chunks": []}
    answered = {
        "answer": "Passwords need 14 characters [1].",
        "sources": [MFA_SOURCE],
        "chunks": [MFA_CHUNK],
    }
    calls: list[dict] = []

    assert evaluate(declined, ABSTAIN, calls) == {"abstained": 1.0}
    assert evaluate(answered, ABSTAIN, calls) == {"abstained": 0.0}
    # Abstain items never reach the judge, even when the answer cites.
    assert calls == []


def test_evaluator_scores_answerable_item() -> None:
    # Chunk 1 ("Passwords") supports both sentences; chunk 2 ("VPN") supports
    # neither, so the extra [2] lowers precision but not coverage.
    output = {
        "answer": "Passwords need 14 characters [1]. Passwords may be passphrases [1][2].",
        "sources": [MFA_SOURCE, VPN_SOURCE],
        "chunks": [MFA_CHUNK, VPN_CHUNK],
    }
    calls: list[dict] = []

    assert evaluate(output, ANSWERABLE, calls) == {
        "false_abstain": 0.0,
        "citation_coverage": 1.0,
        "citation_precision": pytest.approx(2 / 3),
        "current_version": 1.0,
    }
    assert len(calls) == 3


def test_evaluator_skips_precision_when_answerable_item_cites_nothing() -> None:
    output = {"answer": "I don't know.", "sources": [], "chunks": [MFA_CHUNK]}
    calls: list[dict] = []

    assert evaluate(output, ANSWERABLE, calls) == {
        "false_abstain": 1.0,
        "citation_coverage": 0.0,
    }
    assert calls == []


def test_evaluator_reads_each_citation_against_all_chunks_sent() -> None:
    # [3] is the third chunk sent, not the third chunk cited: precision must
    # look it up in the full list, while current_version uses the cited ones.
    superseded = {**VPN_CHUNK, "text": "Passwords", "status": "superseded"}
    output = {
        "answer": "Passwords need 14 characters [1]. Passwords may be passphrases [3].",
        "sources": [MFA_SOURCE, VPN_SOURCE],
        "chunks": [MFA_CHUNK, VPN_CHUNK, superseded],
    }
    calls: list[dict] = []

    scores = evaluate(output, ANSWERABLE, calls)

    assert scores["citation_precision"] == 1.0
    assert scores["current_version"] == 0.5


def test_answer_run_evaluator_uses_answer_run_names() -> None:
    def item(**scores: float) -> SimpleNamespace:
        return SimpleNamespace(
            evaluations=[Evaluation(name=n, value=v) for n, v in scores.items()]
        )

    item_results = [
        item(abstained=1.0),
        item(abstained=0.0),
        item(
            false_abstain=0.0,
            citation_coverage=1.0,
            citation_precision=0.5,
            current_version=1.0,
        ),
    ]

    evaluations = answer_run_evaluator(item_results=item_results)

    assert {e.name: e.value for e in evaluations} == {
        "abstain_rate": 0.5,
        "false_abstain_rate": 0.0,
        "citation_coverage": 1.0,
        "citation_precision": 0.5,
        "current_version_rate": 1.0,
    }


def test_answer_task_returns_answer_sources_and_numbered_chunks() -> None:
    doc_a = Document(
        page_content="Use the portal.",
        metadata={
            "title": "Password Reset",
            "doc_id": "it-password-reset",
            "version": "2.0",
            "status": "current",
        },
    )
    doc_b = Document(
        page_content="Call the service desk.",
        metadata={
            "title": "Password Reset",
            "doc_id": "it-password-reset",
            "version": 1.0,  # unquoted in front matter: must come back as "1.0"
            "status": "superseded",
        },
    )
    service = ChatService(
        FakeListChatModel(responses=["Use the portal [1]."]),
        retriever=FakeRetriever(docs=[doc_a, doc_b]),
    )
    task = make_answer_task(service)

    output = asyncio.run(
        task(item=SimpleNamespace(input={"question": "How do I reset it?"}))
    )

    assert output == {
        "answer": "Use the portal [1].",
        "sources": [{"doc_id": "it-password-reset", "version": "2.0"}],
        "chunks": [
            {
                "doc_id": "it-password-reset",
                "version": "2.0",
                "status": "current",
                "text": "Use the portal.",
            },
            {
                "doc_id": "it-password-reset",
                "version": "1.0",
                "status": "superseded",
                "text": "Call the service desk.",
            },
        ],
    }
