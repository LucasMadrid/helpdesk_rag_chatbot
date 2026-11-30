import asyncio

from langchain_core.runnables import RunnableLambda

from helpdesk_rag_chatbot.evals.answers import (
    JUDGE_PROMPT,
    JudgeVerdict,
    citation_claims,
    citation_precision,
    current_version_rate,
)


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
