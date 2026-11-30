from helpdesk_rag_chatbot.evals.answers import citation_claims, current_version_rate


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
