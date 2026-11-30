import re

from pydantic import BaseModel

from helpdesk_rag_chatbot.evals.dataset import DATASET_NAMES

ANSWER_DATASET = DATASET_NAMES["tune"]
ANSWER_RUN_SCORE_NAMES = {
    "abstained": "abstain_rate",
    "false_abstain": "false_abstain_rate",
    "citation_precision": "citation_precision",
    "citation_coverage": "citation_coverage",
    "current_version": "current_version_rate",
}


class JudgeVerdict(BaseModel):
    supported: bool
    reason: str


# A citation marker such as "[2]", with any whitespace before it.
CITATION_MARKER = re.compile(r"\s*\[(\d+)\]")
# Markers placed after the sentence's punctuation ("chars. [1]"), moved in
# front of it by ``citation_claims`` so they stay with their sentence.
TRAILING_MARKERS = re.compile(r"([.!?])((?:\s*\[\d+\])+)")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def citation_claims(answer: str) -> list[tuple[str, int]]:
    """Pair each citation marker in an answer with the sentence it supports.

    A sentence with several markers yields one pair per marker; a sentence
    without markers yields nothing.

    >>> citation_claims("Use at least 14 characters [1]. Passphrases are allowed [1][2].")
    [('Use at least 14 characters.', 1), ('Passphrases are allowed.', 1), ('Passphrases are allowed.', 2)]

    :param answer: The model's answer, with ``[n]`` markers.
    :return: ``(sentence without its markers, n)`` pairs, one per marker, in
        the order the markers appear.
    """
    answer = TRAILING_MARKERS.sub(r"\2\1", answer.strip())
    claims = []
    for sentence in SENTENCE_BREAK.split(answer):
        markers = [int(n) for n in CITATION_MARKER.findall(sentence)]
        claim = CITATION_MARKER.sub("", sentence).strip()
        claims.extend((claim, n) for n in markers)
    return claims


def current_version_rate(cited_chunks: list[dict]) -> float | None:
    """Share of cited chunks whose status is "current"; None when nothing is cited.

    >>> current_version_rate([{"status": "current"}, {"status": "superseded"}])
    0.5

    :param cited_chunks: The chunks the answer cites, each one once.
    :return: Current chunks over cited chunks, or ``None`` when the answer
        cites nothing, so the run mean leaves the item out.
    """
    if not cited_chunks:
        return None
    current = sum(chunk["status"] == "current" for chunk in cited_chunks)
    return current / len(cited_chunks)
