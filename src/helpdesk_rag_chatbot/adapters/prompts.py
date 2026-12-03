"""Langfuse prompt management adapter.

Keeps the helpdesk system prompt in Langfuse, so it can be changed and
versioned there without a deploy.
"""

import logging

from langchain_core.prompts import ChatPromptTemplate
from langfuse import Langfuse
from langfuse.model import TextPromptClient

from helpdesk_rag_chatbot.adapters.tracing import get_langfuse_client
from helpdesk_rag_chatbot.config import Settings
from helpdesk_rag_chatbot.services.prompts import (
    HELPDESK_PROMPT,
    SYSTEM_PROMPT,
    build_helpdesk_prompt,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_NAME = "helpdesk-system"

# A hung Langfuse costs at most 2 tries of 2 s (about 4 s) before the fallback;
# a healthy one answers in milliseconds. The SDK passes the timeout in seconds,
# although its docstring says milliseconds.
PROMPT_FETCH_TIMEOUT_SECONDS = 2
PROMPT_FETCH_MAX_RETRIES = 1


def to_langfuse_template(text: str) -> str:
    """Convert a LangChain prompt template to Langfuse's variable syntax.

    LangChain marks a variable as ``{var}`` and Langfuse as ``{{var}}``, so
    ``"Sources:\\n{context}"`` becomes ``"Sources:\\n{{context}}"``. Every brace
    is doubled, so the text must contain no literal braces: an escaped
    ``{{`` in LangChain would come out as ``{{{{``.

    :param text: Prompt text with LangChain ``{var}`` placeholders.
    :return: The same text with each placeholder written as ``{{var}}``.
    """
    return text.replace("{", "{{").replace("}", "}}")


def fetch_system_prompt(client: Langfuse, label: str) -> TextPromptClient:
    """Fetch the helpdesk system prompt from Langfuse.

    Asks for the text prompt named ``SYSTEM_PROMPT_NAME`` at the version that
    carries ``label``. If Langfuse doesn't answer within
    ``PROMPT_FETCH_MAX_RETRIES + 1`` tries of ``PROMPT_FETCH_TIMEOUT_SECONDS``
    each, returns the local ``SYSTEM_PROMPT`` instead, so the API still starts and an eval still runs,
    and logs a warning so the fallback doesn't go unnoticed. Callers fetch it
    once, so a new version given that label in Langfuse needs a restart (or a
    new eval run) to take effect.

    :param client: Langfuse client to fetch the prompt with.
    :param label: Label of the prompt version to fetch, for example
        ``"production"``.
    :return: The prompt version with that label, or the local fallback, whose
        ``is_fallback`` is true.
    """
    prompt = client.get_prompt(
        SYSTEM_PROMPT_NAME,
        label=label,
        type="text",
        fallback=to_langfuse_template(SYSTEM_PROMPT),
        fetch_timeout_seconds=PROMPT_FETCH_TIMEOUT_SECONDS,
        max_retries=PROMPT_FETCH_MAX_RETRIES,
    )
    if prompt.is_fallback:
        logger.warning(
            "langfuse prompt unavailable, using local fallback",
            extra={"prompt_name": SYSTEM_PROMPT_NAME, "label": label},
        )
    return prompt


def helpdesk_prompt_from(prompt: TextPromptClient) -> ChatPromptTemplate:
    """Build the helpdesk chat prompt from a Langfuse system prompt.

    The prompt text is converted back to LangChain's ``{var}`` syntax. The
    prompt object is stored under the ``langfuse_prompt`` metadata key, which
    is where the Langfuse callback handler looks for it, so each traced answer
    is linked to the prompt name and version that produced it. A fallback
    prompt is not linked, because it is not a version stored in Langfuse.

    :param prompt: The system prompt fetched from Langfuse, for example by
        ``fetch_system_prompt``.
    :return: The helpdesk prompt template, with ``prompt`` in its metadata.
    """
    return build_helpdesk_prompt(
        prompt.get_langchain_prompt(),
        metadata={"langfuse_prompt": prompt},
    )


def get_helpdesk_prompt(settings: Settings) -> ChatPromptTemplate:
    """Get the helpdesk prompt, from Langfuse when tracing is on.

    With tracing off, returns the local ``HELPDESK_PROMPT`` and builds no
    Langfuse client. With tracing on, fetches the system prompt version
    labelled ``settings.prompt_label``, or the local prompt with a warning if
    Langfuse can't be reached (see ``fetch_system_prompt``).

    :param settings: App settings: the Langfuse switch, credentials and the
        prompt label to fetch.
    :return: The helpdesk prompt template, with ``langfuse_prompt`` in its
        metadata when tracing is on.
    """
    if not settings.langfuse_enabled:
        return HELPDESK_PROMPT
    prompt = fetch_system_prompt(get_langfuse_client(settings), settings.prompt_label)
    return helpdesk_prompt_from(prompt)


def push_system_prompt(
    client: Langfuse, labels: list[str], commit_message: str | None = None
) -> int:
    """Upload the local system prompt to Langfuse as a new version.

    Sends ``SYSTEM_PROMPT`` in Langfuse syntax as a text prompt named
    ``SYSTEM_PROMPT_NAME``. Every call creates a new version, even when the
    text has not changed. A label points at one version at a time, so each
    label in ``labels`` moves to the new version, and the app picks it up on
    its next start if it fetches that label.

    :param client: Langfuse client to upload the prompt with.
    :param labels: Labels to put on the new version, for example
        ``["production"]``. An empty list adds none.
    :param commit_message: Optional note shown with the version in Langfuse.
    :return: The number of the version that was created.
    """
    prompt = client.create_prompt(
        name=SYSTEM_PROMPT_NAME,
        prompt=to_langfuse_template(SYSTEM_PROMPT),
        type="text",
        labels=labels,
        commit_message=commit_message,
    )
    return prompt.version
