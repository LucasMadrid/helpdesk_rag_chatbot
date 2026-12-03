"""Tests for helpdesk_rag_chatbot.adapters.prompts."""

from collections.abc import Callable
from unittest.mock import MagicMock, create_autospec

import pytest
from langchain_core.messages import HumanMessage
from langfuse import Langfuse
from langfuse.api.prompts.types.prompt import Prompt_Text
from langfuse.model import TextPromptClient

from helpdesk_rag_chatbot.adapters import prompts as prompts_adapter
from helpdesk_rag_chatbot.adapters.prompts import (
    SYSTEM_PROMPT_NAME,
    to_langfuse_template,
)
from helpdesk_rag_chatbot.config import Settings
from helpdesk_rag_chatbot.services.prompts import HELPDESK_PROMPT, SYSTEM_PROMPT

SettingsFactory = Callable[..., Settings]


def _text_prompt(
    text: str, version: int = 3, *, is_fallback: bool = False
) -> TextPromptClient:
    """A Langfuse text prompt as ``get_prompt`` returns it, with no network."""
    return TextPromptClient(
        Prompt_Text(
            name=SYSTEM_PROMPT_NAME,
            version=version,
            prompt=text,
            config={},
            labels=["production"],
            tags=[],
        ),
        is_fallback=is_fallback,
    )


def test_to_langfuse_template_round_trips():
    langfuse_prompt = _text_prompt(to_langfuse_template(SYSTEM_PROMPT))

    assert langfuse_prompt.get_langchain_prompt() == SYSTEM_PROMPT


def test_fetch_system_prompt_asks_for_name_label_and_fallback():
    client = MagicMock()

    prompts_adapter.fetch_system_prompt(client, "staging")

    call = client.get_prompt.call_args
    name = call.kwargs.get("name", call.args[0] if call.args else None)
    assert name == SYSTEM_PROMPT_NAME
    assert call.kwargs["label"] == "staging"
    assert call.kwargs["type"] == "text"
    # The fallback is used when Langfuse is unreachable, so it must be the
    # local prompt in Langfuse syntax, or the answer would lose its sources.
    assert call.kwargs["fallback"] == to_langfuse_template(SYSTEM_PROMPT)
    assert "{{context}}" in call.kwargs["fallback"]
    # A hung Langfuse must not stall startup: 2 tries of 2 s, about 4 s.
    assert call.kwargs["fetch_timeout_seconds"] == 2
    assert call.kwargs["max_retries"] == 1


def test_helpdesk_prompt_from_links_langfuse_prompt():
    langfuse_prompt = _text_prompt(
        to_langfuse_template("Custom rules.\nSources:\n{context}")
    )

    prompt = prompts_adapter.helpdesk_prompt_from(langfuse_prompt)

    assert prompt.metadata["langfuse_prompt"] is langfuse_prompt
    messages = prompt.format_messages(
        context="Use the portal.",
        history=[],
        question=[HumanMessage(content="How do I reset it?")],
    )
    assert messages[0].content == "Custom rules.\nSources:\nUse the portal."


def test_get_helpdesk_prompt_without_tracing_is_constant(
    monkeypatch: pytest.MonkeyPatch, make_settings: SettingsFactory
):
    def no_client(settings: Settings) -> None:
        raise AssertionError("no Langfuse client may be built when tracing is off")

    monkeypatch.setattr(prompts_adapter, "get_langfuse_client", no_client)

    prompt = prompts_adapter.get_helpdesk_prompt(make_settings(LANGFUSE_ENABLED=False))

    assert prompt is HELPDESK_PROMPT


def test_push_system_prompt_sends_text_prompt_with_labels():
    # autospec checks the call against the real create_prompt signature
    # (keyword-only name and prompt), which a plain MagicMock would accept.
    client = create_autospec(Langfuse, instance=True)
    client.create_prompt.return_value.version = 4

    version = prompts_adapter.push_system_prompt(client, ["production", "candidate"])

    kwargs = client.create_prompt.call_args.kwargs
    assert kwargs["name"] == SYSTEM_PROMPT_NAME
    assert kwargs["type"] == "text"
    assert "{{context}}" in kwargs["prompt"]
    assert kwargs["labels"] == ["production", "candidate"]
    assert version == 4


def test_fetch_system_prompt_warns_on_fallback(caplog: pytest.LogCaptureFixture):
    # Langfuse unreachable: the SDK hands back the fallback. The eval and the
    # API must both say so in the logs, not only in metadata.
    client = MagicMock()
    client.get_prompt.return_value = _text_prompt(
        to_langfuse_template(SYSTEM_PROMPT), is_fallback=True
    )

    with caplog.at_level("WARNING", logger=prompts_adapter.__name__):
        prompts_adapter.fetch_system_prompt(client, "candidate")

    [record] = caplog.records
    assert record.levelname == "WARNING"
    assert record.getMessage() == "langfuse prompt unavailable, using local fallback"
    assert record.label == "candidate"


def test_fetch_system_prompt_is_quiet_when_langfuse_answers(
    caplog: pytest.LogCaptureFixture,
):
    client = MagicMock()
    client.get_prompt.return_value = _text_prompt("Rules.\nSources:\n{{context}}")

    with caplog.at_level("WARNING", logger=prompts_adapter.__name__):
        prompts_adapter.fetch_system_prompt(client, "production")

    assert caplog.records == []
