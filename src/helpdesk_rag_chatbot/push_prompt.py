"""Upload the local helpdesk system prompt to Langfuse as a new version.

Run with ``uv run python -m helpdesk_rag_chatbot.push_prompt --label production``.
"""

import argparse

from helpdesk_rag_chatbot.adapters.prompts import push_system_prompt
from helpdesk_rag_chatbot.adapters.tracing import get_langfuse_client
from helpdesk_rag_chatbot.config import get_settings
from helpdesk_rag_chatbot.utils.logging_setup import configure_logging


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """
    Parse the push-prompt command-line options.

    :param argv: The arguments to parse, without the program name; ``None``
        reads ``sys.argv[1:]``.
    :return: The parsed options: ``label``, a list of labels or ``None`` when
        none is given, and ``message``, the commit message or ``None``.
    :raises SystemExit: If an option is unknown. argparse prints the error first.
    """
    parser = argparse.ArgumentParser(
        description="Upload the local system prompt to Langfuse as a new version."
    )
    parser.add_argument(
        "--label",
        action="append",
        help="Label to put on the new version; repeat for several "
        "(default: none, so the running app keeps its current version)",
    )
    parser.add_argument(
        "--message",
        help="Commit message shown with the version in Langfuse",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """
    Push the local system prompt to Langfuse and print the new version number.

    Reads settings from the environment and talks to Langfuse even when
    ``LANGFUSE_ENABLED`` is false, because this is an explicit command. Each
    run creates a new version; the app uses it after its next start, and only
    if it carries the label the app fetches (``PROMPT_LABEL``).

    :param argv: The arguments to parse, without the program name; ``None``
        reads ``sys.argv[1:]``.
    :raises SystemExit: If an option is unknown.
    """
    args = parse_args(argv)  # first, so --help works without a .env
    settings = get_settings()
    configure_logging(level=settings.log_level)

    client = get_langfuse_client(settings)
    try:
        version = push_system_prompt(client, args.label or [], args.message)
    finally:
        client.shutdown()  # stop the SDK's background workers so the command exits

    print(version)


if __name__ == "__main__":
    main()
