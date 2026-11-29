"""Run the retrieval experiment on the tune dataset in Langfuse.

Run with ``uv run python -m helpdesk_rag_chatbot.evals.run_retrieval``.
"""

from helpdesk_rag_chatbot.adapters.embeddings import get_embeddings
from helpdesk_rag_chatbot.adapters.tracing import get_langfuse_client
from helpdesk_rag_chatbot.adapters.vectorstore import (
    CURRENT_ONLY_FILTER,
    get_retriever,
    get_vector_store,
)
from helpdesk_rag_chatbot.config import get_settings
from helpdesk_rag_chatbot.evals.retrieval import (
    RETRIEVAL_DATASET,
    make_retrieval_task,
    retrieval_evaluator,
    retrieval_run_evaluator,
)
from helpdesk_rag_chatbot.utils.logging_setup import configure_logging


def main() -> None:
    """
    Score the app's retriever on the tune dataset and print the run's metrics.

    The retriever is built exactly as the app builds it (same namespace, ``k``,
    ``min_score`` and current-only filter), so the scores describe what users
    get. The settings are stored as run metadata so runs can be compared in
    Langfuse. Talks to Langfuse even when ``LANGFUSE_ENABLED`` is false,
    because this is an explicit command.
    """
    settings = get_settings()
    configure_logging(level=settings.log_level)

    retriever = get_retriever(
        store=get_vector_store(
            settings, get_embeddings(settings), namespace=settings.splitter
        ),
        k=settings.retrieval_k,
        min_score=settings.retrieval_min_score,
        search_filter=CURRENT_ONLY_FILTER,
    )

    client = get_langfuse_client(settings)
    try:
        # The tune split only; the holdout is scored once, at the end.
        dataset = client.get_dataset(RETRIEVAL_DATASET)
        result = dataset.run_experiment(
            name="retrieval",
            task=make_retrieval_task(retriever),
            evaluators=[retrieval_evaluator],
            run_evaluators=[retrieval_run_evaluator],
            metadata={
                "splitter": settings.splitter,
                "k": settings.retrieval_k,
                "min_score": settings.retrieval_min_score,
            },
        )
        print(result.format())
    finally:
        client.shutdown()


if __name__ == "__main__":
    main()
