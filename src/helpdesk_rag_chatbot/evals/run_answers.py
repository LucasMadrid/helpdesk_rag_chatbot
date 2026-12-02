"""Run the answer experiment on the tune dataset in Langfuse.

Run with ``uv run python -m helpdesk_rag_chatbot.evals.run_answers``.
"""

from langchain_core.prompts import ChatPromptTemplate

from helpdesk_rag_chatbot.adapters.embeddings import get_embeddings
from helpdesk_rag_chatbot.adapters.llm import get_chat_model, get_judge_model
from helpdesk_rag_chatbot.adapters.prompts import get_helpdesk_prompt
from helpdesk_rag_chatbot.adapters.tracing import (
    get_callback_handlers,
    get_langfuse_client,
)
from helpdesk_rag_chatbot.adapters.vectorstore import (
    CURRENT_ONLY_FILTER,
    get_retriever,
    get_vector_store,
)
from helpdesk_rag_chatbot.config import get_settings
from helpdesk_rag_chatbot.evals.answers import (
    ANSWER_DATASET,
    answer_run_evaluator,
    make_answer_evaluator,
    make_answer_task,
    make_citation_judge,
)
from helpdesk_rag_chatbot.services.chat import ChatService
from helpdesk_rag_chatbot.utils.logging_setup import configure_logging


def _prompt_version(prompt: ChatPromptTemplate) -> int | str:
    """
    Name the system prompt version a run used, for its metadata.

    :param prompt: The helpdesk prompt the chat service was built with.
    :return: The Langfuse version number, or ``"fallback"`` when the local
        prompt was used: Langfuse was unreachable, or tracing is off so no
        version was fetched.
    """
    langfuse_prompt = (prompt.metadata or {}).get("langfuse_prompt")
    if langfuse_prompt is None or langfuse_prompt.is_fallback:
        return "fallback"
    return langfuse_prompt.version


def main() -> None:
    """
    Score the app's answers on the tune dataset and print the run's metrics.

    The chat service is built exactly as the app builds it (same model, token
    budgets and retriever with the same namespace, ``k``, ``min_score`` and
    current-only filter, and the same Langfuse prompt), so the scores
    describe what users get. Citations are checked by a separate judge model.
    The settings and the prompt version are stored as run metadata so runs
    can be compared in Langfuse. Talks to Langfuse even when
    ``LANGFUSE_ENABLED`` is false, because this is an explicit command.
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
    callbacks = get_callback_handlers(settings)
    prompt = get_helpdesk_prompt(settings)
    service = ChatService(
        get_chat_model(settings),
        callbacks,
        retriever=retriever,
        history_max_tokens=settings.history_max_tokens,
        context_max_tokens=settings.context_max_tokens,
        prompt=prompt,
    )
    judge = make_citation_judge(get_judge_model(settings)).with_config(
        callbacks=callbacks
    )

    client = get_langfuse_client(settings)
    try:
        # The tune split only; the holdout is scored once, at the end.
        dataset = client.get_dataset(ANSWER_DATASET)
        result = dataset.run_experiment(
            name="answers",
            task=make_answer_task(service),
            evaluators=[make_answer_evaluator(judge)],
            run_evaluators=[answer_run_evaluator],
            # One item at a time: concurrent async Pinecone searches share one
            # index session, and the first to finish closes it for the rest
            # ("Session is closed").
            max_concurrency=1,
            metadata={
                "model": settings.litellm_model,
                "judge_model": settings.eval_judge_model or settings.litellm_model,
                "splitter": settings.splitter,
                "k": settings.retrieval_k,
                "min_score": settings.retrieval_min_score,
                "context_max_tokens": settings.context_max_tokens,
                "history_max_tokens": settings.history_max_tokens,
                "prompt_label": settings.prompt_label,
                "prompt_version": _prompt_version(prompt),
            },
        )
        print(result.format())
    finally:
        client.shutdown()


if __name__ == "__main__":
    main()
