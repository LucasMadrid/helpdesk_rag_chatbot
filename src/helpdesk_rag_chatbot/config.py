from functools import lru_cache
from typing import Literal

from pydantic import Field, HttpUrl, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Typed application settings for the helpdesk RAG chatbot.

    Values are read from environment variables, falling back to a `.env` file
    in the working directory. Missing required values raise a validation error
    at instantiation; unknown variables are ignored.

    Groups:
            LiteLLM: gateway URL, API key and model name used for LLM calls.
            Langfuse: public/secret keys and base URL used for tracing, plus
            LANGFUSE_ENABLED (optional, default false) to switch tracing on.
            APP_ENV: environment name sent to Langfuse (optional, default
            "development").
            App DB: connection URL for the application database.
            LLM_TIMEOUT: request timeout in seconds (optional, default 15.0).
            HISTORY_MAX_TOKENS: token budget for earlier turns sent to the model,
            counted approximately (optional, default 2000, must be > 0).
            LOG_LEVEL: logging level (optional, default INFO).
            Chunking: SPLITTER, the splitter registry key (optional, default
            "recursive"); CHUNK_SIZE, max chunk length in characters (optional,
            default 800, must be > 0); CHUNK_OVERLAP, characters shared between
            consecutive chunks (optional, default 100, must be >= 0).
            Vectorstore: PINECONE_API_KEY; PINECONE_INDEX, the index name
            (optional, default "helpdesk-corpus"); EMBEDDING_MODEL (optional,
            default "text-embedding-3-small"); EMBEDDING_DIMENSIONS, vector
            size, which must match the index (optional, default 1536, must be > 0).
            Retrieval: RETRIEVAL_K, chunks returned per query (optional,
            default 4, must be > 0); CONTEXT_MAX_TOKENS, token budget for
            retrieved chunks sent to the model, counted approximately
            (optional, default 3000, must be > 0).
            Evals: EVAL_JUDGE_MODEL, the model that judges citations in the
            answer evals (optional; unset or empty uses LITELLM_MODEL).

    Secrets are `SecretStr`, so they are masked in `repr` and logs; call
    `.get_secret_value()` to read them.
    """

    # LiteLLM configuration
    litellm_url: HttpUrl = Field(validation_alias="LITELLM_URL")
    litellm_key: SecretStr = Field(validation_alias="LITELLM_KEY")
    litellm_model: str = Field(validation_alias="LITELLM_MODEL")

    # Langfuse configuration
    langfuse_public_key: SecretStr = Field(validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr = Field(validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_base_url: HttpUrl = Field(validation_alias="LANGFUSE_BASE_URL")
    langfuse_enabled: bool = Field(default=False, validation_alias="LANGFUSE_ENABLED")
    # Label of the Langfuse prompt version to fetch.
    prompt_label: str = Field(default="production", validation_alias="PROMPT_LABEL")

    # Sent to Langfuse as the trace environment, so dev traces stay out of
    # production dashboards. Lowercase letters, digits, hyphens and underscores only.
    app_env: str = Field(
        default="development",
        validation_alias="APP_ENV",
        pattern=r"^[a-z0-9_-]{1,40}$",
    )

    app_db_url: SecretStr = Field(validation_alias="APP_DB_URL")
    llm_timeout: float = Field(default=15.0, validation_alias="LLM_TIMEOUT")
    history_max_tokens: int = Field(
        default=2000, gt=0, validation_alias="HISTORY_MAX_TOKENS"
    )

    # Split configuration
    splitter: str = Field(default="recursive", validation_alias="SPLITTER")
    chunk_size: int = Field(default=800, gt=0, validation_alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=100, ge=0, validation_alias="CHUNK_OVERLAP")

    # Vectorstore
    pinecone_api_key: SecretStr = Field(validation_alias="PINECONE_API_KEY")
    pinecone_index: str = Field(
        default="helpdesk-corpus", validation_alias="PINECONE_INDEX"
    )
    embedding_model: str = Field(
        default="text-embedding-3-small", validation_alias="EMBEDDING_MODEL"
    )
    embedding_dimensions: int = Field(
        default=1536, gt=0, validation_alias="EMBEDDING_DIMENSIONS"
    )
    retrieval_k: int = Field(default=4, gt=0, validation_alias="RETRIEVAL_K")
    context_max_tokens: int = Field(
        default=3000, gt=0, validation_alias="CONTEXT_MAX_TOKENS"
    )
    retrieval_min_score: float = Field(
        default=0.65, ge=0, le=1, validation_alias="RETRIEVAL_MIN_SCORE"
    )

    # Log configuration
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", validation_alias="LOG_LEVEL"
    )

    # Evals
    eval_judge_model: str | None = Field(
        default=None, validation_alias="EVAL_JUDGE_MODEL"
    )

    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", env_file_encoding="utf-8"
    )


@lru_cache
def get_settings() -> Settings:
    """
    Return the cached application settings instance.

    :return: The cached Settings instance.
    """
    return Settings()
