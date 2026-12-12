import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv

BASE_DIR = Path(__file__).resolve().parent
LOCAL_ENV_PATH = BASE_DIR / ".env"

if LOCAL_ENV_PATH.exists():
    load_dotenv(dotenv_path=LOCAL_ENV_PATH, override=True)
else:
    load_dotenv(find_dotenv(usecwd=True), override=True)

# Logging configuration for developer diagnostics (never shown raw to end users)
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

# Provider, model, and HTTP resilience settings
DEFAULT_LLM_PROVIDER = "gemini"
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or DEFAULT_LLM_PROVIDER).strip().lower()

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
}

MODEL_NAME = (
    os.getenv("LLM_MODEL")
    or os.getenv("GEMINI_MODEL")
    or DEFAULT_MODELS["gemini"]
).strip()

REQUEST_TIMEOUT_SECONDS = 40.0
REQUEST_TIMEOUT_MS = int(REQUEST_TIMEOUT_SECONDS * 1000)
RETRY_ATTEMPTS = 2
RETRY_INITIAL_DELAY = 1.0
RETRY_MAX_DELAY = 5.0

# Conversation memory & input safety limits
MAX_HISTORY_MESSAGES = 10
MAX_CHARS_PER_MESSAGE = 1200
MAX_USER_INPUT_CHARS = 20000
MAX_QUIZ_QUESTIONS = 15


def is_running_in_colab() -> bool:
    """Detect whether the application is executing inside Google Colab."""
    return "google.colab" in sys.modules or bool(os.getenv("COLAB_RELEASE_TAG"))


def should_share_gradio() -> bool:
    """Use share=True automatically in Colab and share=False locally unless overridden."""
    override = (os.getenv("GRADIO_SHARE") or "").strip().lower()
    if override in {"1", "true", "yes"}:
        return True
    if override in {"0", "false", "no"}:
        return False
    return is_running_in_colab()


def get_llm_provider_name() -> str:
    """Return the configured LLM provider name from environment (defaults to 'gemini')."""
    return (os.getenv("LLM_PROVIDER") or DEFAULT_LLM_PROVIDER).strip().lower()


def get_model_name(provider_name: str | None = None) -> str:
    """Resolve the default model name for the requested provider."""
    provider = (provider_name or get_llm_provider_name()).strip().lower()

    global_override = (os.getenv("LLM_MODEL") or "").strip()
    if global_override:
        return global_override

    provider_env_var = f"{provider.upper()}_MODEL"
    provider_model = (os.getenv(provider_env_var) or "").strip()
    if provider_model:
        return provider_model

    return DEFAULT_MODELS.get(provider, MODEL_NAME)


def get_task_provider_name(task: str) -> str:
    """Resolve optional per-task provider override (LLM_PROVIDER_<TASK>), else default."""
    env_var = f"LLM_PROVIDER_{task.strip().upper()}"
    override = (os.getenv(env_var) or "").strip().lower()
    return override or get_llm_provider_name()


def get_task_model_name(task: str, provider_name: str | None = None) -> str:
    """Resolve optional per-task model override (LLM_MODEL_<TASK>), else provider default."""
    env_var = f"LLM_MODEL_{task.strip().upper()}"
    task_override = (os.getenv(env_var) or "").strip()
    if task_override:
        return task_override
    return get_model_name(provider_name)


def _read_colab_secret(secret_name: str) -> str:
    if not is_running_in_colab():
        return ""
    try:
        from google.colab import userdata  # type: ignore

        return (userdata.get(secret_name) or "").strip()
    except Exception:
        return ""


def get_api_key(provider_name: str | None = None) -> str:
    """Load the API key for the requested provider from .env, env vars, or Colab Secrets."""
    if LOCAL_ENV_PATH.exists():
        load_dotenv(dotenv_path=LOCAL_ENV_PATH, override=False)

    provider = (provider_name or get_llm_provider_name()).strip().lower()

    if provider == "gemini":
        candidates = ["AI_STUDY_KEY", "GEMINI_API_KEY"]
    elif provider == "openai":
        candidates = ["OPENAI_API_KEY"]
    else:
        candidates = [f"{provider.upper()}_API_KEY"]

    for env_var in candidates:
        value = (os.getenv(env_var) or "").strip()
        if value:
            return value
        colab_value = _read_colab_secret(env_var)
        if colab_value:
            return colab_value

    expected_vars = " or ".join(candidates)
    raise ValueError(
        f"API key for provider '{provider}' was not found. "
        f"Please set {expected_vars} in .env or environment variables."
    )


def get_provider_settings(provider_name: str | None = None) -> dict[str, Any]:
    """Build provider-agnostic configuration kwargs suitable for ProviderConfig."""
    provider = (provider_name or get_llm_provider_name()).strip().lower()
    return {
        "model_name": get_model_name(provider),
        "api_key": get_api_key(provider),
        "timeout_seconds": REQUEST_TIMEOUT_SECONDS,
        "retry_attempts": RETRY_ATTEMPTS,
        "retry_initial_delay": RETRY_INITIAL_DELAY,
        "retry_max_delay": RETRY_MAX_DELAY,
    }
