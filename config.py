import logging
import os
import sys
from pathlib import Path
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

# Model & HTTP resilience settings
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
REQUEST_TIMEOUT_MS = 40000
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


def get_api_key() -> str:
    """Load the Gemini API key from .env / environment variables or Colab Secrets."""
    if LOCAL_ENV_PATH.exists():
        load_dotenv(dotenv_path=LOCAL_ENV_PATH, override=True)

    api_key = (os.getenv("AI_STUDY_KEY") or "").strip()

    if not api_key and is_running_in_colab():
        try:
            from google.colab import userdata  # type: ignore

            api_key = (userdata.get("AI_STUDY_KEY") or "").strip()
        except Exception:
            api_key = ""

    if not api_key:
        raise ValueError(
            "AI_STUDY_KEY was not found. Please configure it in .env or Colab Secrets."
        )
    return api_key
