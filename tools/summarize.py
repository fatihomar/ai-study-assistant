from config import MAX_USER_INPUT_CHARS
from llm.client import ask_ai
from prompts.templates import build_summarize_prompt


def summarize_text(
    text: str | None,
    summary_length: str = "Medium",
    language: str | None = None,
) -> str:
    """Summarize academic study material at Short, Medium, or Long detail."""
    if not text or not str(text).strip():
        return "Please provide the study material you would like me to summarize."

    clean_text = str(text).strip()
    if len(clean_text) > MAX_USER_INPUT_CHARS:
        return (
            f"The provided text is too long to summarize at once "
            f"(maximum {MAX_USER_INPUT_CHARS:,} characters). "
            "Please split it into smaller sections and try again."
        )

    valid_length = (
        summary_length if summary_length in {"Short", "Medium", "Long"} else "Medium"
    )
    prompt = build_summarize_prompt(
        text=clean_text,
        summary_length=valid_length,
        language=language,
    )
    return ask_ai(prompt, task="summarize")
