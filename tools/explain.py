from config import MAX_USER_INPUT_CHARS
from llm.client import ask_ai
from prompts.templates import build_explain_prompt


def explain_concept(
    concept: str | None,
    level: str = "Beginner",
    language: str | None = None,
) -> str:
    """Explain an academic concept adapted to the student's level and language."""
    if not concept or not str(concept).strip():
        return "Please specify the concept you would like me to explain."

    clean_concept = str(concept).strip()
    if len(clean_concept) > MAX_USER_INPUT_CHARS:
        return (
            f"The requested concept text is too long (maximum {MAX_USER_INPUT_CHARS:,} characters). "
            "Please shorten it and try again."
        )

    valid_level = level if level in {"Beginner", "Intermediate", "Advanced"} else "Beginner"
    prompt = build_explain_prompt(
        concept=clean_concept,
        level=valid_level,
        language=language,
    )
    return ask_ai(prompt, temperature=0.3)
