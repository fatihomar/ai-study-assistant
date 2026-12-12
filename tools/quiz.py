from config import MAX_QUIZ_QUESTIONS, MAX_USER_INPUT_CHARS
from llm.client import generate_structured, generate_structured_async
from prompts.templates import build_quiz_prompt
from schemas import Quiz


def _prepare_quiz_prompt(
    text: str | None,
    num_questions: int = 5,
    language: str | None = None,
) -> str:
    if not text or not str(text).strip():
        raise ValueError("Study material text is required to generate a quiz.")

    clean_text = str(text).strip()
    if len(clean_text) > MAX_USER_INPUT_CHARS:
        raise ValueError(
            f"Study material exceeds the {MAX_USER_INPUT_CHARS:,} character limit."
        )

    try:
        requested = int(num_questions)
    except (TypeError, ValueError):
        requested = 5

    safe_num_questions = max(1, min(requested, MAX_QUIZ_QUESTIONS))
    return build_quiz_prompt(
        text=clean_text,
        num_questions=safe_num_questions,
        language=language,
    )


def generate_quiz(
    text: str | None,
    num_questions: int = 5,
    language: str | None = None,
) -> Quiz:
    """Generate a validated Pydantic Quiz synchronously."""
    prompt = _prepare_quiz_prompt(
        text=text,
        num_questions=num_questions,
        language=language,
    )
    return generate_structured(
        prompt=prompt,
        response_schema=Quiz,
        task="quiz",
    )


async def generate_quiz_async(
    text: str | None,
    num_questions: int = 5,
    language: str | None = None,
) -> Quiz:
    """Generate a validated Pydantic Quiz asynchronously."""
    prompt = _prepare_quiz_prompt(
        text=text,
        num_questions=num_questions,
        language=language,
    )
    return await generate_structured_async(
        prompt=prompt,
        response_schema=Quiz,
        task="quiz",
    )
