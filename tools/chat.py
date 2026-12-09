from config import MAX_USER_INPUT_CHARS
from llm.client import ask_ai
from prompts.templates import TUTOR_INSTRUCTIONS
from utils.formatting import format_conversation_context, handle_user_error

conversation_history: list[dict[str, str]] = []


def study_chat(user_message: str | None) -> str:
    """Have a multi-turn tutor conversation with bounded, error-safe history updates."""
    if not user_message or not str(user_message).strip():
        return "Please enter a question to continue the study chat."

    clean_message = str(user_message).strip()
    if len(clean_message) > MAX_USER_INPUT_CHARS:
        return (
            f"Your message is too long (maximum {MAX_USER_INPUT_CHARS:,} characters). "
            "Please shorten it and try again."
        )

    recent_context = format_conversation_context(conversation_history)
    prompt = (
        f"{TUTOR_INSTRUCTIONS}\n\n{recent_context}\nuser: {clean_message}\nassistant:"
        if recent_context
        else f"{TUTOR_INSTRUCTIONS}\n\nuser: {clean_message}\nassistant:"
    )

    try:
        response = ask_ai(prompt, temperature=0.3)
    except Exception as error:
        return handle_user_error(error, context="study_chat")

    conversation_history.append({"role": "user", "content": clean_message})
    conversation_history.append({"role": "assistant", "content": response})
    return response


def reset_conversation() -> None:
    """Clear the standalone study chat conversation history."""
    conversation_history.clear()
