import logging
import re
from typing import Any

from pydantic import ValidationError

from config import MAX_CHARS_PER_MESSAGE, MAX_HISTORY_MESSAGES
from llm.base import (
    LLMAuthError,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMValidationError,
)
from schemas import Quiz

logger = logging.getLogger("study_assistant.errors")


def sanitize_history(history: Any) -> list[dict[str, str]]:
    """Validate and normalize conversation history to a safe list of role/content dicts."""
    if not isinstance(history, list):
        return []

    cleaned: list[dict[str, str]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"}:
            continue
        if content is None:
            continue
        text = str(content).strip()
        if not text:
            continue
        cleaned.append({"role": role, "content": text})
    return cleaned


def format_conversation_context(
    history: Any,
    max_messages: int = MAX_HISTORY_MESSAGES,
    max_chars_per_message: int = MAX_CHARS_PER_MESSAGE,
) -> str:
    """Format the most recent valid conversation turns into a bounded context block."""
    safe_history = sanitize_history(history)
    recent_messages = safe_history[-max_messages:]
    lines = []
    for message in recent_messages:
        content = message["content"]
        if len(content) > max_chars_per_message:
            content = content[:max_chars_per_message] + "..."
        lines.append(f"{message['role']}: {content}")
    return "\n".join(lines)


def format_quiz_result(quiz: Quiz) -> str:
    """Render a validated Quiz object into readable Markdown without duplicate labels."""
    formatted_result = ""

    for i, question in enumerate(quiz.questions, start=1):
        formatted_result += f"\n**Question {i}:** {question.question}\n"

        for j, option in enumerate(question.options):
            cleaned_option = re.sub(r"^[A-Da-d][\.\)\:\-]\s*", "", option.strip())
            formatted_result += f"{chr(65 + j)}. {cleaned_option}\n"

        formatted_result += f"\n**Correct Answer:** {question.correct_answer}\n"
        formatted_result += f"**Explanation:** {question.explanation}\n"
        formatted_result += "\n" + "-" * 40 + "\n"

    return formatted_result.strip()


def handle_user_error(error: Exception, context: str = "request") -> str:
    """Log technical details for developers and return a safe, provider-agnostic user message."""
    logger.exception("Error during %s: %s", context, type(error).__name__)

    error_name = type(error).__name__.lower()
    raw_msg = str(error).lower()

    if (
        isinstance(error, (LLMTimeoutError, TimeoutError))
        or "timeout" in error_name
        or "timed out" in raw_msg
    ):
        return "The request took too long to complete. Please try again in a moment."

    if (
        isinstance(error, LLMRateLimitError)
        or "429" in raw_msg
        or "rate limit" in raw_msg
        or "too many requests" in raw_msg
    ):
        return (
            "The AI service is temporarily busy due to rate limits. "
            "Please wait a few seconds and try again."
        )

    if (
        isinstance(error, LLMAuthError)
        or "api_key" in raw_msg
        or "api key" in raw_msg
        or "401" in raw_msg
        or "403" in raw_msg
        or "unauthenticated" in raw_msg
        or "unauthorized" in raw_msg
    ):
        return (
            "The AI service is not properly configured right now. "
            "Please check the environment configuration and server logs."
        )

    if (
        isinstance(error, (LLMConnectionError, ConnectionError))
        or "connect" in error_name
        or "getaddrinfo" in raw_msg
        or "connection" in raw_msg
    ):
        return (
            "Could not reach the AI service. "
            "Please check your internet connection and try again."
        )

    if isinstance(error, LLMEmptyResponseError):
        return "The AI service returned an empty response. Please try again."

    if isinstance(error, (LLMValidationError, ValidationError, ValueError)):
        return (
            "I couldn't process that response cleanly. "
            "Please try rephrasing your request or providing clearer study material."
        )

    return "Something went wrong while processing your request. Please try again."
