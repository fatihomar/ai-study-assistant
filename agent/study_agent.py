from typing import Any, Iterator

from agent.router import execute_tool, select_tool
from config import MAX_USER_INPUT_CHARS
from llm.client import ask_ai, ask_ai_stream
from prompts.templates import (
    build_explain_prompt,
    build_general_chat_prompt,
    build_summarize_prompt,
)
from tools.quiz import generate_quiz
from utils.formatting import (
    format_conversation_context,
    format_quiz_result,
    handle_user_error,
    sanitize_history,
)
from utils.language import detect_language

agent_conversation_history: list[dict[str, str]] = []


def reset_agent_conversation() -> None:
    """Clear the agent conversation history."""
    agent_conversation_history.clear()


def _resolve_language(user_message: str, router_language: str | None) -> str:
    detected = detect_language(user_message)
    if detected != "English":
        return detected
    if router_language and router_language.strip():
        return router_language.strip()
    return "English"


def study_agent(user_message: str | None) -> str:
    """Synchronous agent entry point with bounded history and graceful error handling."""
    if not user_message or not str(user_message).strip():
        return "Please enter a question or study request."

    clean_message = str(user_message).strip()
    if len(clean_message) > MAX_USER_INPUT_CHARS:
        return (
            f"Your request is too long (maximum {MAX_USER_INPUT_CHARS:,} characters). "
            "Please split it into smaller parts and try again."
        )

    try:
        recent_context = format_conversation_context(agent_conversation_history)
        decision = select_tool(clean_message, recent_context=recent_context)
        user_language = _resolve_language(clean_message, decision.response_language)

        if not decision.use_tool or decision.tool_name == "none":
            prompt = build_general_chat_prompt(
                clean_message=clean_message,
                recent_context=recent_context,
                user_language=user_language,
            )
            result_text = ask_ai(prompt, temperature=0.3)
        else:
            result_text = str(execute_tool(decision, language=user_language))

    except Exception as error:
        return handle_user_error(error, context="study_agent")

    agent_conversation_history.append({"role": "user", "content": clean_message})
    agent_conversation_history.append({"role": "assistant", "content": result_text})
    return result_text


def gradio_agent_stream(
    user_message: str | None,
    history: Any,
) -> Iterator[tuple[list[dict[str, str]], list[dict[str, str]]]]:
    """Streaming agent generator for Gradio with sanitized history and safe error handling."""
    clean_state = sanitize_history(history)
    clean_message = str(user_message or "").strip()

    if not clean_message:
        yield clean_state, clean_state
        return

    base_display = clean_state + [{"role": "user", "content": clean_message}]

    if len(clean_message) > MAX_USER_INPUT_CHARS:
        too_long_msg = (
            f"Your message is too long (maximum {MAX_USER_INPUT_CHARS:,} characters). "
            "Please split it into smaller parts and try again."
        )
        yield base_display + [{"role": "assistant", "content": too_long_msg}], clean_state
        return

    recent_context = format_conversation_context(clean_state)

    try:
        decision = select_tool(clean_message, recent_context=recent_context)
        user_language = _resolve_language(clean_message, decision.response_language)
        arguments = decision.arguments
        stream_prompt: str | None = None

        if not decision.use_tool or decision.tool_name == "none":
            stream_prompt = build_general_chat_prompt(
                clean_message, recent_context, user_language
            )

        elif decision.tool_name == "explain_concept":
            if not arguments.concept or not arguments.concept.strip():
                stream_prompt = build_general_chat_prompt(
                    clean_message, recent_context, user_language
                )
            else:
                stream_prompt = build_explain_prompt(
                    concept=arguments.concept.strip(),
                    level=arguments.level or "Beginner",
                    language=user_language,
                )

        elif decision.tool_name == "summarize_text":
            if not arguments.text or not arguments.text.strip():
                stream_prompt = build_general_chat_prompt(
                    clean_message, recent_context, user_language
                )
            else:
                stream_prompt = build_summarize_prompt(
                    text=arguments.text.strip(),
                    summary_length=arguments.summary_length or "Medium",
                    language=user_language,
                )

        elif decision.tool_name == "generate_quiz":
            quiz_text = (arguments.text or arguments.concept or "").strip()
            if not quiz_text:
                stream_prompt = build_general_chat_prompt(
                    clean_message, recent_context, user_language
                )
            else:
                yield (
                    base_display
                    + [{"role": "assistant", "content": "Generating quiz questions..."}],
                    clean_state,
                )
                quiz = generate_quiz(
                    text=quiz_text,
                    num_questions=arguments.num_questions or 5,
                    language=user_language,
                )
                result_text = format_quiz_result(quiz)
                updated = base_display + [{"role": "assistant", "content": result_text}]
                yield updated, updated
                return

        else:
            result_text = execute_tool(decision, language=user_language)
            updated = base_display + [{"role": "assistant", "content": str(result_text)}]
            yield updated, updated
            return

        accumulated = ""
        for chunk_text in ask_ai_stream(stream_prompt, temperature=0.3):
            accumulated += chunk_text
            yield base_display + [{"role": "assistant", "content": accumulated}], clean_state

        updated_history = base_display + [{"role": "assistant", "content": accumulated}]
        yield updated_history, updated_history

    except Exception as error:
        error_text = handle_user_error(error, context="gradio_agent_stream")
        error_display = base_display + [{"role": "assistant", "content": error_text}]
        yield error_display, clean_state


def gradio_agent(
    user_message: str | None,
    history: Any,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Non-streaming wrapper around gradio_agent_stream for testing or scripting."""
    final_display = sanitize_history(history)
    final_state = sanitize_history(history)
    for display_hist, state_hist in gradio_agent_stream(user_message, history):
        final_display, final_state = display_hist, state_hist
    return final_display, final_state
