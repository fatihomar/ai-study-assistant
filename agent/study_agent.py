from typing import Any, AsyncIterator, Iterator

from agent.router import execute_tool, select_tool, select_tool_async
from config import MAX_USER_INPUT_CHARS
from llm.client import ask_ai, ask_ai_stream, ask_ai_stream_async
from prompts.templates import (
    build_explain_prompt,
    build_general_chat_prompt,
    build_summarize_prompt,
)
from schemas import ToolDecision
from tools.quiz import generate_quiz, generate_quiz_async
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


def _prepare_stream_plan(
    decision: ToolDecision,
    clean_message: str,
    recent_context: str,
    user_language: str,
) -> tuple[str, str | None, dict[str, Any] | None]:
    """Return (mode, stream_prompt_or_None, quiz_payload_or_None) plus routed task name."""
    arguments = decision.arguments

    if not decision.use_tool or decision.tool_name == "none":
        return (
            "chat",
            build_general_chat_prompt(clean_message, recent_context, user_language),
            None,
        )

    if decision.tool_name == "explain_concept":
        if not arguments.concept or not arguments.concept.strip():
            return (
                "chat",
                build_general_chat_prompt(clean_message, recent_context, user_language),
                None,
            )
        return (
            "explain",
            build_explain_prompt(
                concept=arguments.concept.strip(),
                level=arguments.level or "Beginner",
                language=user_language,
            ),
            None,
        )

    if decision.tool_name == "summarize_text":
        if not arguments.text or not arguments.text.strip():
            return (
                "chat",
                build_general_chat_prompt(clean_message, recent_context, user_language),
                None,
            )
        return (
            "summarize",
            build_summarize_prompt(
                text=arguments.text.strip(),
                summary_length=arguments.summary_length or "Medium",
                language=user_language,
            ),
            None,
        )

    if decision.tool_name == "generate_quiz":
        quiz_text = (arguments.text or arguments.concept or "").strip()
        if not quiz_text:
            return (
                "chat",
                build_general_chat_prompt(clean_message, recent_context, user_language),
                None,
            )
        return (
            "quiz",
            None,
            {
                "text": quiz_text,
                "num_questions": arguments.num_questions or 5,
                "language": user_language,
            },
        )

    return ("fallback", None, None)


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
            result_text = ask_ai(prompt, task="chat")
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
    """Synchronous streaming agent generator for Gradio with sanitized history."""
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
        routed_task, stream_prompt, quiz_payload = _prepare_stream_plan(
            decision, clean_message, recent_context, user_language
        )

        if routed_task == "quiz" and quiz_payload is not None:
            yield (
                base_display
                + [{"role": "assistant", "content": "Generating quiz questions..."}],
                clean_state,
            )
            quiz = generate_quiz(**quiz_payload)
            result_text = format_quiz_result(quiz)
            updated = base_display + [{"role": "assistant", "content": result_text}]
            yield updated, updated
            return

        if stream_prompt is None:
            result_text = execute_tool(decision, language=user_language)
            updated = base_display + [{"role": "assistant", "content": str(result_text)}]
            yield updated, updated
            return

        accumulated = ""
        for chunk_text in ask_ai_stream(stream_prompt, task=routed_task):
            accumulated += chunk_text
            yield base_display + [{"role": "assistant", "content": accumulated}], clean_state

        updated_history = base_display + [{"role": "assistant", "content": accumulated}]
        yield updated_history, updated_history

    except Exception as error:
        error_text = handle_user_error(error, context="gradio_agent_stream")
        error_display = base_display + [{"role": "assistant", "content": error_text}]
        yield error_display, clean_state


async def gradio_agent_stream_async(
    user_message: str | None,
    history: Any,
) -> AsyncIterator[tuple[list[dict[str, str]], list[dict[str, str]]]]:
    """Async streaming agent generator ready for async UI / FastAPI / concurrent callers."""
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
        decision = await select_tool_async(clean_message, recent_context=recent_context)
        user_language = _resolve_language(clean_message, decision.response_language)
        routed_task, stream_prompt, quiz_payload = _prepare_stream_plan(
            decision, clean_message, recent_context, user_language
        )

        if routed_task == "quiz" and quiz_payload is not None:
            yield (
                base_display
                + [{"role": "assistant", "content": "Generating quiz questions..."}],
                clean_state,
            )
            quiz = await generate_quiz_async(**quiz_payload)
            result_text = format_quiz_result(quiz)
            updated = base_display + [{"role": "assistant", "content": result_text}]
            yield updated, updated
            return

        if stream_prompt is None:
            result_text = execute_tool(decision, language=user_language)
            updated = base_display + [{"role": "assistant", "content": str(result_text)}]
            yield updated, updated
            return

        accumulated = ""
        async for chunk_text in ask_ai_stream_async(stream_prompt, task=routed_task):
            accumulated += chunk_text
            yield base_display + [{"role": "assistant", "content": accumulated}], clean_state

        updated_history = base_display + [{"role": "assistant", "content": accumulated}]
        yield updated_history, updated_history

    except Exception as error:
        error_text = handle_user_error(error, context="gradio_agent_stream_async")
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
