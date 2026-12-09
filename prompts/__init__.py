from .templates import (
    AGENT_INSTRUCTIONS,
    QUIZ_INSTRUCTIONS,
    SUMMARIZER_INSTRUCTIONS,
    TUTOR_INSTRUCTIONS,
    build_explain_prompt,
    build_general_chat_prompt,
    build_quiz_prompt,
    build_router_prompt,
    build_summarize_prompt,
)

__all__ = [
    "TUTOR_INSTRUCTIONS",
    "SUMMARIZER_INSTRUCTIONS",
    "QUIZ_INSTRUCTIONS",
    "AGENT_INSTRUCTIONS",
    "build_explain_prompt",
    "build_summarize_prompt",
    "build_quiz_prompt",
    "build_general_chat_prompt",
    "build_router_prompt",
]
