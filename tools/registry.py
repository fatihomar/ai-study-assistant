from typing import Any, Callable

from .explain import explain_concept
from .quiz import generate_quiz
from .summarize import summarize_text

AVAILABLE_TOOLS: dict[str, Callable[..., Any]] = {
    "explain_concept": explain_concept,
    "summarize_text": summarize_text,
    "generate_quiz": generate_quiz,
}

TOOL_DESCRIPTIONS: list[dict[str, Any]] = [
    {
        "name": "explain_concept",
        "description": "Explain an academic concept in a clear and simple way.",
        "parameters": {
            "concept": "The concept that needs to be explained.",
            "level": "The student's level: Beginner, Intermediate, or Advanced.",
        },
    },
    {
        "name": "summarize_text",
        "description": "Summarize academic study material.",
        "parameters": {
            "text": "The study material to summarize.",
            "summary_length": "The desired length: Short, Medium, or Long.",
        },
    },
    {
        "name": "generate_quiz",
        "description": "Generate multiple-choice questions from study material.",
        "parameters": {
            "text": "The study material used to generate questions.",
            "num_questions": "The number of questions to generate.",
        },
    },
]
