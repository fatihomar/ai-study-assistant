from typing import Literal
from pydantic import BaseModel


class QuizQuestion(BaseModel):
    question: str
    options: list[str]
    correct_answer: str
    explanation: str


class Quiz(BaseModel):
    questions: list[QuizQuestion]


class ToolArguments(BaseModel):
    concept: str | None = None
    level: Literal["Beginner", "Intermediate", "Advanced"] | None = None
    text: str | None = None
    summary_length: Literal["Short", "Medium", "Long"] | None = None
    num_questions: int | None = None


class ToolDecision(BaseModel):
    use_tool: bool
    tool_name: Literal[
        "explain_concept",
        "summarize_text",
        "generate_quiz",
        "none",
    ]
    response_language: str = "English"
    arguments: ToolArguments
