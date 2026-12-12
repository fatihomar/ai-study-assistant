from llm.client import generate_structured, generate_structured_async
from prompts.templates import build_router_prompt
from schemas import ToolDecision
from tools.registry import AVAILABLE_TOOLS, TOOL_DESCRIPTIONS
from utils.formatting import format_quiz_result


def select_tool(user_message: str, recent_context: str = "") -> ToolDecision:
    """Decide synchronously whether a study tool is required for the latest user message."""
    prompt = build_router_prompt(
        user_message=user_message,
        tool_descriptions=TOOL_DESCRIPTIONS,
        recent_context=recent_context,
    )
    return generate_structured(
        prompt=prompt,
        response_schema=ToolDecision,
        task="tool_routing",
    )


async def select_tool_async(
    user_message: str,
    recent_context: str = "",
) -> ToolDecision:
    """Decide asynchronously whether a study tool is required for the latest user message."""
    prompt = build_router_prompt(
        user_message=user_message,
        tool_descriptions=TOOL_DESCRIPTIONS,
        recent_context=recent_context,
    )
    return await generate_structured_async(
        prompt=prompt,
        response_schema=ToolDecision,
        task="tool_routing",
    )


def execute_tool(decision: ToolDecision, language: str | None = None) -> str:
    """Validate arguments and execute the selected study tool."""
    if not decision.use_tool or decision.tool_name == "none":
        return "No tool was selected."

    tool_fn = AVAILABLE_TOOLS.get(decision.tool_name)
    if tool_fn is None:
        return "Unknown tool."

    arguments = decision.arguments

    if decision.tool_name == "explain_concept":
        if not arguments.concept or not arguments.concept.strip():
            return "Please tell me which concept you would like me to explain."

        return tool_fn(
            concept=arguments.concept.strip(),
            level=arguments.level or "Beginner",
            language=language,
        )

    if decision.tool_name == "summarize_text":
        if not arguments.text or not arguments.text.strip():
            return "Please provide the study material you would like me to summarize."

        return tool_fn(
            text=arguments.text.strip(),
            summary_length=arguments.summary_length or "Medium",
            language=language,
        )

    if decision.tool_name == "generate_quiz":
        quiz_text = (arguments.text or arguments.concept or "").strip()
        if not quiz_text:
            return "Please provide a topic or study material so I can generate quiz questions."

        quiz = tool_fn(
            text=quiz_text,
            num_questions=arguments.num_questions or 5,
            language=language,
        )
        return format_quiz_result(quiz)

    return "Unknown tool."
