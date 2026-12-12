from typing import AsyncIterator, Iterator, Type, TypeVar

from pydantic import BaseModel

from llm.base import LLMProvider
from llm.factory import get_provider
from llm.router import TaskType, get_model_router

T = TypeVar("T", bound=BaseModel)


def _resolve_execution(
    default_temperature: float,
    temperature: float | None = None,
    provider: LLMProvider | None = None,
    task: str | TaskType | None = None,
) -> tuple[LLMProvider, float, str | None]:
    """Resolve provider, temperature, and optional routed model without altering legacy calls."""
    if task is None:
        active_provider = provider or get_provider()
        resolved_temp = default_temperature if temperature is None else float(temperature)
        return active_provider, resolved_temp, None

    router = get_model_router()
    route = router.route(task=task, temperature=temperature)
    active_provider = router.resolve_provider(route, explicit_provider=provider)
    return active_provider, route.temperature, route.model_name


# ===== Synchronous Public Facade =====

def ask_ai(
    prompt: str,
    temperature: float | None = None,
    provider: LLMProvider | None = None,
    task: str | TaskType | None = None,
) -> str:
    """Send a prompt synchronously using the active (or injected/routed) LLMProvider."""
    active_provider, resolved_temp, routed_model = _resolve_execution(
        default_temperature=0.3,
        temperature=temperature,
        provider=provider,
        task=task,
    )
    return active_provider.generate(
        prompt=prompt,
        temperature=resolved_temp,
        model=routed_model,
    )


def ask_ai_stream(
    prompt: str,
    temperature: float | None = None,
    provider: LLMProvider | None = None,
    task: str | TaskType | None = None,
) -> Iterator[str]:
    """Stream text chunks synchronously from the active (or injected/routed) LLMProvider."""
    active_provider, resolved_temp, routed_model = _resolve_execution(
        default_temperature=0.3,
        temperature=temperature,
        provider=provider,
        task=task,
    )
    return active_provider.stream(
        prompt=prompt,
        temperature=resolved_temp,
        model=routed_model,
    )


def generate_structured(
    prompt: str,
    response_schema: Type[T],
    temperature: float | None = None,
    provider: LLMProvider | None = None,
    task: str | TaskType | None = None,
) -> T:
    """Generate a Pydantic-validated response synchronously."""
    active_provider, resolved_temp, routed_model = _resolve_execution(
        default_temperature=0.1,
        temperature=temperature,
        provider=provider,
        task=task,
    )
    return active_provider.generate_structured(
        prompt=prompt,
        response_schema=response_schema,
        temperature=resolved_temp,
        model=routed_model,
    )


# ===== Asynchronous Public Facade =====

async def ask_ai_async(
    prompt: str,
    temperature: float | None = None,
    provider: LLMProvider | None = None,
    task: str | TaskType | None = None,
) -> str:
    """Send a prompt asynchronously without blocking the event loop."""
    active_provider, resolved_temp, routed_model = _resolve_execution(
        default_temperature=0.3,
        temperature=temperature,
        provider=provider,
        task=task,
    )
    return await active_provider.generate_async(
        prompt=prompt,
        temperature=resolved_temp,
        model=routed_model,
    )


async def ask_ai_stream_async(
    prompt: str,
    temperature: float | None = None,
    provider: LLMProvider | None = None,
    task: str | TaskType | None = None,
) -> AsyncIterator[str]:
    """Stream text chunks asynchronously from the active (or injected/routed) LLMProvider."""
    active_provider, resolved_temp, routed_model = _resolve_execution(
        default_temperature=0.3,
        temperature=temperature,
        provider=provider,
        task=task,
    )
    async for chunk in active_provider.stream_async(
        prompt=prompt,
        temperature=resolved_temp,
        model=routed_model,
    ):
        yield chunk


async def generate_structured_async(
    prompt: str,
    response_schema: Type[T],
    temperature: float | None = None,
    provider: LLMProvider | None = None,
    task: str | TaskType | None = None,
) -> T:
    """Generate a Pydantic-validated response asynchronously."""
    active_provider, resolved_temp, routed_model = _resolve_execution(
        default_temperature=0.1,
        temperature=temperature,
        provider=provider,
        task=task,
    )
    return await active_provider.generate_structured_async(
        prompt=prompt,
        response_schema=response_schema,
        temperature=resolved_temp,
        model=routed_model,
    )
