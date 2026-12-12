import logging
from dataclasses import dataclass
from enum import Enum

from config import (
    get_llm_provider_name,
    get_model_name,
    get_task_model_name,
    get_task_provider_name,
)
from llm.base import LLMProvider
from llm.factory import get_provider, get_provider_by_name

logger = logging.getLogger("study_assistant.model_router")


class TaskType(str, Enum):
    """Supported AI Study Assistant task types for rule-based model routing."""

    EXPLAIN = "explain"
    SUMMARIZE = "summarize"
    QUIZ = "quiz"
    CHAT = "chat"
    TOOL_ROUTING = "tool_routing"


_TASK_ALIASES: dict[str, TaskType] = {
    "explain": TaskType.EXPLAIN,
    "explain_concept": TaskType.EXPLAIN,
    "summarize": TaskType.SUMMARIZE,
    "summarize_text": TaskType.SUMMARIZE,
    "quiz": TaskType.QUIZ,
    "generate_quiz": TaskType.QUIZ,
    "chat": TaskType.CHAT,
    "study_chat": TaskType.CHAT,
    "tool_routing": TaskType.TOOL_ROUTING,
    "select_tool": TaskType.TOOL_ROUTING,
}

DEFAULT_TASK_TEMPERATURES: dict[TaskType, float] = {
    TaskType.EXPLAIN: 0.3,
    TaskType.SUMMARIZE: 0.3,
    TaskType.QUIZ: 0.3,
    TaskType.CHAT: 0.3,
    TaskType.TOOL_ROUTING: 0.1,
}

DEFAULT_FALLBACK_TEMPERATURE = 0.3


@dataclass(frozen=True)
class RouteConfig:
    """Resolved model routing decision for a given study task."""

    task: str
    provider_name: str
    model_name: str
    temperature: float
    is_known_task: bool = True


class ModelRouter:
    """Rule-based Model Router mapping study tasks to models, temperatures, and providers."""

    def __init__(
        self,
        task_models: dict[str, str] | None = None,
        task_temperatures: dict[str, float] | None = None,
        task_providers: dict[str, str] | None = None,
    ) -> None:
        self._task_models = {
            k.strip().lower(): v.strip()
            for k, v in (task_models or {}).items()
            if v and v.strip()
        }
        self._task_temperatures = {
            k.strip().lower(): float(v)
            for k, v in (task_temperatures or {}).items()
        }
        self._task_providers = {
            k.strip().lower(): v.strip().lower()
            for k, v in (task_providers or {}).items()
            if v and v.strip()
        }

    def normalize_task(self, task: str | TaskType | None) -> tuple[str, TaskType | None]:
        if isinstance(task, TaskType):
            return task.value, task
        if not task or not str(task).strip():
            return "default", None
        raw = str(task).strip().lower()
        canonical = _TASK_ALIASES.get(raw)
        if canonical is not None:
            return canonical.value, canonical
        return raw, None

    def route(
        self,
        task: str | TaskType | None,
        temperature: float | None = None,
        provider_name: str | None = None,
    ) -> RouteConfig:
        """Resolve the target provider, model, and temperature for a task."""
        task_key, known_task = self.normalize_task(task)
        default_provider = get_llm_provider_name()

        if known_task is None:
            if task_key != "default":
                logger.warning(
                    "Unknown task '%s' requested for ModelRouter; falling back to default model.",
                    task_key,
                )
            resolved_provider = (provider_name or default_provider).strip().lower()
            resolved_model = get_model_name(resolved_provider)
            resolved_temp = (
                float(temperature)
                if temperature is not None
                else DEFAULT_FALLBACK_TEMPERATURE
            )
            return RouteConfig(
                task=task_key,
                provider_name=resolved_provider,
                model_name=resolved_model,
                temperature=resolved_temp,
                is_known_task=False,
            )

        resolved_provider = (
            provider_name
            or self._task_providers.get(task_key)
            or get_task_provider_name(task_key)
        ).strip().lower()

        resolved_model = (
            self._task_models.get(task_key)
            or get_task_model_name(task_key, resolved_provider)
        )

        if temperature is not None:
            resolved_temp = float(temperature)
        elif task_key in self._task_temperatures:
            resolved_temp = self._task_temperatures[task_key]
        else:
            resolved_temp = DEFAULT_TASK_TEMPERATURES.get(
                known_task, DEFAULT_FALLBACK_TEMPERATURE
            )

        return RouteConfig(
            task=task_key,
            provider_name=resolved_provider,
            model_name=resolved_model,
            temperature=resolved_temp,
            is_known_task=True,
        )

    def resolve_provider(
        self,
        route: RouteConfig,
        explicit_provider: LLMProvider | None = None,
    ) -> LLMProvider:
        """Resolve the LLMProvider instance while honoring explicit and active DI overrides."""
        if explicit_provider is not None:
            return explicit_provider

        default_provider_name = get_llm_provider_name()
        if route.provider_name == default_provider_name:
            return get_provider()

        return get_provider_by_name(route.provider_name)


_default_router = ModelRouter()


def get_model_router() -> ModelRouter:
    """Return the active ModelRouter instance."""
    return _default_router


def set_model_router(router: ModelRouter) -> None:
    """Inject a custom ModelRouter instance (useful for testing or custom policies)."""
    global _default_router
    if not isinstance(router, ModelRouter):
        raise TypeError("router must be an instance of ModelRouter.")
    _default_router = router


def reset_model_router() -> None:
    """Restore the default rule-based ModelRouter."""
    global _default_router
    _default_router = ModelRouter()


def route_task(
    task: str | TaskType | None,
    temperature: float | None = None,
    provider_name: str | None = None,
) -> RouteConfig:
    """Convenience helper to compute RouteConfig using the active ModelRouter."""
    return get_model_router().route(
        task=task,
        temperature=temperature,
        provider_name=provider_name,
    )
