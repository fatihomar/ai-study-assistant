import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from typing import AsyncIterator, Iterator, Type, TypeVar
from unittest.mock import patch

from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from agent.router import select_tool
from llm.base import LLMEmptyResponseError, LLMProvider, ProviderConfig
from llm.client import (
    ask_ai,
    ask_ai_async,
    ask_ai_stream,
    generate_structured,
)
from llm.factory import (
    _PROVIDER_REGISTRY,
    register_provider,
    reset_provider,
    set_provider,
)
from llm.router import (
    ModelRouter,
    TaskType,
    reset_model_router,
    route_task,
    set_model_router,
)
from schemas import Quiz, ToolDecision
from tools.explain import explain_concept
from tools.quiz import generate_quiz
from tools.summarize import summarize_text

T = TypeVar("T", bound=BaseModel)


class RecordingFakeProvider(LLMProvider):
    """Fake provider that records exact (op, model, temperature) for every call."""

    def __init__(self, name: str = "recording_fake", cfg: ProviderConfig | None = None) -> None:
        self._name = name
        self.config = cfg or ProviderConfig(model_name="default-fake-model", api_key="fake")
        self.recorded: list[dict] = []
        self.next_structured_json: str | None = None

    @property
    def provider_name(self) -> str:
        return self._name

    def generate(self, prompt: str, temperature: float = 0.3, model: str | None = None) -> str:
        self.recorded.append({"op": "generate", "model": model, "temperature": temperature})
        return "ok"

    def stream(self, prompt: str, temperature: float = 0.3, model: str | None = None) -> Iterator[str]:
        self.recorded.append({"op": "stream", "model": model, "temperature": temperature})
        yield "ok"

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> T:
        self.recorded.append({"op": "generate_structured", "model": model, "temperature": temperature})
        if self.next_structured_json is None:
            raise LLMEmptyResponseError("No payload")
        return response_schema.model_validate_json(self.next_structured_json)

    async def generate_async(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> str:
        self.recorded.append({"op": "generate_async", "model": model, "temperature": temperature})
        return "ok-async"

    async def stream_async(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        self.recorded.append({"op": "stream_async", "model": model, "temperature": temperature})
        yield "ok-async"

    async def generate_structured_async(
        self,
        prompt: str,
        response_schema: Type[T],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> T:
        self.recorded.append(
            {"op": "generate_structured_async", "model": model, "temperature": temperature}
        )
        if self.next_structured_json is None:
            raise LLMEmptyResponseError("No payload")
        return response_schema.model_validate_json(self.next_structured_json)


class TestModelRouter(unittest.TestCase):
    def tearDown(self):
        reset_model_router()
        reset_provider()
        _PROVIDER_REGISTRY.pop("alt_provider", None)

    def test_default_routing_uses_default_model_when_task_env_unset(self):
        clean_env = {
            "LLM_PROVIDER": "gemini",
            "LLM_MODEL": "",
            "GEMINI_MODEL": "",
            "LLM_MODEL_EXPLAIN": "",
            "LLM_MODEL_SUMMARIZE": "",
            "LLM_MODEL_QUIZ": "",
            "LLM_MODEL_CHAT": "",
            "LLM_MODEL_TOOL_ROUTING": "",
        }
        with patch.dict(os.environ, clean_env, clear=False):
            default_model = config.get_model_name("gemini")
            for task in (
                TaskType.EXPLAIN,
                TaskType.SUMMARIZE,
                TaskType.QUIZ,
                TaskType.CHAT,
                TaskType.TOOL_ROUTING,
            ):
                route = route_task(task)
                self.assertEqual(route.provider_name, "gemini")
                self.assertEqual(route.model_name, default_model)
                self.assertTrue(route.is_known_task)

    def test_env_task_overrides_select_specific_model_per_task(self):
        env = {
            "LLM_PROVIDER": "gemini",
            "LLM_MODEL_EXPLAIN": "gemini-3.5-flash",
            "LLM_MODEL_SUMMARIZE": "gemini-3.5-flash-lite",
            "LLM_MODEL_QUIZ": "gemini-3.6-flash",
            "LLM_MODEL_TOOL_ROUTING": "gemini-3.5-flash-lite",
        }
        with patch.dict(os.environ, env, clear=False):
            self.assertEqual(route_task("explain").model_name, "gemini-3.5-flash")
            self.assertEqual(route_task("explain_concept").model_name, "gemini-3.5-flash")
            self.assertEqual(route_task("summarize").model_name, "gemini-3.5-flash-lite")
            self.assertEqual(route_task("quiz").model_name, "gemini-3.6-flash")
            self.assertEqual(route_task("generate_quiz").model_name, "gemini-3.6-flash")
            self.assertEqual(route_task("tool_routing").model_name, "gemini-3.5-flash-lite")

    def test_task_temperatures_and_explicit_override(self):
        self.assertEqual(route_task(TaskType.TOOL_ROUTING).temperature, 0.1)
        self.assertEqual(route_task(TaskType.EXPLAIN).temperature, 0.3)
        self.assertEqual(route_task(TaskType.QUIZ).temperature, 0.3)
        self.assertEqual(route_task(TaskType.EXPLAIN, temperature=0.8).temperature, 0.8)

    def test_unknown_task_falls_back_gracefully_to_default_model(self):
        with patch.dict(os.environ, {"LLM_PROVIDER": "gemini", "LLM_MODEL": ""}, clear=False):
            route = route_task("some_future_unregistered_task")
            self.assertFalse(route.is_known_task)
            self.assertEqual(route.provider_name, "gemini")
            self.assertEqual(route.model_name, config.get_model_name("gemini"))
            self.assertEqual(route.temperature, 0.3)

    def test_legacy_client_calls_without_task_do_not_override_model(self):
        fake = RecordingFakeProvider()
        ask_ai("Legacy prompt", provider=fake)
        list(ask_ai_stream("Legacy stream", provider=fake))
        asyncio.run(ask_ai_async("Legacy async", provider=fake))

        self.assertEqual(len(fake.recorded), 3)
        for entry in fake.recorded:
            self.assertIsNone(entry["model"])
            self.assertEqual(entry["temperature"], 0.3)

    def test_tools_and_agent_router_pass_routed_models_end_to_end(self):
        fake = RecordingFakeProvider()
        set_provider(fake)

        custom_router = ModelRouter(
            task_models={
                "explain": "model-for-explain",
                "summarize": "model-for-summarize",
                "quiz": "model-for-quiz",
                "tool_routing": "model-for-routing",
            },
            task_temperatures={"explain": 0.45},
        )
        set_model_router(custom_router)

        explain_concept("Neural Networks")
        summarize_text("ML learns patterns from data.")

        fake.next_structured_json = json.dumps(
            {
                "questions": [
                    {
                        "question": "Q?",
                        "options": ["A", "B", "C", "D"],
                        "correct_answer": "A",
                        "explanation": "E",
                    }
                ]
            }
        )
        generate_quiz("Study text", num_questions=1)

        fake.next_structured_json = json.dumps(
            {
                "use_tool": True,
                "tool_name": "explain_concept",
                "response_language": "English",
                "arguments": {"concept": "APIs", "level": "Beginner"},
            }
        )
        select_tool("Explain APIs")

        self.assertEqual(
            fake.recorded,
            [
                {"op": "generate", "model": "model-for-explain", "temperature": 0.45},
                {"op": "generate", "model": "model-for-summarize", "temperature": 0.3},
                {"op": "generate_structured", "model": "model-for-quiz", "temperature": 0.3},
                {"op": "generate_structured", "model": "model-for-routing", "temperature": 0.1},
            ],
        )

    def test_cross_provider_task_routing_uses_registered_provider(self):
        alt_instance = RecordingFakeProvider(name="alt_provider")
        register_provider("alt_provider", lambda cfg: alt_instance)

        env = {
            "LLM_PROVIDER": "gemini",
            "LLM_PROVIDER_QUIZ": "alt_provider",
            "LLM_MODEL_QUIZ": "alt-quiz-model",
            "ALT_PROVIDER_API_KEY": "alt-key",
        }
        with patch.dict(os.environ, env, clear=False):
            alt_instance.next_structured_json = json.dumps(
                {
                    "questions": [
                        {
                            "question": "Cross-provider Q?",
                            "options": ["1", "2", "3", "4"],
                            "correct_answer": "1",
                            "explanation": "Works.",
                        }
                    ]
                }
            )
            quiz = generate_structured("Quiz", Quiz, task="quiz")
            self.assertEqual(len(quiz.questions), 1)
            self.assertEqual(alt_instance.recorded[-1]["model"], "alt-quiz-model")


if __name__ == "__main__":
    unittest.main()
