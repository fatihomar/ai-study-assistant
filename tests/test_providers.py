import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import AsyncIterator, Iterator, Type, TypeVar
from unittest.mock import patch

from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from agent.router import select_tool
from agent.study_agent import gradio_agent_stream, reset_agent_conversation, study_agent
from llm.base import (
    LLMAuthError,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMError,
    LLMProvider,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMValidationError,
    ProviderConfig,
)
from llm.client import ask_ai, ask_ai_stream, generate_structured
from llm.factory import (
    _PROVIDER_REGISTRY,
    create_provider,
    get_provider,
    list_providers,
    register_provider,
    reset_provider,
    set_provider,
)
from llm.gemini_provider import GeminiProvider
from schemas import Quiz, ToolDecision
from tools.explain import explain_concept
from tools.quiz import generate_quiz
from tools.summarize import summarize_text
from utils.formatting import handle_user_error

T = TypeVar("T", bound=BaseModel)


class FakeProvider(LLMProvider):
    """In-memory fake provider proving the app works with any LLMProvider implementation."""

    def __init__(self, config: ProviderConfig | None = None) -> None:
        self.config = config or ProviderConfig(model_name="fake-model-1", api_key="fake-key")
        self.calls: list[tuple[str, str, float]] = []
        self.next_text = "Fake provider text response"
        self.next_chunks = ["Fake ", "streamed ", "response."]
        self.next_structured_json: str | None = None
        self.next_error: Exception | None = None

    @property
    def provider_name(self) -> str:
        return "fake"

    def generate(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> str:
        self.calls.append(("generate", prompt, temperature))
        if self.next_error:
            raise self.next_error
        return self.next_text

    def stream(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> Iterator[str]:
        self.calls.append(("stream", prompt, temperature))
        if self.next_error:
            raise self.next_error
        yield from self.next_chunks

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> T:
        self.calls.append(("generate_structured", prompt, temperature))
        if self.next_error:
            raise self.next_error
        if self.next_structured_json is None:
            raise LLMEmptyResponseError("No fake structured payload configured.")
        return response_schema.model_validate_json(self.next_structured_json)

    async def generate_async(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> str:
        return self.generate(prompt=prompt, temperature=temperature, model=model)

    async def stream_async(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        for chunk in self.stream(prompt=prompt, temperature=temperature, model=model):
            yield chunk

    async def generate_structured_async(
        self,
        prompt: str,
        response_schema: Type[T],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> T:
        return self.generate_structured(
            prompt=prompt,
            response_schema=response_schema,
            temperature=temperature,
            model=model,
        )


class TestProviderContractAndDI(unittest.TestCase):
    def tearDown(self):
        reset_provider()
        _PROVIDER_REGISTRY.pop("fake_custom", None)

    def test_abc_contract_forbids_incomplete_provider(self):
        class IncompleteProvider(LLMProvider):
            @property
            def provider_name(self) -> str:
                return "broken"

        with self.assertRaises(TypeError):
            IncompleteProvider()  # type: ignore[abstract]

    def test_direct_parameter_dependency_injection_on_client_facade(self):
        fake = FakeProvider()
        fake.next_structured_json = json.dumps(
            {
                "use_tool": True,
                "tool_name": "explain_concept",
                "response_language": "English",
                "arguments": {"concept": "Docker", "level": "Beginner"},
            }
        )

        self.assertEqual(ask_ai("Hello", temperature=0.4, provider=fake), fake.next_text)
        self.assertEqual(list(ask_ai_stream("Stream me", provider=fake)), fake.next_chunks)
        decision = generate_structured("Route this", ToolDecision, provider=fake)
        self.assertEqual(decision.tool_name, "explain_concept")
        self.assertEqual(decision.arguments.concept, "Docker")
        self.assertEqual([c[0] for c in fake.calls], ["generate", "stream", "generate_structured"])

    def test_entire_app_runs_on_fake_provider_without_touching_tools_or_agent(self):
        fake = FakeProvider()
        set_provider(fake)
        reset_agent_conversation()

        # 1. Tools work transparently through the injected FakeProvider
        self.assertEqual(explain_concept("API"), "Fake provider text response")
        self.assertEqual(summarize_text("ML learns from data."), "Fake provider text response")

        fake.next_structured_json = json.dumps(
            {
                "questions": [
                    {
                        "question": "What is ML?",
                        "options": ["A", "B", "C", "D"],
                        "correct_answer": "A",
                        "explanation": "Because.",
                    }
                ]
            }
        )
        quiz = generate_quiz("ML material", num_questions=1)
        self.assertEqual(len(quiz.questions), 1)

        # 2. Router + Study Agent + Streaming Gradio Agent work transparently on FakeProvider
        fake.next_structured_json = json.dumps(
            {
                "use_tool": True,
                "tool_name": "explain_concept",
                "response_language": "English",
                "arguments": {"concept": "Transformers", "level": "Beginner"},
            }
        )
        decision = select_tool("Explain Transformers")
        self.assertEqual(decision.tool_name, "explain_concept")

        agent_reply = study_agent("Explain Transformers")
        self.assertEqual(agent_reply, "Fake provider text response")

        stream_steps = list(gradio_agent_stream("Explain Transformers", []))
        self.assertEqual(stream_steps[-1][0][-1]["content"], "Fake streamed response.")
        self.assertEqual(len(stream_steps[-1][1]), 2)


class TestProviderFactory(unittest.TestCase):
    def tearDown(self):
        reset_provider()
        _PROVIDER_REGISTRY.pop("fake_custom", None)

    def test_gemini_is_registered_by_default(self):
        self.assertIn("gemini", list_providers())

    def test_create_provider_reads_llm_provider_env(self):
        register_provider("fake_custom", lambda cfg: FakeProvider(cfg))
        with patch.dict(
            os.environ,
            {
                "LLM_PROVIDER": "fake_custom",
                "FAKE_CUSTOM_API_KEY": "custom-secret-key",
                "FAKE_CUSTOM_MODEL": "custom-model-v2",
            },
            clear=False,
        ):
            reset_provider()
            provider = get_provider()
            self.assertIsInstance(provider, FakeProvider)
            self.assertEqual(provider.config.api_key, "custom-secret-key")
            self.assertEqual(provider.config.model_name, "custom-model-v2")
            self.assertEqual(provider.config.timeout_seconds, config.REQUEST_TIMEOUT_SECONDS)

    def test_create_provider_rejects_unknown_provider(self):
        with self.assertRaises(ValueError) as ctx:
            create_provider("unknown_xyz")
        self.assertIn("Unsupported LLM provider 'unknown_xyz'", str(ctx.exception))

    def test_set_provider_validates_type(self):
        with self.assertRaises(TypeError):
            set_provider("not-a-provider")  # type: ignore[arg-type]


class TestGeminiProviderAndErrorTranslation(unittest.TestCase):
    def _make_provider_with_mock_client(self, handler):
        mock_models = SimpleNamespace(
            generate_content=handler,
            generate_content_stream=handler,
        )
        mock_client = SimpleNamespace(models=mock_models)
        cfg = ProviderConfig(
            model_name="gemini-3.5-flash-lite",
            api_key="dummy-key",
            timeout_seconds=40.0,
            retry_attempts=2,
            retry_initial_delay=1.0,
            retry_max_delay=5.0,
        )
        return GeminiProvider(config=cfg, client=mock_client)

    def test_gemini_provider_generate_stream_and_structured(self):
        provider = self._make_provider_with_mock_client(
            lambda **kwargs: SimpleNamespace(text="Gemini mock output")
        )
        self.assertEqual(provider.provider_name, "gemini")
        self.assertEqual(provider.generate("Hello", temperature=0.2), "Gemini mock output")

        stream_provider = self._make_provider_with_mock_client(
            lambda **kwargs: iter(
                [SimpleNamespace(text="Chunk 1 "), SimpleNamespace(text="Chunk 2")]
            )
        )
        self.assertEqual(list(stream_provider.stream("Hi")), ["Chunk 1 ", "Chunk 2"])

        valid_quiz = json.dumps(
            {
                "questions": [
                    {
                        "question": "Q?",
                        "options": ["1", "2", "3", "4"],
                        "correct_answer": "1",
                        "explanation": "E",
                    }
                ]
            }
        )
        struct_provider = self._make_provider_with_mock_client(
            lambda **kwargs: SimpleNamespace(text=valid_quiz)
        )
        quiz = struct_provider.generate_structured("Make quiz", Quiz)
        self.assertEqual(len(quiz.questions), 1)

    def test_gemini_provider_empty_response_raises_unified_error(self):
        provider = self._make_provider_with_mock_client(
            lambda **kwargs: SimpleNamespace(text=None)
        )
        with self.assertRaises(LLMEmptyResponseError):
            provider.generate("Hello")
        with self.assertRaises(LLMEmptyResponseError):
            provider.generate_structured("Route", ToolDecision)

    def test_gemini_provider_translates_errors_to_unified_hierarchy(self):
        cases = [
            (TimeoutError("read timed out"), LLMTimeoutError, "too long"),
            (RuntimeError("429 RESOURCE_EXHAUSTED"), LLMRateLimitError, "rate limit"),
            (RuntimeError("401 UNAUTHENTICATED: bad api_key=SECRET_ABC"), LLMAuthError, "not properly configured"),
            (ConnectionError("getaddrinfo failed"), LLMConnectionError, "internet connection"),
        ]
        for raw_exc, expected_cls, expected_user_phrase in cases:
            def _raise(**kwargs):
                raise raw_exc

            provider = self._make_provider_with_mock_client(_raise)
            with self.assertRaises(expected_cls) as ctx:
                provider.generate("Test")
            user_msg = handle_user_error(ctx.exception, context="provider_test")
            self.assertIn(expected_user_phrase, user_msg.lower())
            self.assertNotIn("SECRET_ABC", user_msg)

    def test_gemini_provider_invalid_json_raises_llm_validation_error(self):
        provider = self._make_provider_with_mock_client(
            lambda **kwargs: SimpleNamespace(text="{not valid json")
        )
        with self.assertRaises(LLMValidationError):
            provider.generate_structured("Route", ToolDecision)

    def test_gemini_provider_builds_real_sdk_client_with_timeout_and_retries(self):
        cfg = ProviderConfig(
            model_name="gemini-3.5-flash-lite",
            api_key="dummy-key-for-init-only",
            timeout_seconds=35.0,
            retry_attempts=2,
            retry_initial_delay=1.0,
            retry_max_delay=5.0,
        )
        provider = GeminiProvider(config=cfg)
        sdk_client = provider._get_client()
        self.assertIsNotNone(sdk_client)

    def test_google_genai_sdk_is_isolated_strictly_in_gemini_provider(self):
        import ast

        violations = []
        for py_file in PROJECT_ROOT.rglob("*.py"):
            rel = py_file.relative_to(PROJECT_ROOT).as_posix()
            if rel.startswith("tests/") or rel == "llm/gemini_provider.py":
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "google.genai" or alias.name.startswith("google.genai."):
                            violations.append(rel)
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    names = {alias.name for alias in node.names}
                    if mod == "google.genai" or mod.startswith("google.genai.") or (mod == "google" and "genai" in names):
                        violations.append(rel)
        self.assertEqual(
            violations,
            [],
            f"Direct Google GenAI SDK import found outside llm/gemini_provider.py: {violations}",
        )


if __name__ == "__main__":
    unittest.main()
