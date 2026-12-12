import asyncio
import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import AsyncIterator, Iterator, Type, TypeVar

from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.router import select_tool_async
from agent.study_agent import gradio_agent_stream_async
from llm.base import (
    LLMAuthError,
    LLMConnectionError,
    LLMEmptyResponseError,
    LLMProvider,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMValidationError,
    ProviderConfig,
)
from llm.client import (
    ask_ai_async,
    ask_ai_stream_async,
    generate_structured_async,
)
from llm.factory import reset_provider, set_provider
from llm.gemini_provider import GeminiProvider
from llm.router import reset_model_router
from schemas import Quiz, ToolDecision
from tools.quiz import generate_quiz_async

T = TypeVar("T", bound=BaseModel)


class AsyncFakeProvider(LLMProvider):
    """Non-blocking async fake provider for testing concurrency, streaming, and errors."""

    def __init__(self, delay_seconds: float = 0.0) -> None:
        self.delay_seconds = delay_seconds
        self.calls: list[dict] = []
        self.next_text = "Async fake response"
        self.next_chunks = ["Async ", "stream ", "OK."]
        self.next_structured_json: str | None = None
        self.next_error: Exception | None = None

    @property
    def provider_name(self) -> str:
        return "async_fake"

    def generate(self, prompt: str, temperature: float = 0.3, model: str | None = None) -> str:
        return self.next_text

    def stream(self, prompt: str, temperature: float = 0.3, model: str | None = None) -> Iterator[str]:
        yield from self.next_chunks

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> T:
        if self.next_structured_json is None:
            raise LLMEmptyResponseError("No structured JSON set.")
        return response_schema.model_validate_json(self.next_structured_json)

    async def generate_async(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> str:
        self.calls.append({"op": "generate_async", "prompt": prompt, "temperature": temperature, "model": model})
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.next_error:
            raise self.next_error
        return f"{self.next_text}: {prompt}"

    async def stream_async(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        self.calls.append({"op": "stream_async", "prompt": prompt, "temperature": temperature, "model": model})
        if self.next_error:
            raise self.next_error
        for chunk in self.next_chunks:
            if self.delay_seconds > 0:
                await asyncio.sleep(self.delay_seconds / max(1, len(self.next_chunks)))
            yield chunk

    async def generate_structured_async(
        self,
        prompt: str,
        response_schema: Type[T],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> T:
        self.calls.append(
            {
                "op": "generate_structured_async",
                "prompt": prompt,
                "temperature": temperature,
                "model": model,
            }
        )
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if self.next_error:
            raise self.next_error
        if self.next_structured_json is None:
            raise LLMEmptyResponseError("No structured JSON set.")
        return response_schema.model_validate_json(self.next_structured_json)


class TestAsyncLLMFacadeAndDI(unittest.IsolatedAsyncioTestCase):
    def tearDown(self):
        reset_provider()
        reset_model_router()

    async def test_generate_async_stream_async_and_structured_async_with_di(self):
        fake = AsyncFakeProvider()
        fake.next_structured_json = json.dumps(
            {
                "use_tool": True,
                "tool_name": "explain_concept",
                "response_language": "English",
                "arguments": {"concept": "AsyncIO", "level": "Intermediate"},
            }
        )

        text = await ask_ai_async("Explain AsyncIO", temperature=0.4, provider=fake)
        self.assertEqual(text, "Async fake response: Explain AsyncIO")

        chunks = [c async for c in ask_ai_stream_async("Stream this", provider=fake)]
        self.assertEqual(chunks, ["Async ", "stream ", "OK."])

        decision = await generate_structured_async(
            "Route this", ToolDecision, temperature=0.1, provider=fake
        )
        self.assertEqual(decision.tool_name, "explain_concept")
        self.assertEqual(decision.arguments.concept, "AsyncIO")

    async def test_async_call_does_not_block_event_loop(self):
        fake = AsyncFakeProvider(delay_seconds=0.12)
        heartbeat_ticks = 0

        async def heartbeat():
            nonlocal heartbeat_ticks
            for _ in range(5):
                await asyncio.sleep(0.015)
                heartbeat_ticks += 1

        result, _ = await asyncio.gather(
            ask_ai_async("Long query", provider=fake),
            heartbeat(),
        )
        self.assertIn("Long query", result)
        self.assertEqual(heartbeat_ticks, 5)

    async def test_multiple_concurrent_async_requests_run_in_parallel(self):
        fake = AsyncFakeProvider(delay_seconds=0.08)
        start = time.perf_counter()
        results = await asyncio.gather(
            ask_ai_async("Q1", provider=fake),
            ask_ai_async("Q2", provider=fake),
            ask_ai_async("Q3", provider=fake),
            ask_ai_async("Q4", provider=fake),
        )
        elapsed = time.perf_counter() - start
        self.assertEqual(len(results), 4)
        # 4 sequential 0.08s calls would take >= 0.32s; concurrent execution finishes well under 0.25s
        self.assertLess(elapsed, 0.25)

    async def test_async_timeout_and_error_handling(self):
        fake = AsyncFakeProvider()
        fake.next_error = LLMTimeoutError("Request timed out")
        with self.assertRaises(LLMTimeoutError):
            await ask_ai_async("Will timeout", provider=fake)

        fake.next_error = LLMRateLimitError("429")
        with self.assertRaises(LLMRateLimitError):
            _ = [c async for c in ask_ai_stream_async("Rate limited", provider=fake)]

    async def test_async_agent_and_quiz_pipeline_with_fake_provider(self):
        fake = AsyncFakeProvider()
        set_provider(fake)

        # 1. select_tool_async + gradio_agent_stream_async (explain path)
        fake.next_structured_json = json.dumps(
            {
                "use_tool": True,
                "tool_name": "explain_concept",
                "response_language": "Arabic",
                "arguments": {"concept": "LLMs", "level": "Beginner"},
            }
        )
        decision = await select_tool_async("اشرح ال LLMs")
        self.assertEqual(decision.tool_name, "explain_concept")

        steps = [step async for step in gradio_agent_stream_async("اشرح ال LLMs", [])]
        self.assertEqual(steps[-1][0][-1]["content"], "Async stream OK.")
        self.assertEqual(len(steps[-1][1]), 2)

        # 2. generate_quiz_async
        fake.next_structured_json = json.dumps(
            {
                "questions": [
                    {
                        "question": "What is asyncio?",
                        "options": ["A", "B", "C", "D"],
                        "correct_answer": "A",
                        "explanation": "Cooperative concurrency.",
                    }
                ]
            }
        )
        quiz = await generate_quiz_async("Python asyncio notes", num_questions=1)
        self.assertEqual(len(quiz.questions), 1)


class TestGeminiProviderNativeAsync(unittest.IsolatedAsyncioTestCase):
    def _make_gemini_with_aio_mock(self, gen_coro, stream_coro=None):
        aio_models = SimpleNamespace(
            generate_content=gen_coro,
            generate_content_stream=stream_coro or gen_coro,
        )
        mock_client = SimpleNamespace(aio=SimpleNamespace(models=aio_models))
        cfg = ProviderConfig(
            model_name="gemini-3.5-flash-lite",
            api_key="dummy-key",
            timeout_seconds=40.0,
            retry_attempts=2,
        )
        return GeminiProvider(config=cfg, client=mock_client)

    async def test_gemini_generate_async_and_model_override(self):
        seen = {}

        async def mock_gen(**kwargs):
            seen.update(kwargs)
            await asyncio.sleep(0.01)
            return SimpleNamespace(text="Hello async Gemini")

        provider = self._make_gemini_with_aio_mock(mock_gen)
        result = await provider.generate_async("Hi", temperature=0.5, model="gemini-3.5-flash")
        self.assertEqual(result, "Hello async Gemini")
        self.assertEqual(seen["model"], "gemini-3.5-flash")

    async def test_gemini_stream_async_uses_awaited_async_iterator(self):
        async def chunk_gen():
            for part in ["One ", "Two ", "Three"]:
                await asyncio.sleep(0.005)
                yield SimpleNamespace(text=part)

        async def mock_stream(**kwargs):
            return chunk_gen()

        provider = self._make_gemini_with_aio_mock(mock_stream, stream_coro=mock_stream)
        collected = [c async for c in provider.stream_async("Count")]
        self.assertEqual(collected, ["One ", "Two ", "Three"])

    async def test_gemini_generate_structured_async_validates_pydantic(self):
        payload = json.dumps(
            {
                "questions": [
                    {
                        "question": "Q1?",
                        "options": ["1", "2", "3", "4"],
                        "correct_answer": "1",
                        "explanation": "Exp",
                    }
                ]
            }
        )

        async def mock_gen(**kwargs):
            return SimpleNamespace(text=payload)

        provider = self._make_gemini_with_aio_mock(mock_gen)
        quiz = await provider.generate_structured_async("Quiz me", Quiz)
        self.assertEqual(len(quiz.questions), 1)

    async def test_gemini_async_error_translation(self):
        error_cases = [
            (TimeoutError("deadline exceeded"), LLMTimeoutError),
            (RuntimeError("429 RESOURCE_EXHAUSTED"), LLMRateLimitError),
            (RuntimeError("401 UNAUTHENTICATED"), LLMAuthError),
            (ConnectionError("getaddrinfo failed"), LLMConnectionError),
        ]
        for raw_exc, expected_cls in error_cases:
            async def _fail(**kwargs):
                raise raw_exc

            provider = self._make_gemini_with_aio_mock(_fail)
            with self.assertRaises(expected_cls):
                await provider.generate_async("Test")

        async def _bad_json(**kwargs):
            return SimpleNamespace(text="{broken json")

        provider = self._make_gemini_with_aio_mock(_bad_json)
        with self.assertRaises(LLMValidationError):
            await provider.generate_structured_async("Route", ToolDecision)

        async def _empty(**kwargs):
            return SimpleNamespace(text=None)

        provider = self._make_gemini_with_aio_mock(_empty)
        with self.assertRaises(LLMEmptyResponseError):
            await provider.generate_async("Empty")


if __name__ == "__main__":
    unittest.main()
