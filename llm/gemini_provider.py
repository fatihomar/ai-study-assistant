from typing import Any, AsyncIterator, Iterator, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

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

T = TypeVar("T", bound=BaseModel)


class GeminiProvider(LLMProvider):
    """Google Gemini implementation of the unified sync + async LLMProvider contract."""

    def __init__(self, config: ProviderConfig, client: Any | None = None) -> None:
        self._config = config
        self._client = client

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def config(self) -> ProviderConfig:
        return self._config

    def _resolve_model(self, model: str | None) -> str:
        return (model or self._config.model_name).strip()

    def _get_client(self) -> Any:
        if self._client is None:
            timeout_ms = max(1000, int(self._config.timeout_seconds * 1000))
            self._client = genai.Client(
                api_key=self._config.api_key,
                http_options=types.HttpOptions(
                    timeout=timeout_ms,
                    retry_options=types.HttpRetryOptions(
                        attempts=self._config.retry_attempts,
                        initial_delay=self._config.retry_initial_delay,
                        max_delay=self._config.retry_max_delay,
                    ),
                ),
            )
        return self._client

    def _translate_error(self, error: Exception) -> LLMError:
        """Translate Gemini SDK / HTTP / Pydantic exceptions into unified LLMError types."""
        if isinstance(error, LLMError):
            return error

        if isinstance(error, ValidationError):
            return LLMValidationError(str(error))

        name = type(error).__name__.lower()
        msg = str(error).lower()
        status_code = getattr(error, "code", None) or getattr(error, "status_code", None)

        if (
            isinstance(error, TimeoutError)
            or "timeout" in name
            or "timed out" in msg
            or "deadline_exceeded" in msg
            or status_code in {408, 504}
        ):
            return LLMTimeoutError(str(error))

        if (
            status_code == 429
            or "429" in msg
            or "resource_exhausted" in msg
            or "rate limit" in msg
            or "quota" in msg
        ):
            return LLMRateLimitError(str(error))

        if (
            status_code in {401, 403}
            or "401" in msg
            or "403" in msg
            or "unauthenticated" in msg
            or "permission_denied" in msg
            or "api_key" in msg
            or "api key" in msg
        ):
            return LLMAuthError(str(error))

        if (
            isinstance(error, ConnectionError)
            or "connect" in name
            or "getaddrinfo" in msg
            or "connection" in msg
        ):
            return LLMConnectionError(str(error))

        return LLMError(str(error))

    # ===== Synchronous Operations =====

    def generate(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> str:
        try:
            response = self._get_client().models.generate_content(
                model=self._resolve_model(model),
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )
        except Exception as error:
            raise self._translate_error(error) from error

        if not response.text:
            raise LLMEmptyResponseError("The AI model returned an empty response.")

        return response.text

    def stream(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> Iterator[str]:
        try:
            stream = self._get_client().models.generate_content_stream(
                model=self._resolve_model(model),
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )
            emitted_any = False
            for chunk in stream:
                chunk_text = getattr(chunk, "text", None)
                if chunk_text:
                    emitted_any = True
                    yield chunk_text
        except Exception as error:
            raise self._translate_error(error) from error

        if not emitted_any:
            raise LLMEmptyResponseError(
                "The AI model returned an empty streamed response."
            )

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> T:
        try:
            response = self._get_client().models.generate_content(
                model=self._resolve_model(model),
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                ),
            )
            if not response.text:
                raise LLMEmptyResponseError(
                    f"The AI model returned an empty {response_schema.__name__} response."
                )
            return response_schema.model_validate_json(response.text)
        except Exception as error:
            raise self._translate_error(error) from error

    # ===== Native Asynchronous Operations (google.genai client.aio) =====

    async def generate_async(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> str:
        try:
            response = await self._get_client().aio.models.generate_content(
                model=self._resolve_model(model),
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )
        except Exception as error:
            raise self._translate_error(error) from error

        if not response.text:
            raise LLMEmptyResponseError("The AI model returned an empty response.")

        return response.text

    async def stream_async(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        try:
            stream = await self._get_client().aio.models.generate_content_stream(
                model=self._resolve_model(model),
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )
            emitted_any = False
            async for chunk in stream:
                chunk_text = getattr(chunk, "text", None)
                if chunk_text:
                    emitted_any = True
                    yield chunk_text
        except Exception as error:
            raise self._translate_error(error) from error

        if not emitted_any:
            raise LLMEmptyResponseError(
                "The AI model returned an empty streamed response."
            )

    async def generate_structured_async(
        self,
        prompt: str,
        response_schema: Type[T],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> T:
        try:
            response = await self._get_client().aio.models.generate_content(
                model=self._resolve_model(model),
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json",
                    response_schema=response_schema,
                ),
            )
            if not response.text:
                raise LLMEmptyResponseError(
                    f"The AI model returned an empty {response_schema.__name__} response."
                )
            return response_schema.model_validate_json(response.text)
        except Exception as error:
            raise self._translate_error(error) from error
