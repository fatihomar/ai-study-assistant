from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Iterator, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Base provider-agnostic exception for all LLM failures."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request exceeds its configured timeout."""


class LLMRateLimitError(LLMError):
    """Raised when the provider rejects a request due to rate limiting or quota."""


class LLMAuthError(LLMError):
    """Raised when provider credentials or permissions are invalid or missing."""


class LLMConnectionError(LLMError):
    """Raised when the provider endpoint cannot be reached."""


class LLMEmptyResponseError(LLMError):
    """Raised when the model returns an empty text or stream response."""


class LLMValidationError(LLMError):
    """Raised when a structured response fails Pydantic validation."""


@dataclass(frozen=True)
class ProviderConfig:
    """Provider-agnostic configuration injected into an LLMProvider implementation."""

    model_name: str
    api_key: str
    timeout_seconds: float = 40.0
    retry_attempts: int = 2
    retry_initial_delay: float = 1.0
    retry_max_delay: float = 5.0


class LLMProvider(ABC):
    """Unified sync + async contract that every model provider must implement."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Short lowercase identifier for this provider (e.g., 'gemini', 'openai')."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> str:
        """Generate a complete text response synchronously."""

    @abstractmethod
    def stream(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> Iterator[str]:
        """Yield incremental text chunks synchronously."""

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> T:
        """Generate a Pydantic-validated structured response synchronously."""

    @abstractmethod
    async def generate_async(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> str:
        """Generate a complete text response asynchronously without blocking the event loop."""

    @abstractmethod
    def stream_async(
        self,
        prompt: str,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield incremental text chunks asynchronously."""

    @abstractmethod
    async def generate_structured_async(
        self,
        prompt: str,
        response_schema: Type[T],
        temperature: float = 0.1,
        model: str | None = None,
    ) -> T:
        """Generate a Pydantic-validated structured response asynchronously."""
