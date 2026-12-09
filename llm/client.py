from typing import Iterator, Type, TypeVar
from google import genai
from google.genai import types
from pydantic import BaseModel

from config import (
    MODEL_NAME,
    REQUEST_TIMEOUT_MS,
    RETRY_ATTEMPTS,
    RETRY_INITIAL_DELAY,
    RETRY_MAX_DELAY,
    get_api_key,
)

T = TypeVar("T", bound=BaseModel)

_client: genai.Client | None = None


def get_client() -> genai.Client:
    """Return a lazily initialized Gemini API client with bounded timeout and retries."""
    global _client
    if _client is None:
        _client = genai.Client(
            api_key=get_api_key(),
            http_options=types.HttpOptions(
                timeout=REQUEST_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(
                    attempts=RETRY_ATTEMPTS,
                    initial_delay=RETRY_INITIAL_DELAY,
                    max_delay=RETRY_MAX_DELAY,
                ),
            ),
        )
    return _client


def ask_ai(prompt: str, temperature: float = 0.3) -> str:
    """Send a prompt to Gemini and return the full text response."""
    response = get_client().models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature),
    )

    if not response.text:
        raise RuntimeError("The AI model returned an empty response.")

    return response.text


def ask_ai_stream(prompt: str, temperature: float = 0.3) -> Iterator[str]:
    """Stream text chunks from Gemini as they are generated."""
    stream = get_client().models.generate_content_stream(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature),
    )

    emitted_any = False
    for chunk in stream:
        chunk_text = getattr(chunk, "text", None)
        if chunk_text:
            emitted_any = True
            yield chunk_text

    if not emitted_any:
        raise RuntimeError("The AI model returned an empty streamed response.")


def generate_structured(
    prompt: str,
    response_schema: Type[T],
    temperature: float = 0.1,
) -> T:
    """Generate a JSON response validated against a Pydantic schema."""
    response = get_client().models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=response_schema,
        ),
    )

    if not response.text:
        raise RuntimeError(
            f"The AI model returned an empty {response_schema.__name__} response."
        )

    return response_schema.model_validate_json(response.text)
