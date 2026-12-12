from typing import Callable

from config import get_llm_provider_name, get_provider_settings
from llm.base import LLMProvider, ProviderConfig

ProviderBuilder = Callable[[ProviderConfig], LLMProvider]


def _build_gemini_provider(config: ProviderConfig) -> LLMProvider:
    # Lazy import keeps the Google SDK isolated inside gemini_provider.py
    from llm.gemini_provider import GeminiProvider

    return GeminiProvider(config=config)


_PROVIDER_REGISTRY: dict[str, ProviderBuilder] = {
    "gemini": _build_gemini_provider,
}

_active_provider: LLMProvider | None = None
_cached_providers: dict[str, LLMProvider] = {}


def register_provider(name: str, builder: ProviderBuilder) -> None:
    """Register a new LLM provider builder (e.g., 'openai') without modifying app logic."""
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("Provider name cannot be empty.")
    _PROVIDER_REGISTRY[normalized] = builder


def list_providers() -> list[str]:
    """Return the sorted list of registered LLM provider names."""
    return sorted(_PROVIDER_REGISTRY.keys())


def create_provider(
    provider_name: str | None = None,
    config: ProviderConfig | None = None,
) -> LLMProvider:
    """Instantiate a configured LLMProvider by name (defaults to LLM_PROVIDER in config)."""
    resolved_name = (provider_name or get_llm_provider_name()).strip().lower()
    builder = _PROVIDER_REGISTRY.get(resolved_name)
    if builder is None:
        available = ", ".join(list_providers())
        raise ValueError(
            f"Unsupported LLM provider '{resolved_name}'. "
            f"Available providers: {available}."
        )

    resolved_config = config or ProviderConfig(**get_provider_settings(resolved_name))
    return builder(resolved_config)


def get_provider() -> LLMProvider:
    """Return the lazily initialized active LLMProvider."""
    global _active_provider
    if _active_provider is None:
        _active_provider = create_provider()
    return _active_provider


def get_provider_by_name(provider_name: str) -> LLMProvider:
    """Return a cached LLMProvider for a specific provider name (used by ModelRouter)."""
    normalized = provider_name.strip().lower()
    if _active_provider is not None and _active_provider.provider_name == normalized:
        return _active_provider
    if normalized not in _cached_providers:
        _cached_providers[normalized] = create_provider(normalized)
    return _cached_providers[normalized]


def set_provider(provider: LLMProvider) -> None:
    """Inject a custom or fake LLMProvider as the active provider."""
    global _active_provider
    if not isinstance(provider, LLMProvider):
        raise TypeError("provider must be an instance of LLMProvider.")
    _active_provider = provider


def reset_provider() -> None:
    """Clear cached active and named providers so the next call re-reads configuration."""
    global _active_provider
    _active_provider = None
    _cached_providers.clear()
