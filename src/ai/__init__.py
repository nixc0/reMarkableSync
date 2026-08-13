"""AI provider package for RemarkableSync.

Exposes :func:`get_provider` as a simple factory and re-exports the
public provider classes so callers can import them directly from ``src.ai``.
"""

import inspect
from typing import Any

from .base_provider import AIProviderError, AIRateLimitError, BaseAIProvider
from .claude_provider import ClaudeProvider
from .github_copilot_provider import GitHubCopilotProvider
from .github_models_provider import GitHubModelsProvider
from .google_provider import GoogleProvider
from .opencode_go_provider import OpenCodeGoProvider
from .openai_provider import OpenAIProvider

_REGISTRY: dict[str, type] = {
    "claude": ClaudeProvider,
    "anthropic": ClaudeProvider,
    "github": GitHubCopilotProvider,  # Use SDK-based provider
    "github_copilot": GitHubCopilotProvider,
    "github_models": GitHubModelsProvider,  # Legacy OpenAI-compatible
    "openai": OpenAIProvider,
    "google": GoogleProvider,
    "gemini": GoogleProvider,
    "opencode-go": OpenCodeGoProvider,
    "opencode_go": OpenCodeGoProvider,
}


def get_provider(provider_name: str, **kwargs: Any) -> BaseAIProvider:
    """Instantiate an AI provider by name.

    Args:
        provider_name: One of ``"claude"``, ``"anthropic"``, ``"github"``,
            ``"github_copilot"``, ``"github_models"``, ``"openai"``,
            ``"google"``, ``"gemini"``, ``"opencode-go"``, or
            ``"opencode_go"``.
        **kwargs: Keyword arguments forwarded to the provider constructor.
            Unknown kwargs are silently dropped so callers can pass a
            superset (e.g. ``endpoint``) without breaking providers that
            do not accept it.

    Returns:
        Configured :class:`BaseAIProvider` instance.

    Raises:
        ValueError: When *provider_name* is not recognised.
    """
    cls = _REGISTRY.get(provider_name.lower())
    if cls is None:
        known = sorted({k for k in _REGISTRY if not k.startswith("_")})
        raise ValueError(f"Unknown AI provider '{provider_name}'. Choose from: {known}")

    # Drop kwargs the constructor does not accept (e.g. ``endpoint`` for
    # providers that do not support a custom base URL).
    try:
        sig = inspect.signature(cls.__init__)
        accepted = {
            name
            for name, param in sig.parameters.items()
            if param.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
                inspect.Parameter.VAR_KEYWORD,
            )
        }
        if inspect.Parameter.VAR_KEYWORD not in {p.kind for p in sig.parameters.values()}:
            kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    except (TypeError, ValueError):
        pass  # If introspection fails, forward kwargs as-is.

    return cls(**kwargs)


__all__ = [
    "AIProviderError",
    "AIRateLimitError",
    "BaseAIProvider",
    "ClaudeProvider",
    "GitHubCopilotProvider",
    "GitHubModelsProvider",
    "GoogleProvider",
    "OpenAIProvider",
    "OpenCodeGoProvider",
    "get_provider",
]
