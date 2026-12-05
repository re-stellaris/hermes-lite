"""Provider factory."""

from __future__ import annotations

from ..config import ProviderConfig
from .base import Provider
from .mock import MockProvider, OfflineProvider
from .openai_compat import OpenAICompatProvider

__all__ = ["Provider", "MockProvider", "OfflineProvider", "OpenAICompatProvider", "build_provider"]


def build_provider(config: ProviderConfig, *, offline: bool = False) -> Provider:
    """Build the provider for this session.

    ``offline`` forces the mock brain; otherwise a missing key also falls back
    to offline so first-run never crashes. The caller reports which one was used.
    """
    if offline:
        return OfflineProvider(model=config.model)
    if not config.has_key:
        return OfflineProvider(model=config.model)
    return OpenAICompatProvider(config)
