"""Surface-adapter registry for Telegram and Slack.

Maps a surface name (``"telegram"`` or ``"slack"``) to the concrete
``parse_inbound`` callable that transforms a raw platform webhook payload into
the normalizer-compatible dict expected by ``DefaultEventNormalizer``.

Usage
-----
::

    from surfaces_telegram_slack.adapter_registry import get_adapter

    adapter_fn = get_adapter("telegram")
    normalized_dict = adapter_fn(raw_payload)

The registry is intentionally keyed by the *string* surface name rather than
an enum so that it stays compatible with ``SurfaceType = str`` defined in
``packages/contracts/contracts/models.py``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict

from surfaces_telegram_slack.adapter import (
    ChatSurfaceAdapter,
    SlackAdapter,
    TelegramAdapter,
)

# ---------------------------------------------------------------------------
# Singleton adapter instances (cheap, stateless)
# ---------------------------------------------------------------------------

_TELEGRAM: TelegramAdapter = TelegramAdapter()
_SLACK: SlackAdapter = SlackAdapter()

# ---------------------------------------------------------------------------
# Public registry
# ---------------------------------------------------------------------------

#: Mapping of surface name → inbound parser callable.
ADAPTERS: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "telegram": _TELEGRAM.parse_inbound,
    "slack": _SLACK.parse_inbound,
}

#: Mapping of surface name → full ChatSurfaceAdapter instance.
ADAPTER_INSTANCES: Dict[str, ChatSurfaceAdapter] = {
    "telegram": _TELEGRAM,
    "slack": _SLACK,
}


def get_adapter_instance(name: str) -> ChatSurfaceAdapter:
    """Return the ``ChatSurfaceAdapter`` instance for the given surface *name*."""
    try:
        return ADAPTER_INSTANCES[name]
    except KeyError as exc:
        available = ", ".join(f'"{k}"' for k in sorted(ADAPTER_INSTANCES))
        raise ValueError(
            f"Unknown surface adapter '{name}'. Available adapters: {available}."
        ) from exc


def get_adapter(name: str) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """Return the inbound-parser callable for the given surface *name*.

    Parameters
    ----------
    name:
        Case-sensitive surface identifier, e.g. ``"telegram"`` or ``"slack"``.

    Returns
    -------
    Callable[[Dict], Dict]
        A function that accepts a raw platform payload dict and returns a
        normalizer-compatible dict.

    Raises
    ------
    ValueError
        If *name* is not a registered surface.

    Examples
    --------
    >>> fn = get_adapter("telegram")
    >>> isinstance(fn({}), dict)
    True
    """
    try:
        return ADAPTERS[name]
    except KeyError as exc:
        available = ", ".join(f'"{k}"' for k in sorted(ADAPTERS))
        raise ValueError(
            f"Unknown surface adapter '{name}'. Available adapters: {available}."
        ) from exc
