"""Telegram and Slack surface adapter package."""

from surfaces_telegram_slack.adapter import (
    CallbackCapableAdapter,
    ChatSurfaceAdapter,
    SlackAdapter,
    TelegramAdapter,
)
from surfaces_telegram_slack.adapter_registry import (
    ADAPTER_INSTANCES,
    ADAPTERS,
    get_adapter,
    get_adapter_instance,
)

__all__ = [
    "CallbackCapableAdapter",
    "ChatSurfaceAdapter",
    "SlackAdapter",
    "TelegramAdapter",
    "ADAPTERS",
    "ADAPTER_INSTANCES",
    "get_adapter",
    "get_adapter_instance",
]
