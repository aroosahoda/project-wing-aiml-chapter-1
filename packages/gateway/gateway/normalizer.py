"""Gateway module for normalizing surface events into canonical RequestEnvelope instances.

Owner: A3
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Protocol, Tuple

from contracts.models import RequestEnvelope, SurfaceContext


class DuplicateMessageError(ValueError):
    """Raised when a duplicate message_id is received during idempotent normalization."""

    def __init__(self, message_id: str) -> None:
        self.message_id = message_id
        super().__init__(f"Duplicate message_id '{message_id}' detected.")


class MessageIdempotencyStore:
    """In-memory TTL store tracking processed message_ids to prevent duplicate execution."""

    def __init__(self, default_ttl_seconds: int = 3600) -> None:
        self._default_ttl_seconds = default_ttl_seconds
        self._entries: Dict[str, Tuple[Any, float]] = {}

    def _prune_if_expired(self, message_id: str, now: float) -> bool:
        entry = self._entries.get(message_id)
        if entry is None:
            return False
        _, expiry = entry
        if now > expiry:
            del self._entries[message_id]
            return False
        return True

    def is_duplicate(self, message_id: str) -> bool:
        """Return True if message_id has already been recorded and has not expired."""
        now = datetime.now(timezone.utc).timestamp()
        return self._prune_if_expired(message_id, now)

    def get_cached(self, message_id: str) -> Optional[Any]:
        """Return the cached value for message_id if present and unexpired."""
        now = datetime.now(timezone.utc).timestamp()
        if not self._prune_if_expired(message_id, now):
            return None
        return self._entries[message_id][0]

    def record(self, message_id: str, value: Any = True, ttl_seconds: Optional[int] = None) -> None:
        """Record a processed message_id with optional payload and TTL."""
        ttl = self._default_ttl_seconds if ttl_seconds is None else ttl_seconds
        expiry = datetime.now(timezone.utc).timestamp() + ttl
        self._entries[message_id] = (value, expiry)

    def clear(self) -> None:
        """Clear all recorded message IDs."""
        self._entries.clear()


def _infer_media_type(mime_type: Optional[str], fallback: str = "file") -> str:
    """Infer normalized media category from a MIME type string."""
    if not mime_type:
        return fallback
    lowered = mime_type.lower()
    if lowered.startswith("image/"):
        return "image"
    if lowered.startswith("audio/"):
        return "audio"
    if lowered.startswith("video/"):
        return "video"
    return fallback


def _normalize_generic_attachment(item: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a generic attachment dictionary into a canonical attachment record."""
    mime_type = item.get("mime_type") or item.get("mimetype") or item.get("content_type")
    att_type = item.get("type") or item.get("kind") or _infer_media_type(mime_type)
    normalized: Dict[str, Any] = {"type": str(att_type)}

    for key, aliases in (
        ("file_id", ("file_id", "id")),
        ("url", ("url", "url_private", "permalink", "file_url")),
        ("mime_type", ("mime_type", "mimetype", "content_type")),
        ("filename", ("filename", "file_name", "name", "title")),
        ("size", ("size", "file_size")),
        ("duration", ("duration",)),
        ("caption", ("caption", "alt_text")),
    ):
        for alias in aliases:
            if item.get(alias) is not None:
                normalized[key] = item[alias]
                break
    return normalized


def _extract_telegram_attachments(payload: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
    """Extract normalized media attachments and optional caption from a Telegram Update/Message."""
    msg = payload.get("message", payload)
    if not isinstance(msg, dict):
        return [], ""

    attachments: List[Dict[str, Any]] = []

    photos = msg.get("photo")
    if isinstance(photos, list) and photos:
        best_photo = photos[-1] if isinstance(photos[-1], dict) else None
        if best_photo:
            entry: Dict[str, Any] = {"type": "image", "file_id": best_photo.get("file_id")}
            if best_photo.get("file_size") is not None:
                entry["size"] = best_photo["file_size"]
            if best_photo.get("width") is not None:
                entry["width"] = best_photo["width"]
            if best_photo.get("height") is not None:
                entry["height"] = best_photo["height"]
            attachments.append(entry)

    for field, media_type, subtype in (
        ("voice", "audio", "voice"),
        ("audio", "audio", None),
        ("document", "document", None),
        ("video", "video", None),
        ("video_note", "video", "video_note"),
    ):
        media_obj = msg.get(field)
        if isinstance(media_obj, dict):
            entry = {"type": media_type}
            if subtype:
                entry["subtype"] = subtype
            if media_obj.get("file_id") is not None:
                entry["file_id"] = media_obj["file_id"]
            if media_obj.get("mime_type") is not None:
                entry["mime_type"] = media_obj["mime_type"]
            if media_obj.get("file_name") is not None:
                entry["filename"] = media_obj["file_name"]
            if media_obj.get("file_size") is not None:
                entry["size"] = media_obj["file_size"]
            if media_obj.get("duration") is not None:
                entry["duration"] = media_obj["duration"]
            attachments.append(entry)

    caption = str(msg.get("caption", "") or "")
    return attachments, caption


def _extract_slack_attachments(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract normalized media attachments from a Slack Events API payload."""
    event = payload.get("event", payload)
    if not isinstance(event, dict):
        return []

    attachments: List[Dict[str, Any]] = []

    files = event.get("files")
    if isinstance(files, list):
        for file_item in files:
            if isinstance(file_item, dict):
                attachments.append(_normalize_generic_attachment(file_item))

    slack_atts = event.get("attachments")
    if isinstance(slack_atts, list):
        for att in slack_atts:
            if isinstance(att, dict):
                entry: Dict[str, Any] = {"type": "attachment"}
                if att.get("title") is not None:
                    entry["title"] = att["title"]
                if att.get("text") is not None or att.get("fallback") is not None:
                    entry["text"] = att.get("text") or att.get("fallback")
                url = att.get("title_link") or att.get("from_url") or att.get("image_url")
                if url is not None:
                    entry["url"] = url
                attachments.append(entry)

    return attachments


def _extract_headers_and_org_id(
    raw_input: Any, meta: Dict[str, Any]
) -> Tuple[Dict[str, str], Optional[str]]:
    """Normalize HTTP/surface headers and extract multi-tenant workspace/org key."""
    raw_headers: Dict[str, Any] = {}
    if isinstance(meta.get("headers"), dict):
        raw_headers.update(meta["headers"])
    if isinstance(raw_input, dict) and isinstance(raw_input.get("headers"), dict):
        raw_headers.update(raw_input["headers"])

    normalized_headers = {str(k).lower(): str(v) for k, v in raw_headers.items()}

    org_id: Optional[str] = None
    candidates: List[Any] = [
        meta.get("org_id"),
        meta.get("tenant_id"),
        meta.get("workspace_id"),
        meta.get("team_id"),
        raw_input.get("org_id") if isinstance(raw_input, dict) else None,
        raw_input.get("tenant_id") if isinstance(raw_input, dict) else None,
        raw_input.get("workspace_id") if isinstance(raw_input, dict) else None,
        raw_input.get("team_id") if isinstance(raw_input, dict) else None,
        normalized_headers.get("x-org-id"),
        normalized_headers.get("x-tenant-id"),
        normalized_headers.get("x-workspace-id"),
    ]

    slack_raw = meta.get("slack_raw") or meta.get("raw_event")
    if isinstance(slack_raw, dict):
        candidates.append(slack_raw.get("team_id"))
        if isinstance(slack_raw.get("event"), dict):
            candidates.append(slack_raw["event"].get("team"))

    for cand in candidates:
        if cand is not None and str(cand).strip():
            org_id = str(cand).strip()
            break

    return normalized_headers, org_id


class EventNormalizer(Protocol):
    """Protocol for transforming raw surface inputs into normalized RequestEnvelopes."""

    def normalize(
        self,
        raw_input: Any,
        surface_type: str,
        user_id: str,
        session_id: str | None = None,
        metadata: Dict[str, Any] | None = None,
    ) -> RequestEnvelope:
        """Normalize raw input into a RequestEnvelope."""
        ...


class DefaultEventNormalizer:
    """Gateway normalizer converting surface inputs, media, and metadata into RequestEnvelopes.

    Handles plain text, dictionary payloads, Telegram updates, and Slack events, extracting
    normalized media attachments, multi-tenant workspace keys (`org_id`), headers, and
    deterministic upstream `message_id` values with optional idempotency deduplication.
    """

    def __init__(
        self,
        idempotency_store: Optional[MessageIdempotencyStore] = None,
        deduplicate: bool = False,
    ) -> None:
        self.idempotency_store = idempotency_store or MessageIdempotencyStore()
        self.deduplicate = deduplicate

    def extract_message_id(
        self, raw_input: Any, metadata: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """Extract an upstream message_id from raw_input or metadata if present."""
        meta = metadata or {}

        if isinstance(raw_input, dict) and raw_input.get("message_id") is not None:
            return str(raw_input["message_id"])
        if meta.get("message_id") is not None:
            return str(meta["message_id"])

        tg_raw = meta.get("telegram_raw") or meta.get("raw_update")
        if (
            tg_raw is None
            and isinstance(raw_input, dict)
            and ("update_id" in raw_input or "message" in raw_input)
        ):
            tg_raw = raw_input
        if isinstance(tg_raw, dict):
            tg_msg = tg_raw.get("message")
            if isinstance(tg_msg, dict) and tg_msg.get("message_id") is not None:
                chat_id = (
                    tg_msg.get("chat", {}).get("id")
                    if isinstance(tg_msg.get("chat"), dict)
                    else None
                )
                msg_id = tg_msg["message_id"]
                return f"tg-{chat_id}-{msg_id}" if chat_id is not None else f"tg-{msg_id}"
            if tg_raw.get("update_id") is not None:
                return f"tg-update-{tg_raw['update_id']}"

        sl_raw = meta.get("slack_raw") or meta.get("raw_event")
        if (
            sl_raw is None
            and isinstance(raw_input, dict)
            and ("event_id" in raw_input or "event" in raw_input)
        ):
            sl_raw = raw_input
        if isinstance(sl_raw, dict):
            sl_event = sl_raw.get("event")
            if isinstance(sl_event, dict) and sl_event.get("client_msg_id") is not None:
                return str(sl_event["client_msg_id"])
            if sl_raw.get("event_id") is not None:
                return str(sl_raw["event_id"])
            if isinstance(sl_event, dict) and sl_event.get("ts") is not None:
                channel = sl_event.get("channel", "slack")
                return f"slack-{channel}-{sl_event['ts']}"

        return None

    def is_duplicate_message(self, message_id: str) -> bool:
        """Return True if message_id has already been processed in the idempotency store."""
        return self.idempotency_store.is_duplicate(message_id)

    def mark_message_processed(
        self, message_id: str, value: Any = True, ttl_seconds: Optional[int] = None
    ) -> None:
        """Mark message_id as processed in the idempotency store."""
        self.idempotency_store.record(message_id, value=value, ttl_seconds=ttl_seconds)

    def normalize(
        self,
        raw_input: Any,
        surface_type: str,
        user_id: str,
        session_id: str | None = None,
        metadata: Dict[str, Any] | None = None,
    ) -> RequestEnvelope:
        meta = dict(metadata or {})
        text_content: str = ""

        if isinstance(raw_input, str):
            text_content = raw_input
        elif isinstance(raw_input, dict):
            text_content = str(raw_input.get("text", raw_input.get("message", "")) or "")
            meta.update({k: v for k, v in raw_input.items() if k not in ("text", "message")})
        else:
            text_content = str(raw_input)

        # 1. Extract attachments & captions across generic, Telegram, and Slack payloads
        attachments: List[Dict[str, Any]] = []
        for source_key in ("attachments", "media"):
            items = meta.get(source_key)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        attachments.append(_normalize_generic_attachment(item))

        tg_raw = meta.get("telegram_raw") or meta.get("raw_update")
        if (
            tg_raw is None
            and isinstance(raw_input, dict)
            and (
                "update_id" in raw_input
                or "message" in raw_input
                or any(k in raw_input for k in ("photo", "audio", "voice", "document", "video"))
            )
        ):
            tg_raw = raw_input
        if isinstance(tg_raw, dict):
            tg_atts, tg_caption = _extract_telegram_attachments(tg_raw)
            attachments.extend(tg_atts)
            if not text_content and tg_caption:
                text_content = tg_caption

        sl_raw = meta.get("slack_raw") or meta.get("raw_event")
        if (
            sl_raw is None
            and isinstance(raw_input, dict)
            and ("event_id" in raw_input or "event" in raw_input or "files" in raw_input)
        ):
            sl_raw = raw_input
        if isinstance(sl_raw, dict):
            if sl_raw is raw_input and "event" not in sl_raw:
                # Top-level raw_input['attachments'] was already normalized above; extract Slack files only.
                slack_files = sl_raw.get("files")
                if isinstance(slack_files, list):
                    for file_item in slack_files:
                        if isinstance(file_item, dict):
                            attachments.append(_normalize_generic_attachment(file_item))
            else:
                attachments.extend(_extract_slack_attachments(sl_raw))

        if attachments:
            meta["attachments"] = attachments

        # 2. Extract normalized headers and multi-tenant org_id
        normalized_headers, org_id = _extract_headers_and_org_id(raw_input, meta)
        if normalized_headers:
            meta["headers"] = normalized_headers
        if org_id is not None:
            meta["org_id"] = org_id

        # 3. Resolve deterministic upstream message_id (ADR-008) or generate UUID
        upstream_msg_id = self.extract_message_id(raw_input, meta)
        resolved_message_id = upstream_msg_id or f"msg-{uuid.uuid4().hex[:12]}"

        if self.deduplicate and upstream_msg_id is not None:
            if self.idempotency_store.is_duplicate(resolved_message_id):
                raise DuplicateMessageError(resolved_message_id)
            self.idempotency_store.record(resolved_message_id)

        active_session = session_id or f"sess-{uuid.uuid4().hex[:8]}"
        surface_ctx = SurfaceContext(
            surface_type=surface_type,
            client_id=meta.get("client_id", f"{surface_type}-client"),
            channel_id=meta.get("channel_id"),
            is_interactive=meta.get("is_interactive", True),
            supports_markdown=meta.get("supports_markdown", surface_type != "telegram"),
            urgency_hint=meta.get("urgency_hint"),
            metadata=meta,
        )

        return RequestEnvelope(
            message_id=resolved_message_id,
            session_id=active_session,
            user_id=user_id,
            raw_text=text_content,
            surface_context=surface_ctx,
            metadata=meta,
            timestamp=datetime.now(timezone.utc),
        )
