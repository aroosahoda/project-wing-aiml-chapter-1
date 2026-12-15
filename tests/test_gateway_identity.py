"""Tests for Gateway normalization (media, headers, org_id, message_id idempotency) and multi-tenant identity."""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml
from gateway.normalizer import (
    DefaultEventNormalizer,
    DuplicateMessageError,
    MessageIdempotencyStore,
)
from identity.persistent_resolver import PersistentIdentityResolver
from identity.resolver import InMemoryIdentityResolver
from orchestrator.pipeline import create_pipeline

# ---------------------------------------------------------------------------
# 1. Gateway Normalization: Media Attachments & Metadata
# ---------------------------------------------------------------------------


def test_normalizer_parses_generic_attachments_and_headers() -> None:
    normalizer = DefaultEventNormalizer()
    envelope = normalizer.normalize(
        raw_input={
            "text": "Review this diagram",
            "message_id": "api-msg-100",
            "headers": {"X-Org-Id": "org-acme", "User-Agent": "wing-cli/1.0"},
            "attachments": [
                {
                    "type": "image",
                    "url": "https://cdn.example.com/arch.png",
                    "mime_type": "image/png",
                    "file_name": "arch.png",
                    "file_size": 20480,
                }
            ],
        },
        surface_type="api",
        user_id="usr-1",
    )

    assert envelope.message_id == "api-msg-100"
    assert envelope.metadata["org_id"] == "org-acme"
    assert envelope.surface_context.metadata["org_id"] == "org-acme"
    assert envelope.metadata["headers"] == {
        "x-org-id": "org-acme",
        "user-agent": "wing-cli/1.0",
    }
    attachments = envelope.metadata["attachments"]
    assert len(attachments) == 1
    assert attachments[0]["type"] == "image"
    assert attachments[0]["url"] == "https://cdn.example.com/arch.png"
    assert attachments[0]["filename"] == "arch.png"
    assert attachments[0]["size"] == 20480


def test_normalizer_parses_telegram_media_and_caption() -> None:
    normalizer = DefaultEventNormalizer()
    tg_update = {
        "update_id": 777001,
        "message": {
            "message_id": 55,
            "chat": {"id": 98765, "type": "private"},
            "from": {"id": 4242},
            "caption": "Check this screenshot and voice note",
            "photo": [
                {"file_id": "small_id", "width": 90, "height": 90, "file_size": 1000},
                {"file_id": "large_id", "width": 1280, "height": 720, "file_size": 45000},
            ],
            "voice": {"file_id": "voice_id", "mime_type": "audio/ogg", "duration": 12},
            "document": {
                "file_id": "doc_id",
                "file_name": "report.pdf",
                "mime_type": "application/pdf",
                "file_size": 102400,
            },
        },
    }

    envelope = normalizer.normalize(
        raw_input="",
        surface_type="telegram",
        user_id="usr-tg-4242",
        metadata={"telegram_raw": tg_update},
    )

    assert envelope.raw_text == "Check this screenshot and voice note"
    assert envelope.message_id == "tg-98765-55"
    attachments = envelope.metadata["attachments"]
    assert len(attachments) == 3
    assert attachments[0] == {
        "type": "image",
        "file_id": "large_id",
        "size": 45000,
        "width": 1280,
        "height": 720,
    }
    assert attachments[1] == {
        "type": "audio",
        "subtype": "voice",
        "file_id": "voice_id",
        "mime_type": "audio/ogg",
        "duration": 12,
    }
    assert attachments[2] == {
        "type": "document",
        "file_id": "doc_id",
        "mime_type": "application/pdf",
        "filename": "report.pdf",
        "size": 102400,
    }


def test_normalizer_parses_slack_files_and_workspace_team() -> None:
    normalizer = DefaultEventNormalizer()
    slack_payload = {
        "event_id": "Ev998877",
        "team_id": "T_WORKSPACE_1",
        "event": {
            "user": "U123",
            "channel": "C456",
            "text": "Uploaded log file",
            "client_msg_id": "slack-client-99",
            "files": [
                {
                    "id": "F111",
                    "name": "app.log",
                    "mimetype": "text/plain",
                    "url_private": "https://files.slack.com/files-pri/T1/app.log",
                    "size": 4096,
                }
            ],
            "attachments": [
                {
                    "title": "Build #42",
                    "text": "Passed",
                    "title_link": "https://ci.example.com/42",
                }
            ],
        },
    }

    envelope = normalizer.normalize(
        raw_input="Uploaded log file",
        surface_type="slack",
        user_id="usr-slack-u123",
        metadata={"slack_raw": slack_payload},
    )

    assert envelope.message_id == "slack-client-99"
    assert envelope.metadata["org_id"] == "T_WORKSPACE_1"
    attachments = envelope.metadata["attachments"]
    assert len(attachments) == 2
    assert attachments[0]["filename"] == "app.log"
    assert attachments[0]["file_id"] == "F111"
    assert attachments[1]["title"] == "Build #42"
    assert attachments[1]["url"] == "https://ci.example.com/42"


# ---------------------------------------------------------------------------
# 2. Message ID Idempotency Store & Normalizer Deduplication
# ---------------------------------------------------------------------------


def test_message_idempotency_store_ttl_and_deduplication() -> None:
    store = MessageIdempotencyStore(default_ttl_seconds=60)
    assert store.is_duplicate("m-1") is False

    store.record("m-1", value={"ok": True})
    assert store.is_duplicate("m-1") is True
    assert store.get_cached("m-1") == {"ok": True}

    store.record("m-expired", value={"ok": True}, ttl_seconds=-1)
    assert store.is_duplicate("m-expired") is False
    assert store.get_cached("m-expired") is None


def test_normalizer_deduplicate_raises_on_duplicate_message_id() -> None:
    normalizer = DefaultEventNormalizer(deduplicate=True)

    env = normalizer.normalize(
        raw_input={"text": "hello", "message_id": "wh-msg-1"},
        surface_type="telegram",
        user_id="usr-1",
    )
    assert env.message_id == "wh-msg-1"

    with pytest.raises(DuplicateMessageError, match="wh-msg-1"):
        normalizer.normalize(
            raw_input={"text": "hello", "message_id": "wh-msg-1"},
            surface_type="telegram",
            user_id="usr-1",
        )


# ---------------------------------------------------------------------------
# 3. Multi-Tenant Identity Mapping (user_id + org_id)
# ---------------------------------------------------------------------------


def test_in_memory_identity_multi_tenant_isolation() -> None:
    resolver = InMemoryIdentityResolver()
    res_a = resolver.resolve_identity("slack", "U999", org_id="org-alpha")
    res_b = resolver.resolve_identity("slack", "U999", org_id="org-beta")

    assert res_a.org_id == "org-alpha"
    assert res_b.org_id == "org-beta"
    assert res_a.user_id != res_b.user_id


def test_persistent_identity_persists_telegram_id_to_user_and_org(tmp_path: Path) -> None:
    config_file = tmp_path / "identity_links.yaml"
    resolver1 = PersistentIdentityResolver(config_file)
    resolver1.link_account(
        surface="telegram",
        external_id="555001",
        canonical_user_id="usr-alice",
        org_id="org-acme",
    )

    # Verify YAML structure stores org_id cleanly
    raw_yaml = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    assert raw_yaml["links"] == [
        {
            "surface": "telegram",
            "external_id": "555001",
            "canonical_user_id": "usr-alice",
            "org_id": "org-acme",
        }
    ]

    # New instance resolves both user_id and org_id even when org_id is omitted
    resolver2 = PersistentIdentityResolver(config_file)
    resolved = resolver2.resolve_identity("telegram", "555001")
    assert resolved.user_id == "usr-alice"
    assert resolved.org_id == "org-acme"
    assert resolver2.resolve_user("telegram", "555001") == "usr-alice"

    # Multi-tenant isolation: same external_id under another org_id gets a distinct user
    other_org = resolver2.resolve_identity("telegram", "555001", org_id="org-other")
    assert other_org.org_id == "org-other"
    assert other_org.user_id != "usr-alice"


# ---------------------------------------------------------------------------
# 4. End-to-End Pipeline Integration: org_id + Webhook Retry Idempotency
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pipeline_propagates_org_id_and_deduplicates_message_id(tmp_path: Path) -> None:
    config_file = tmp_path / "links.yaml"
    resolver = PersistentIdentityResolver(config_file)
    resolver.link_account(
        surface="telegram",
        external_id="tg-user-88",
        canonical_user_id="usr-bob",
        org_id="org-wing",
    )

    pipeline = create_pipeline()
    pipeline.identity_resolver = resolver

    # Spy on memory_writer to verify downstream call count on webhook retry
    original_write = pipeline.memory_writer.write_interaction
    write_spy = AsyncMock(side_effect=original_write)
    pipeline.memory_writer.write_interaction = write_spy  # type: ignore[method-assign]

    tg_update = {
        "update_id": 9001,
        "message": {
            "message_id": 77,
            "chat": {"id": 3001},
            "from": {"id": "tg-user-88"},
            "text": "Check server logs",
        },
    }

    # First delivery executes full pipeline and resolves org_id from persistent store
    resp1 = await pipeline.process(
        raw_input="Check server logs",
        surface_type="telegram",
        external_user_id="tg-user-88",
        session_id="tg-3001",
        metadata={"telegram_raw": tg_update},
    )
    assert resp1.status == "complete"
    assert resp1.metadata["org_id"] == "org-wing"
    assert resp1.metadata["message_id"] == "tg-3001-77"
    assert resp1.metadata.get("idempotent_replay") is None
    assert write_spy.call_count == 1

    # Webhook retry with identical message_id returns cached response without re-running pipeline
    resp2 = await pipeline.process(
        raw_input="Check server logs",
        surface_type="telegram",
        external_user_id="tg-user-88",
        session_id="tg-3001",
        metadata={"telegram_raw": tg_update},
    )
    assert resp2.reply_text == resp1.reply_text
    assert resp2.metadata["org_id"] == "org-wing"
    assert resp2.metadata["idempotent_replay"] is True
    assert write_spy.call_count == 1
