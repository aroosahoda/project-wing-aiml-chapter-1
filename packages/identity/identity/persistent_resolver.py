"""Persistent identity resolution module with file locking and YAML persistence.

Owner: A4
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from filelock import FileLock

IdentityKey = Tuple[str, str, Optional[str]]


@dataclass(frozen=True)
class ResolvedIdentity:
    """Resolved canonical user identifier and optional multi-tenant workspace/org key."""

    user_id: str
    org_id: Optional[str] = None


def _norm_org(org_id: Optional[str]) -> Optional[str]:
    if org_id is None:
        return None
    stripped = org_id.strip()
    return stripped if stripped else None


class PersistentIdentityResolver:
    """Persistent identity resolver mapping external accounts to canonical user IDs and org IDs.

    Uses a YAML file to store ``(surface, external_id, org_id) -> canonical_user_id``
    mappings.  All file operations are protected by a cross-platform ``FileLock``
    to avoid TOCTOU races.  The lock is acquired once per public operation so
    that the load-modify-save cycle is atomic.
    """

    def __init__(self, config_path: str | Path = "config/identity_links.yaml") -> None:
        self._config_path = Path(config_path)
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = FileLock(str(self._config_path) + ".lock")

    # ------------------------------------------------------------------
    # Internal helpers — callers MUST hold ``self._lock`` before calling.
    # ------------------------------------------------------------------

    def _load_unlocked(self) -> Dict[IdentityKey, str]:
        """Read and parse the YAML identity file.  Caller must hold the lock."""
        if not self._config_path.exists():
            return {}

        try:
            content = self._config_path.read_text(encoding="utf-8")
        except Exception as e:
            raise ValueError(f"Malformed identity storage: unable to read file: {e}") from e

        if not content.strip():
            return {}

        try:
            data = yaml.safe_load(content)
        except yaml.YAMLError as e:
            raise ValueError(f"Malformed identity storage: {e}") from e

        if data is None:
            return {}

        if not isinstance(data, dict):
            raise ValueError(
                f"Malformed identity storage: expected dictionary at root, got {type(data).__name__}"
            )

        links = data.get("links")
        if links is None:
            return {}

        if not isinstance(links, list):
            raise ValueError(
                f"Malformed identity storage: 'links' must be a list, got {type(links).__name__}"
            )

        mappings: Dict[IdentityKey, str] = {}
        for item in links:
            if not isinstance(item, dict):
                raise ValueError(
                    f"Malformed identity storage: link entry must be a dictionary, got {type(item).__name__}"
                )
            if (
                "surface" not in item
                or "external_id" not in item
                or "canonical_user_id" not in item
            ):
                raise ValueError(
                    f"Malformed identity storage: link entry missing required fields: {item}"
                )
            surface = str(item["surface"]).lower()
            external_id = str(item["external_id"])
            canonical_user_id = str(item["canonical_user_id"])
            org_id = _norm_org(str(item["org_id"])) if item.get("org_id") is not None else None
            mappings[(surface, external_id, org_id)] = canonical_user_id

        return mappings

    def _save_unlocked(self, mappings: Dict[IdentityKey, str]) -> None:
        """Serialize and write mappings to the YAML file.  Caller must hold the lock."""
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        links_list: List[Dict[str, str]] = []
        for (surface, external_id, org_id), canonical_user_id in mappings.items():
            entry: Dict[str, str] = {
                "surface": surface,
                "external_id": external_id,
                "canonical_user_id": canonical_user_id,
            }
            if org_id is not None:
                entry["org_id"] = org_id
            links_list.append(entry)
        payload: Dict[str, Any] = {"links": links_list}
        dumped = yaml.safe_dump(payload, sort_keys=False)
        self._config_path.write_text(dumped, encoding="utf-8")

    # ------------------------------------------------------------------
    # Public API — each method acquires the lock exactly once.
    # ------------------------------------------------------------------

    def resolve_identity(
        self, surface: str, external_id: str, org_id: Optional[str] = None
    ) -> ResolvedIdentity:
        """Resolve a surface + external_id (+ optional org_id) into a ResolvedIdentity.

        When ``org_id`` is omitted, looks up an unscoped mapping first and then falls back
        to any persisted mapping for ``(surface, external_id)`` (preserving its ``org_id``).
        When ``org_id`` is supplied, enforces multi-tenant workspace isolation.
        """
        surf = surface.lower()
        norm_org = _norm_org(org_id)

        with self._lock:
            mappings = self._load_unlocked()

            exact_key: IdentityKey = (surf, external_id, norm_org)
            if exact_key in mappings:
                return ResolvedIdentity(user_id=mappings[exact_key], org_id=norm_org)

            if norm_org is None:
                for (m_surf, m_ext, m_org), m_user in mappings.items():
                    if m_surf == surf and m_ext == external_id:
                        return ResolvedIdentity(user_id=m_user, org_id=m_org)
                canonical_id = f"usr-{surf}-{external_id}"
            else:
                canonical_id = f"usr-{surf}-{norm_org}-{external_id}"

            mappings[exact_key] = canonical_id
            self._save_unlocked(mappings)
            return ResolvedIdentity(user_id=canonical_id, org_id=norm_org)

    def resolve_user(self, surface: str, external_id: str, org_id: Optional[str] = None) -> str:
        """Resolve a surface + external identifier into a canonical user ID."""
        return self.resolve_identity(
            surface=surface, external_id=external_id, org_id=org_id
        ).user_id

    def link_account(
        self,
        surface: str,
        external_id: str,
        canonical_user_id: str,
        org_id: Optional[str] = None,
    ) -> None:
        """Link an external account (and optional org_id) to a canonical user ID.

        Raises ``ValueError`` if the mapping already exists for a *different*
        canonical user ID, preventing silent identity merges.
        """
        surf = surface.lower()
        norm_org = _norm_org(org_id)
        with self._lock:
            mappings = self._load_unlocked()
            key: IdentityKey = (surf, external_id, norm_org)
            existing = mappings.get(key)
            if existing is not None and existing != canonical_user_id:
                raise ValueError(
                    f"Cannot link: ({surface}, {external_id}) already mapped to '{existing}', "
                    f"refusing to overwrite with '{canonical_user_id}'"
                )
            mappings[key] = canonical_user_id
            self._save_unlocked(mappings)

    def register_mapping(
        self,
        surface: str,
        external_id: str,
        canonical_user_id: str,
        org_id: Optional[str] = None,
    ) -> None:
        """Register a known mapping for testing or seeding."""
        surf = surface.lower()
        norm_org = _norm_org(org_id)
        with self._lock:
            mappings = self._load_unlocked()
            mappings[(surf, external_id, norm_org)] = canonical_user_id
            self._save_unlocked(mappings)
