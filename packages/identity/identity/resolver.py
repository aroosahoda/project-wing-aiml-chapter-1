"""Identity resolution module.

Owner: A4
"""

from typing import Any, Callable, Dict, Optional, Protocol, Tuple, Union

from identity.persistent_resolver import IdentityKey, PersistentIdentityResolver, ResolvedIdentity


class IdentityResolver(Protocol):
    """Protocol for mapping surface-specific external IDs to internal canonical user IDs."""

    def resolve_user(self, surface: str, external_id: str) -> str:
        """Resolve a surface + external identifier into a canonical user ID."""
        ...


class InMemoryIdentityResolver:
    """In-memory implementation of IdentityResolver with multi-tenant workspace key support."""

    def __init__(
        self,
        initial_mappings: Optional[Dict[Union[Tuple[str, str], IdentityKey], str]] = None,
    ) -> None:
        # Key: (surface, external_id, org_id) -> canonical_user_id
        self._mappings: Dict[IdentityKey, str] = {}
        defaults: Dict[IdentityKey, str] = {
            ("cli", "local-user", None): "usr-dev-001",
            ("telegram", "12345678", None): "usr-dev-001",
            ("slack", "U123456", None): "usr-dev-001",
        }
        if initial_mappings is not None:
            for key, user_id in initial_mappings.items():
                if len(key) == 2:
                    surf, ext = key
                    self._mappings[(surf.lower(), ext, None)] = user_id
                else:
                    surf, ext, org = key
                    norm_org = org.strip() if org and org.strip() else None
                    self._mappings[(surf.lower(), ext, norm_org)] = user_id
        else:
            self._mappings.update(defaults)

    def resolve_identity(
        self, surface: str, external_id: str, org_id: Optional[str] = None
    ) -> ResolvedIdentity:
        """Resolve surface + external_id (+ optional org_id) into a ResolvedIdentity."""
        surf = surface.lower()
        norm_org = org_id.strip() if org_id and org_id.strip() else None
        key: IdentityKey = (surf, external_id, norm_org)

        if key in self._mappings:
            return ResolvedIdentity(user_id=self._mappings[key], org_id=norm_org)

        if norm_org is None:
            for (m_surf, m_ext, m_org), m_user in self._mappings.items():
                if m_surf == surf and m_ext == external_id:
                    return ResolvedIdentity(user_id=m_user, org_id=m_org)
            canonical_id = f"usr-{surf}-{external_id}"
        else:
            canonical_id = f"usr-{surf}-{norm_org}-{external_id}"

        self._mappings[key] = canonical_id
        return ResolvedIdentity(user_id=canonical_id, org_id=norm_org)

    def resolve_user(self, surface: str, external_id: str, org_id: Optional[str] = None) -> str:
        """Resolve a surface + external identifier into a canonical user ID."""
        return self.resolve_identity(
            surface=surface, external_id=external_id, org_id=org_id
        ).user_id

    def register_mapping(
        self,
        surface: str,
        external_id: str,
        canonical_user_id: str,
        org_id: Optional[str] = None,
    ) -> None:
        """Register a known mapping for testing or seeding."""
        norm_org = org_id.strip() if org_id and org_id.strip() else None
        self._mappings[(surface.lower(), external_id, norm_org)] = canonical_user_id


class IdentityResolverRegistry:
    """Registry allowing identity resolver backends to be configured and selected."""

    _registry: Dict[str, Callable[..., IdentityResolver]] = {}

    @classmethod
    def register(cls, name: str, factory: Callable[..., IdentityResolver]) -> None:
        cls._registry[name.lower()] = factory

    @classmethod
    def get(cls, name: str, **kwargs: Any) -> IdentityResolver:
        lowered = name.lower()
        if lowered not in cls._registry:
            raise KeyError(
                f"IdentityResolver '{name}' not found in registry. Registered: {list(cls._registry.keys())}"
            )
        return cls._registry[lowered](**kwargs)

    @classmethod
    def reset(cls) -> None:
        cls._registry.clear()

    @classmethod
    def register_defaults(cls) -> None:
        cls.register("in_memory", lambda **kwargs: InMemoryIdentityResolver(**kwargs))
        cls.register("default", lambda **kwargs: InMemoryIdentityResolver(**kwargs))
        cls.register("unset", lambda **kwargs: InMemoryIdentityResolver(**kwargs))
        cls.register("persistent", lambda **kw: PersistentIdentityResolver(**kw))
