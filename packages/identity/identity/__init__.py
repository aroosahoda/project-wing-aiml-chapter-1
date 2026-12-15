"""Identity package: user mapping."""

from identity.persistent_resolver import PersistentIdentityResolver, ResolvedIdentity
from identity.resolver import (
    IdentityResolver,
    IdentityResolverRegistry,
    InMemoryIdentityResolver,
)

__all__ = [
    "IdentityResolver",
    "IdentityResolverRegistry",
    "InMemoryIdentityResolver",
    "PersistentIdentityResolver",
    "ResolvedIdentity",
]
