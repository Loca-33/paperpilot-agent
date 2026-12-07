"""Ephemeral BYOK sessions for a loopback-only, single-user workspace."""

import hashlib
import secrets
import time
from dataclasses import dataclass, field
from .config import DEFAULT_MODEL, SESSION_SECONDS


@dataclass
class Session:
    token: str = field(repr=False)
    api_key: str = field(default="", repr=False)
    model: str = DEFAULT_MODEL
    expires_at: float = field(default_factory=lambda: time.monotonic() + SESSION_SECONDS)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.token.encode()).hexdigest()


class Sessions:
    def __init__(self):
        self.values: dict[str, Session] = {}

    def get(self, token: str | None) -> Session | None:
        self.prune()
        return self.values.get(token or "")

    def create(self) -> Session:
        self.prune()
        value = Session(secrets.token_urlsafe(32))
        self.values[value.token] = value
        return value

    def prune(self):
        for token, value in list(self.values.items()):
            if value.expires_at <= time.monotonic():
                value.api_key = ""
                self.values.pop(token, None)

