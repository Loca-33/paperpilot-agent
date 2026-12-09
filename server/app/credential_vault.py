"""Store each browser's local DeepSeek configuration outside the research database."""

import base64
import hashlib
import hmac
import json
import os
import re
import tempfile
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


class CredentialStorageError(RuntimeError):
    """The saved configuration could not be read or changed."""


class CredentialVault:
    def __init__(self, data_dir: Path):
        self.directory = data_dir / ".credentials"

    def _path(self, token: str) -> Path:
        return self.directory / (hashlib.sha256(token.encode("ascii")).hexdigest() + ".fernet")

    @staticmethod
    def _cipher(token: str) -> Fernet:
        # The cookie token stays in the browser. The file name and the session
        # fingerprint in SQLite cannot unlock the credential file.
        key = hmac.digest(token.encode("ascii"), b"paperpilot:browser-credential:v1", "sha256")
        return Fernet(base64.urlsafe_b64encode(key))

    def load(self, token: str | None) -> tuple[str, str] | None:
        if not token or not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            return None
        try:
            sealed = self._path(token).read_bytes()
        except FileNotFoundError:
            return None
        except OSError:
            raise CredentialStorageError from None

        try:
            data = json.loads(self._cipher(token).decrypt(sealed))
            api_key, model = data["api_key"], data["model"]
            if not isinstance(api_key, str) or not api_key or not isinstance(model, str):
                raise ValueError
            return api_key, model
        except (InvalidToken, ValueError, TypeError, KeyError):
            raise CredentialStorageError from None

    def save(self, token: str, api_key: str, model: str) -> None:
        sealed = self._cipher(token).encrypt(json.dumps({"api_key": api_key, "model": model}).encode())
        temporary = None
        try:
            self.directory.mkdir(mode=0o700, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, prefix=".setting-", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(sealed)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(self._path(token))
        except OSError:
            raise CredentialStorageError from None
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def clear(self, token: str) -> None:
        try:
            self._path(token).unlink(missing_ok=True)
        except OSError:
            raise CredentialStorageError from None
