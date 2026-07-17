"""
credential_vault.py
====================
Per-device, per-user encrypted credential storage for the Irembo Voice
Assistant.

Why this exists: the assistant used to have one person's Irembo phone
number and password hardcoded directly into the source (both in the
LLM system prompt AND the browser-task builder). That meant:
  - every user of the app shared one person's real account
  - the password was sent to the LLM provider as plaintext on every turn
  - anyone reading the source code had the password
  - nothing could be rotated/revoked without a code change

This module replaces that with: each device stores ITS OWN user's
credentials, encrypted at rest, decrypted into memory only for the
duration of a login. Nothing is ever spoken, printed, or included in the
conversational (LLM-facing) system prompt.

Design
------
- The encryption KEY lives in the OS keychain (macOS Keychain, Windows
  Credential Locker, or Linux Secret Service) via the `keyring` package.
  Only the ciphertext is written to disk, so a copied file alone is
  useless without that specific device/OS-user's keychain.
- If no OS keyring backend is available (e.g. a minimal headless Linux
  box with no Secret Service running), we fall back to a local key file
  with owner-only permissions (0600) and print a one-time warning, since
  that is strictly weaker than the keychain but still far better than a
  hardcoded plaintext password in source.
- Credentials are only ever handed back as a dict held in memory by the
  caller for the lifetime of one login; nothing here caches plaintext
  beyond that.

Install
-------
pip install cryptography keyring --break-system-packages
"""

import os
import json
import stat
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

try:
    import keyring
    _KEYRING_AVAILABLE = True
except Exception:
    _KEYRING_AVAILABLE = False

_SERVICE_NAME   = "irembo-voice-assistant"
_KEYRING_KEYNAME = "vault-encryption-key"

_VAULT_DIR  = Path(os.getenv("IREMBO_VAULT_DIR", str(Path.home() / ".irembo_assistant")))
_VAULT_FILE = _VAULT_DIR / "credentials.enc"
_FALLBACK_KEY_FILE = _VAULT_DIR / ".vault.key"   # only used if no OS keyring backend


class VaultError(Exception):
    pass


def _ensure_vault_dir():
    _VAULT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(_VAULT_DIR, stat.S_IRWXU)   # owner-only: rwx------
    except Exception:
        pass


def _get_or_create_key() -> bytes:
    """
    Returns the Fernet encryption key, preferring the OS keychain. Falls
    back to a local owner-only-permission key file if no keyring backend
    is available on this machine.
    """
    if _KEYRING_AVAILABLE:
        try:
            existing = keyring.get_password(_SERVICE_NAME, _KEYRING_KEYNAME)
            if existing:
                return existing.encode("utf-8")
            new_key = Fernet.generate_key()
            keyring.set_password(_SERVICE_NAME, _KEYRING_KEYNAME, new_key.decode("utf-8"))
            return new_key
        except Exception as e:
            print(f"[Vault] OS keyring unavailable ({e}); falling back to local key file. "
                  f"This is less secure than an OS keychain.")

    _ensure_vault_dir()
    if _FALLBACK_KEY_FILE.exists():
        return _FALLBACK_KEY_FILE.read_bytes()

    new_key = Fernet.generate_key()
    _FALLBACK_KEY_FILE.write_bytes(new_key)
    try:
        os.chmod(_FALLBACK_KEY_FILE, stat.S_IRUSR | stat.S_IWUSR)   # 0600
    except Exception:
        pass
    print(f"[Vault] WARNING: no OS keyring backend found. Encryption key stored at "
          f"{_FALLBACK_KEY_FILE} with owner-only permissions. For stronger protection, "
          f"install/enable an OS keyring (e.g. gnome-keyring / KWallet on Linux).")
    return new_key


def has_credentials() -> bool:
    return _VAULT_FILE.exists()


def save_credentials(phone_number: str, password: str):
    """
    Encrypts {"phone_number": ..., "password": ...} and writes it to disk.
    Called once during setup (see setup_credentials.py), not during a
    normal conversation.
    """
    if not phone_number or not password:
        raise VaultError("Both phone_number and password are required.")

    _ensure_vault_dir()
    key = _get_or_create_key()
    fernet = Fernet(key)

    payload = json.dumps({"phone_number": phone_number.strip(), "password": password}).encode("utf-8")
    ciphertext = fernet.encrypt(payload)

    _VAULT_FILE.write_bytes(ciphertext)
    try:
        os.chmod(_VAULT_FILE, stat.S_IRUSR | stat.S_IWUSR)   # 0600
    except Exception:
        pass


def load_credentials() -> dict | None:
    """
    Decrypts and returns {"phone_number": ..., "password": ...}, or None
    if no credentials have been set up yet on this device.
    Raises VaultError if the stored data can't be decrypted (e.g. the
    OS keychain entry was removed/changed after the ciphertext was written).
    """
    if not _VAULT_FILE.exists():
        return None

    key = _get_or_create_key()
    fernet = Fernet(key)

    ciphertext = _VAULT_FILE.read_bytes()
    try:
        payload = fernet.decrypt(ciphertext)
    except InvalidToken:
        raise VaultError(
            "Stored credentials could not be decrypted (encryption key changed or "
            "missing). Please run setup again to re-enter your Irembo login."
        )

    return json.loads(payload.decode("utf-8"))


def clear_credentials():
    """Deletes the stored credentials from this device (e.g. for 'log out' / 'switch account')."""
    if _VAULT_FILE.exists():
        _VAULT_FILE.unlink()