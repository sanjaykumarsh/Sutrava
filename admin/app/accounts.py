"""Local user accounts: passwords (Argon2id), sign-in with lockout, and chat-page sessions.

* Passwords are hashed with Argon2id (argon2-cffi defaults). A wrong password counts towards a lockout
  (5 failures -> 15 minutes, rag.login_record), and sign-in attempts are rate limited per address in Redis.
* Unknown usernames still pay for a hash check, so response times don't reveal which accounts exist,
  and every failure returns the same message.
* Chat-page sessions live in Redis under a hash of a random token (the cookie holds the token).
  Each session remembers the user's session_version: changing the password, deactivating the user
  or "sign out everywhere" bumps it, which ends every existing session.
"""
from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from . import cache, db
from .config import settings

_hasher = PasswordHasher()
_DUMMY_HASH = _hasher.hash("not-a-real-password")

MIN_LENGTH = 10
SESSION_HOURS = 12
LOGIN_LIMIT_PER_ADDRESS = 20          # attempts per 10 minutes
GENERIC_FAILURE = "Wrong username or password."
COMMON = {"password", "password1", "password123", "1234567890", "qwertyuiop", "letmein123", "welcome123",
          "iloveyou12", "admin12345", "changeme12"}


class LoginError(Exception):
    pass


@dataclass
class SignedIn:
    user_id: str
    tenant_id: str
    username: str
    principal_key: str
    role: str
    display_name: str | None
    must_change_password: bool
    session_version: int


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def password_problems(password: str, username: str = "") -> list[str]:
    problems = []
    if len(password) < MIN_LENGTH:
        problems.append(f"Use at least {MIN_LENGTH} characters.")
    if username and username.lower() in password.lower():
        problems.append("Don't include the username in the password.")
    if len(set(password)) < 4:
        problems.append("Use more varied characters.")
    if password.lower() in COMMON:
        problems.append("That password is too common.")
    return problems


def temporary_password() -> str:
    """A one-time password an admin hands to a user; they must change it at first sign-in."""
    return "-".join(secrets.token_urlsafe(4) for _ in range(3))


def _rate_limited(address: str) -> bool:
    """Too many FAILED sign-ins from this address in the last 10 minutes?"""
    try:
        return int(cache.r.get(f"rag:login:addr:{address}") or 0) >= LOGIN_LIMIT_PER_ADDRESS
    except Exception:
        return False


def _count_failure(address: str) -> None:
    try:
        key = f"rag:login:addr:{address}"
        if cache.r.incr(key) == 1:
            cache.r.expire(key, 600)
    except Exception:
        pass


def authenticate(username: str, password: str, address: str = "unknown") -> SignedIn:
    """Check a username and password. Raises LoginError with a message safe to show."""
    if _rate_limited(address):
        raise LoginError("Too many sign-in attempts from this address. Wait a few minutes and try again.")
    username = (username or "").strip().lower()
    row = db.one("SELECT * FROM rag.login_lookup(%s)", (username,)) if username else None
    if not row:
        try:
            _hasher.verify(_DUMMY_HASH, password or "x")       # same work as a real check
        except VerificationError:
            pass
        _count_failure(address)
        raise LoginError(GENERIC_FAILURE)
    if row["locked_until"] is not None:
        locked = db.one("SELECT %s > now() AS locked", (row["locked_until"],))["locked"]
        if locked:
            raise LoginError("This account is locked for a few minutes after too many wrong passwords.")
    try:
        _hasher.verify(row["password_hash"], password or "")
        ok = True
    except (VerifyMismatchError, InvalidHashError, VerificationError):
        ok = False
    db.one("SELECT rag.login_record(%s, %s) AS r", (row["user_id"], ok))
    if not ok:
        _count_failure(address)
        raise LoginError(GENERIC_FAILURE)
    if not row["is_active"]:
        raise LoginError("This account is disabled. Ask an administrator.")
    if _hasher.check_needs_rehash(row["password_hash"]):
        db.one("SELECT rag.set_own_password(%s, %s) AS v", (row["user_id"], hash_password(password)))
        row = db.one("SELECT * FROM rag.login_lookup(%s)", (username,))
    return SignedIn(str(row["user_id"]), str(row["tenant_id"]), username, row["principal_key"], row["role"],
                    row["display_name"], row["must_change_password"], row["session_version"])


def still_valid(user_id: str, session_version: int) -> dict | None:
    """The user's current state if the session is still good (active, not signed out everywhere)."""
    state = db.one("SELECT * FROM rag.session_user_state(%s)", (user_id,))
    if not state or not state["is_active"] or state["session_version"] != session_version:
        return None
    return state


def change_own_password(user: SignedIn, current: str, new: str, address: str = "unknown") -> int:
    """Returns the new session_version (all other sessions end)."""
    authenticate(user.username, current, address)             # proves it's really them
    problems = password_problems(new, user.username)
    if problems:
        raise LoginError(" ".join(problems))
    if new == current:
        raise LoginError("Choose a different password from the current one.")
    return db.one("SELECT rag.set_own_password(%s, %s) AS v", (user.user_id, hash_password(new)))["v"]


# --------------------------------------------------------------------------- chat-page sessions (Redis)

def _session_key(token: str) -> str:
    return "rag:session:" + hashlib.sha256(token.encode()).hexdigest()


def create_session(user: SignedIn) -> str:
    token = secrets.token_urlsafe(32)
    cache.r.set(_session_key(token), json.dumps(user.__dict__), ex=SESSION_HOURS * 3600)
    return token


def load_session(token: str | None) -> SignedIn | None:
    if not token:
        return None
    try:
        raw = cache.r.get(_session_key(token))
    except Exception:
        return None
    if not raw:
        return None
    user = SignedIn(**json.loads(raw))
    state = still_valid(user.user_id, user.session_version)
    if not state:
        end_session(token)
        return None
    user.role, user.must_change_password = state["role"], state["must_change_password"]
    return user


def end_session(token: str | None) -> None:
    if token:
        try:
            cache.r.delete(_session_key(token))
        except Exception:
            pass


# --------------------------------------------------------------------------- first admin

def bootstrap_admin() -> str | None:
    """If no platform admin exists yet, create one from ADMIN_USER / ADMIN_PASSWORD (the old shared login).
    Returns the username created, or None."""
    with db.tx(actor="system:bootstrap") as conn:
        if conn.execute("SELECT 1 FROM rag.users WHERE is_platform_admin LIMIT 1").fetchone():
            return None
        username = (settings.admin_user or "admin").strip().lower()
        if not settings.admin_password:
            return None
        tenant = settings.default_tenant_id
        principal = f"user:{username}"
        conn.execute("""INSERT INTO rag.principals (tenant_id, kind, key, display_name) VALUES (%s, 'user', %s, %s)
                        ON CONFLICT (tenant_id, key) DO NOTHING""", (tenant, principal, username))
        conn.execute("""INSERT INTO rag.users (tenant_id, username, display_name, password_hash, role, principal_key,
                                               is_platform_admin)
                        VALUES (%s, %s, %s, %s, 'admin', %s, true) ON CONFLICT (username) DO NOTHING""",
                     (tenant, username, "Administrator", hash_password(settings.admin_password), principal))
    return username
