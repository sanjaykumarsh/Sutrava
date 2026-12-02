"""Make a ready-to-use .env from .env.example, with a fresh random value for every password and secret.

Needs only Docker on your computer (run from the repository folder; the same line works in bash and PowerShell):

    docker run --rm -v "${PWD}:/work" -w /work python:3.12-alpine python scripts/make_env.py

Every key ending in _PASSWORD or _SECRET gets a new random value; everything else keeps the example default.
An existing .env is never overwritten unless you add --force. Passwords are never printed.
"""
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINE = re.compile(r"^(?P<key>[A-Z][A-Z0-9_]*)=(?P<value>.*)$")


def random_value(key: str) -> str:
    return secrets.token_urlsafe(48 if key.endswith("_SECRET") else 24)


def make_env(example: str) -> tuple[str, list[str]]:
    """The .env text, and the keys that got a random value."""
    out, filled = [], []
    for line in example.splitlines():
        m = LINE.match(line)
        if m and (m["key"].endswith("_PASSWORD") or m["key"].endswith("_SECRET")):
            out.append(f"{m['key']}={random_value(m['key'])}")
            filled.append(m["key"])
        else:
            out.append(line)
    return "\n".join(out) + "\n", filled


def main(argv: list[str]) -> int:
    root = Path(argv[argv.index("--root") + 1]) if "--root" in argv else ROOT
    example, target = root / ".env.example", root / ".env"
    if target.exists() and "--force" not in argv:
        print(f"{target.name} already exists; nothing changed. Use --force to replace it (its passwords are lost).")
        return 1
    text, filled = make_env(example.read_text(encoding="utf-8"))
    target.write_text(text, encoding="utf-8")
    admin = next((m["value"] for m in map(LINE.match, text.splitlines()) if m and m["key"] == "ADMIN_USER"), "admin")
    print(f"Wrote {target.name} with {len(filled)} random passwords and secrets.")
    print(f"Sign in to the console as '{admin}'; the password is ADMIN_PASSWORD in {target.name}.")
    print("Cloud keys (GEMINI_API_KEY, OPENROUTER_API_KEY) and Langfuse are optional: without them, everything runs locally.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
