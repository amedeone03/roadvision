"""Generate an Argon2id password hash for ROADVISION_ADMIN_PASSWORD_HASH.

Usage:

    python -m backend.hash_password
    python -m backend.hash_password --password 'your-password'

The password is never printed. Prefer the interactive prompt so the secret
does not linger in shell history.
"""

from __future__ import annotations

import argparse
import getpass
import sys

from backend.auth import hash_password


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate an Argon2id hash for ROADVISION_ADMIN_PASSWORD_HASH."
    )
    parser.add_argument(
        "--password",
        help="Password value (avoid this when possible; prefer the interactive prompt)",
    )
    args = parser.parse_args(argv)

    if args.password is not None:
        password = args.password
    else:
        password = getpass.getpass("Admin password: ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("error: passwords do not match", file=sys.stderr)
            return 2

    if not password:
        print("error: password must not be empty", file=sys.stderr)
        return 2

    print(hash_password(password))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
