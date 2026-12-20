"""Print a bcrypt hash for ADMIN_PASSWORD_HASH in .env. The password is read from a prompt,
never from the command line, so it does not land in shell history.

    make hash-password
"""

from __future__ import annotations

import getpass
import secrets

from shipsafe.auth import hash_password


def main() -> int:
    pw = getpass.getpass("Admin password: ")
    again = getpass.getpass("Repeat: ")
    if pw != again:
        print("passwords differ")
        return 1
    if len(pw) < 8:
        print("use at least 8 characters")
        return 1
    print("\nAdd these lines to .env:")
    # Single quotes matter: Docker Compose would read the $ signs in the hash as variables.
    print(f"ADMIN_PASSWORD_HASH='{hash_password(pw).decode()}'")
    print(f"JWT_SECRET={secrets.token_urlsafe(48)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
