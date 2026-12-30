"""Create a user and print their API key: python -m app.auth.create_user NAME"""

import argparse

from app.core.config import get_settings
from app.storage.user_store import UserStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a user and print their API key.")
    parser.add_argument("name")
    name = parser.parse_args().name.strip()
    if not name:
        parser.error("name must not be blank")

    try:
        key = UserStore(get_settings().users_db_path).create_user(name)
    except ValueError as exc:
        parser.error(str(exc))

    print(f"API key for {name}: {key}")
    print("Save it now: it is not stored and can't be shown again.")


if __name__ == "__main__":
    main()
