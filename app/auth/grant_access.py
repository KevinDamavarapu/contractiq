"""Let a user query an indexed contract: python -m app.auth.grant_access NAME DOC_ID"""

import argparse

from app.core.config import get_settings
from app.storage.user_store import UserStore
from app.storage.vector_store import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Let a user query an indexed contract.")
    parser.add_argument("name")
    parser.add_argument("doc_id")
    args = parser.parse_args()

    settings = get_settings()
    users = UserStore(settings.users_db_path)
    user = users.find_by_name(args.name)
    if user is None:
        parser.error(f"no user named {args.name!r}")
    if VectorStore(settings).count(args.doc_id) == 0:
        parser.error("no indexed contract has this doc_id")

    users.grant_access(user.id, args.doc_id)
    print(f"{user.name} can now query {args.doc_id}")


if __name__ == "__main__":
    main()
