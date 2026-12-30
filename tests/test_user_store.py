import pytest

from app.storage.user_store import UserStore


@pytest.fixture
def path(tmp_path) -> str:
    return str(tmp_path / "users.db")


@pytest.fixture
def users(path) -> UserStore:
    return UserStore(path)


def test_user_is_found_by_their_own_key(users):
    alice_key = users.create_user("alice")
    bob_key = users.create_user("bob")
    assert users.find_by_key(alice_key).name == "alice"
    assert users.find_by_key(bob_key).name == "bob"


@pytest.mark.parametrize("key", ["", "ciq_wrong", "' OR '1'='1"])
def test_unknown_key_finds_nobody(users, key):
    users.create_user("alice")
    assert users.find_by_key(key) is None


def test_duplicate_name_is_rejected_and_the_first_key_still_works(users):
    key = users.create_user("alice")
    with pytest.raises(ValueError, match="already exists"):
        users.create_user("alice")
    assert users.find_by_key(key).name == "alice"


def test_users_survive_a_restart(users, path):
    key = users.create_user("alice")
    assert UserStore(path).find_by_key(key).name == "alice"


def test_key_is_not_stored_in_the_file(users, path):
    key = users.create_user("alice")
    with open(path, "rb") as file:
        assert key.encode() not in file.read()


def test_access_is_only_for_the_granted_user_and_document(users):
    alice = users.find_by_key(users.create_user("alice"))
    bob = users.find_by_key(users.create_user("bob"))
    users.grant_access(alice.id, "contract-a")
    assert users.can_access(alice.id, "contract-a")
    assert not users.can_access(bob.id, "contract-a")
    assert not users.can_access(alice.id, "contract-b")


def test_two_users_can_share_a_document_and_granting_twice_is_harmless(users):
    alice = users.find_by_key(users.create_user("alice"))
    bob = users.find_by_key(users.create_user("bob"))
    for user in (alice, bob, alice):
        users.grant_access(user.id, "shared")
    assert users.can_access(alice.id, "shared")
    assert users.can_access(bob.id, "shared")


def test_access_for_an_unknown_user_is_rejected(users):
    with pytest.raises(ValueError, match="No user"):
        users.grant_access(999, "contract-a")


def test_user_is_found_by_name(users):
    key = users.create_user("alice")
    assert users.find_by_name("alice") == users.find_by_key(key)
    assert users.find_by_name("bob") is None
