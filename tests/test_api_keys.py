from app.auth.api_keys import KEY_PREFIX, generate_api_key, hash_api_key


def test_generated_keys_are_long_and_different():
    first, second = generate_api_key(), generate_api_key()
    assert first != second
    assert first.startswith(KEY_PREFIX)
    assert len(first) == len(KEY_PREFIX) + 43


def test_hash_is_repeatable_and_hides_the_key():
    key = generate_api_key()
    assert hash_api_key(key) == hash_api_key(key)
    assert key not in hash_api_key(key)
    assert len(hash_api_key(key)) == 64


def test_different_keys_have_different_hashes():
    assert hash_api_key("ciq_a") != hash_api_key("ciq_b")
