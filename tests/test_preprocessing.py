import pytest
from sms_spam.preprocessing import normalize_message

def test_lowercases_and_normalizes_whitespace():
    assert normalize_message("  HELLO   There ") == "hello there"

def test_replaces_url():
    result = normalize_message(
        "Visit https://example.com now"
    )

    assert "url" in result
    assert "example.com" not in result

def test_preserves_negation_and_digits():
    result = normalize_message("I do NOT want 2 offers!")
    assert "not" in result
    assert "2" in result

def test_rejects_non_string():
    with pytest.raises(ValueError):
        normalize_message(None)
