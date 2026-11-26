from app.services.preprocessing import clean_text, content_hash


def test_keeps_negation_error_codes_and_numbers():
    t = clean_text("Payment did NOT go through, error E-503 on v5.2.1, charged Rs 1299")
    for token in ["NOT", "E-503", "5.2.1", "1299"]:
        assert token in t


def test_whitespace_and_control_chars():
    assert clean_text("a\t\tb\n\nc\x07d") == "a b c d"


def test_pii_redaction():
    t = clean_text("mail me at john.doe@example.com or call +91 98765 43210")
    assert "<EMAIL>" in t and "<PHONE>" in t and "example.com" not in t


def test_hash_is_case_insensitive_and_stable():
    assert content_hash("Hello") == content_hash("hello") != content_hash("hello!")
