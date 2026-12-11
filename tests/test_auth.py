from dataclasses import replace

from app.auth import principal
from app.config import Settings

S = replace(Settings(), api_keys=["secret"])
D = replace(Settings(), api_keys=[], demo_mode=True)


def test_valid_and_invalid_key():
    p = principal(S, "secret", None, "h:1")
    assert p is not None and p.startswith("key:") and len(p) == 12
    assert principal(S, "wrong", None, "h:1") is None
    assert principal(S, None, None, "h:1") is None


def test_demo_same_origin_only():
    assert principal(D, None, None, "localhost:8000") == "demo"
    assert principal(D, None, "http://localhost:8000", "localhost:8000") == "demo"
    assert principal(D, None, "http://evil.example", "localhost:8000") is None
    assert principal(replace(D, demo_mode=False), None, None, "localhost:8000") is None


def test_key_still_works_in_demo_mode():
    d = replace(D, api_keys=["secret"])
    assert principal(d, "secret", "http://evil.example", "h").startswith("key:")
