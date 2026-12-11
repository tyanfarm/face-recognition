from dataclasses import replace

from app.auth import bearer_key, principal
from app.config import Settings

S = replace(Settings(), api_keys=["secret"])


def test_bearer_key_parsing():
    assert bearer_key("Bearer k") == "k"
    assert bearer_key("bearer k") == "k"
    assert bearer_key("BEARER  k ") == "k"
    assert bearer_key("Bearer ") is None
    assert bearer_key("Bearer") is None
    assert bearer_key("Basic k") is None
    assert bearer_key("Bearer a b") is None
    assert bearer_key(None) is None


def test_valid_and_invalid_key():
    p = principal(S, "secret")
    assert p is not None and p.startswith("key:") and len(p) == 12
    assert principal(S, "wrong") is None
    assert principal(S, None) is None
    assert principal(replace(S, api_keys=[]), "secret") is None
