from app.params import missing, present, read_bool, read_mode, read_name, read_top_k


def test_read_mode():
    assert read_mode("Enroll") == "enroll" and read_mode("serach") == "search" and read_mode("search") == "search"
    assert read_mode("") is None and read_mode(None) is None and read_mode("  ") is None


def test_read_top_k():
    assert read_top_k("abc") == 5 and read_top_k("50") == 20 and read_top_k("0") == 1
    assert read_top_k(None) == 5 and read_top_k("7") == 7


def test_read_bool():
    assert read_bool("YES") is True and read_bool("1") is True and read_bool("true") is True
    assert read_bool("maybe") is False and read_bool(None) is False


def test_read_name_and_present():
    assert read_name("  ", "u") == "u" and read_name(None, "u") == "u" and read_name(" An ", "u") == "An"
    assert len(read_name("x" * 300, "u")) == 100
    assert present("a") and not present("  ") and not present(None) and not present("")


def test_missing_response():
    r = missing("user_id")
    assert r.status_code == 422 and b'"detail":"missing user_id"' in r.body and b'"INVALID_REQUEST"' in r.body
