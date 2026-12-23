"""The @cache loader recomputes anything it cannot verify."""

import dill as pickle
import pytest

from tvboptim.utils import caching


def _compute():
    return "fresh"


@pytest.fixture
def cached(tmp_path, monkeypatch):
    monkeypatch.setattr(caching, "cache_path", str(tmp_path))
    return tmp_path / "result.pkl", caching.cache("result")(_compute)


STORED = {
    "legacy": lambda: "old",
    "stale_version": lambda: {
        "meta": {**caching._cache_meta(_compute), "tvboptim": "0.0.1"},
        "payload": "old",
    },
    "current": lambda: {"meta": caching._cache_meta(_compute), "payload": "old"},
}
EXPECTED = {"legacy": "fresh", "stale_version": "fresh", "current": "old"}


@pytest.mark.parametrize("kind", STORED)
def test_loader_reuses_only_verified_stamps(cached, kind):
    path, fn = cached
    path.write_bytes(pickle.dumps(STORED[kind]()))
    if EXPECTED[kind] == "fresh":
        with pytest.warns(UserWarning):
            assert fn() == "fresh"
        stored = pickle.loads(path.read_bytes())
        assert stored["payload"] == "fresh" and "meta" in stored
    else:
        assert fn() == "old"
