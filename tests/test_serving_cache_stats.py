from queue import Queue
from types import SimpleNamespace

from fastapi.testclient import TestClient

from kev import serve


def test_models_reports_only_tokens_in_resident_prefixes(monkeypatch):
    cache = serve.PrefixCache(size=4, min_tokens=1, max_tokens=10)
    metadata = SimpleNamespace(base="tiny", lora=0)
    server = SimpleNamespace(
        checkpoint=SimpleNamespace(requested="tiny", meta=metadata),
        model=SimpleNamespace(head=SimpleNamespace(temperature=1.0), backend="torch", dtype="float32"),
        release_date="2026-01-01", device="cpu", truncate_states=False,
        prefix_cache=cache, batches=0, batched_requests=0, queue=Queue(),
    )
    monkeypatch.setattr(serve, "server", lambda: server)

    def remember(token, length):
        enc = {"ids": [token] * length, "seg": [0] * length}
        keys, cached, keep = cache.plan([enc])
        cache.make_room(keys, cached, keep)
        cache.store(keys, cached, ["prefix" if keep[0] else None])

    with TestClient(serve.app) as client:
        def occupancy():
            response = client.get("/v1/models")
            assert response.status_code == 200
            cards = [m["prefix_cache"] for m in response.json()["models"]]
            assert len(cards) == 2 and cards[0] == cards[1]
            return cards[0]["cached_tokens"], cards[0]["cached_states"], cards[0]["max_tokens"]

        assert occupancy() == (0, 0, 10)
        remember(1, 5)
        remember(2, 4)
        assert occupancy() == (9, 2, 10)
        remember(3, 3)
        assert occupancy() == (7, 2, 10)
        remember(4, 11)
        assert occupancy() == (7, 2, 10)
        cache.clear()
        assert occupancy() == (0, 0, 10)
