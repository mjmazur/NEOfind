import threading
import time
import urllib.error

import pytest

from neowise import query


class FakeIrsa:
    """Answers at most ``capacity`` requests at once; refuses (503) the rest at once."""

    def __init__(self, capacity, work=0.01):
        self.capacity, self.work = capacity, work
        self.lock = threading.Lock()
        self.now = self.peak = self.ok = self.refused = 0

    def urlopen(self, req, timeout=None):
        with self.lock:
            if self.now >= self.capacity:
                self.refused += 1
                raise urllib.error.HTTPError(req.full_url, 503, "Service Temporarily Unavailable", {}, None)
            self.now += 1
            self.peak = max(self.peak, self.now)
        server = self

        class Resp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                with server.lock:
                    server.now -= 1
                    server.ok += 1

            def read(self):
                time.sleep(server.work)
                return b"SIMPLE"
        return Resp()


@pytest.fixture
def fake(monkeypatch):
    srv = FakeIrsa(capacity=3, work=0.04)  # cooldown ~ one request's time, as with IRSA (~1.5 s vs 2 s)
    monkeypatch.setattr(query.urllib.request, "urlopen", srv.urlopen)
    monkeypatch.setattr(query, "IRSA", query.Limiter(start=6.0, lo=1.0, hi=12.0, cooldown=0.05))
    monkeypatch.setattr(query, "BUSY_PAUSE_MAX", 0.02)
    return srv


def test_concurrent_threads_are_capped_and_refusals_cut_the_limit(fake):
    url = "https://irsa.ipac.caltech.edu/ibe/data/x.fits"
    done = []

    def worker():
        for _ in range(10):
            done.append(query.http_get(url))
    ts = [threading.Thread(target=worker) for _ in range(12)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert len(done) == 120 and fake.ok == 120  # every request got through
    st = query.IRSA.snapshot()
    assert st["requests"] == 120 + fake.refused and st["in_flight"] == 0
    assert st["peak"] <= 6  # 12 threads, but never more in flight than the starting limit
    assert fake.refused < 0.25 * st["requests"], fake.refused  # refusals cut the limit, so they stay few


def test_other_servers_bypass_the_limiter(fake):
    query.http_get("https://ssp.imcce.fr/webservices/skybot/x")
    assert query.IRSA.snapshot()["requests"] == 0


def test_gives_up_after_busy_tries(monkeypatch, fake):
    fake.capacity = 0  # refuses everything
    monkeypatch.setattr(query, "BUSY_TRIES", 5)
    with pytest.raises(RuntimeError, match="503"):
        query.http_get("https://irsa.ipac.caltech.edu/ibe/data/x.fits")
    assert fake.refused == 5


def test_a_burst_of_refusals_cuts_the_limit_once():
    lim = query.Limiter(start=10.0, cooldown=10.0)
    for _ in range(5):
        lim.busy()
    assert lim.snapshot()["limit"] == 7.0 and lim.snapshot()["refused"] == 5
    for _ in range(100):
        lim.success()
    assert 7.0 < lim.snapshot()["limit"] <= 12.0
