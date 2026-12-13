"""The thermal inertia pilot: sides of the Sun, pairing, the spread beyond the noise (no network)."""

import math

import numpy as np

from neowise import inertia as IN
from neowise import orbit as O


def test_side_of_the_sun():
    t = 55400.0
    sun = IN._sun_lon(t)
    # on the ecliptic (dec ~ 0 at RA 0/180 only roughly), take points 90 deg either side in longitude at RA ~ lon
    east, west = (sun + 90) % 360, (sun - 90) % 360
    assert IN.side(east, 0.0, t) == 1 and IN.side(west, 0.0, t) == -1


def _dets(n=200, extra=0.0, seed=3):
    rng = np.random.default_rng(seed)
    dets, pos, w4, sizes = [], {}, {}, {}
    t0 = 55300.0
    sun0, sun1 = IN._sun_lon(t0), IN._sun_lon(t0 + 180)
    for i in range(n):
        for k, (t, lon) in enumerate(((t0, (sun0 + 90) % 360), (t0 + 180, (sun1 - 90) % 360))):
            cid = 2 * i + k
            r, a = 2.5 + rng.uniform(-0.2, 0.2), 20.0 + rng.uniform(-3, 3)
            model = float(np.ravel(O.thermal_ratio(r, math.radians(a), 1.0))[0])
            f4 = 0.1
            f3 = f4 * model * math.exp(rng.normal(0, 0.05) + (extra * rng.normal() if k else 0))
            dets.append({"id": cid, "visit_dir": f"v{cid}", "det": 0, "kid": str(i), "r": r, "delta": 2.0,
                         "alpha": a, "t": t, "f3": f3})
            pos[cid] = (lon, 0.0)
            w4[(f"v{cid}", 0)] = (0.05, f4, f4 * 0.05)
            sizes[cid] = 8.0
    return dets, pos, w4, sizes


def test_noise_alone_leaves_no_excess():
    dets, pos, w4, sizes = _dets()
    d = IN.analyse(IN.pairs(dets, pos, w4, sizes))
    assert d["n"] == 200 and abs(d["mean"]) < 4 * d["mean_err"]
    # W3 and W4 errors 5% each: the stated pair noise 0.1, the simulated scatter 0.07: nothing beyond the noise
    assert d["by_size"][0]["excess"] < 0.04


def test_extra_spread_is_found():
    dets, pos, w4, sizes = _dets(extra=0.2)
    d = IN.analyse(IN.pairs(dets, pos, w4, sizes))
    assert d["by_size"][0]["excess"] > 0.1
    assert "beyond the noise" in IN.text(d)


def test_figure(tmp_path):
    dets, pos, w4, sizes = _dets(extra=0.1)
    assert IN.plot(IN.analyse(IN.pairs(dets, pos, w4, sizes)), tmp_path / "i.png").stat().st_size > 0
