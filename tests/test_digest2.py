import math

import numpy as np

from neowise import digest2 as D
from neowise import orbit as O

K = D.K


def _model(tmp_path):
    """One object per bin; the NEO class: the bins with q < 1.3."""
    rows = ["Model,Class,Q,e,i," + ",".join(f"H{h:g}" for h in D.HPART)]
    for kind in ("All", "Unk"):
        for cls in ("SS", "NEO", "N22", "N18", "Int", "MC"):
            for q in D.QPART:
                for e in D.EPART:
                    for i in D.IPART:
                        neo = q <= 1.3
                        v = 1.0 if cls == "SS" or (cls in ("NEO", "N22", "N18", "Int") and neo) else 0.0
                        rows.append(f"{kind},{cls},{q:g},{e:g},{i:g}," + ",".join([f"{v:g}"] * len(D.HPART)))
    p = tmp_path / "m.csv"
    p.write_text("\n".join(rows) + "\n")
    return D.Model(p)


def _equ(v):
    c, s = math.cos(D.EPS), math.sin(D.EPS)
    v = np.asarray(v, float)
    return np.stack([v[..., 0], c * v[..., 1] - s * v[..., 2], s * v[..., 1] + c * v[..., 2]], -1)


def _tracklet(r0_ecl, v0_ecl, n=10, span=1.0):
    """Observations of an object from a circular-orbit Earth over ``span`` days."""
    ts = np.linspace(0, span, n)
    R, _ = O.propagate(_equ(r0_ecl)[None], _equ(v0_ecl)[None], ts)
    obs = []
    for t, r in zip(ts, R[0]):
        th = 2 * math.pi * t / 365.25
        earth = _equ([math.cos(th), math.sin(th), 0.0])
        los = r - earth
        ra = math.degrees(math.atan2(los[1], los[0])) % 360
        dec = math.degrees(math.asin(los[2] / np.linalg.norm(los)))
        obs.append({"mjd": 55300.0 + t, "ra": ra, "dec": dec, "sun_obs": list(earth)})
    return obs


def test_bins_follow_digest2_edges():
    flat, ok = D._bins(np.array([1.25, 1.3, 150.0]), np.array([0.05, 0.1, 0.2]), np.array([1.0, 2.0, 3.0]),
                       np.array([5.0, 30.0, 12.0]))
    iq, ie, ii, ih = np.unravel_index(flat, D.SHAPE)
    assert list(ok) == [True, True, False]  # q beyond 100 AU: outside the model
    assert (iq[0], ie[0], ii[0], ih[0]) == (7, 0, 0, 0)  # q < 1.3 is bin 7; H below 6: the first bin
    assert (iq[1], ie[1], ii[1], ih[1]) == (8, 1, 1, len(D.HPART) - 1)  # edges belong above; H clamped


def test_an_neo_scores_high_and_a_main_belt_asteroid_low(tmp_path):
    m = _model(tmp_path)
    vc = K / math.sqrt(2.7)
    mb = D.trial_orbits(_tracklet([2.7, 0.02, 0.01], [0.0, vc, 0.0]))
    r = np.array([1.08, 0.06, 0.02])
    v = np.array([-0.004, 1.3 * K / math.sqrt(1.08), 0.003])  # close to the Earth, an Apollo
    neo = D.trial_orbits(_tracklet(r, v))
    hs = lambda orb: [np.full(len(orb["q"]), 18.0)]  # noqa: E731
    s_mb, s_neo = D.scores(m, mb, hs(mb))["NEO"]["noid"], D.scores(m, neo, hs(neo))["NEO"]["noid"]
    assert s_neo == 100.0 and s_mb < 50.0, (s_neo, s_mb)
    assert np.all((mb["e"] <= 0.99) & (mb["q"] > 0))  # only bound orbits
    assert mb["d"].min() >= D.MIN_DISTANCE and mb["d"].max() <= D.MAX_DISTANCE


def test_thermal_h_is_brighter_for_a_bigger_flux():
    orb = {"d": np.array([0.5, 1.5]), "r": np.array([1.3, 2.4]), "alpha": np.array([40.0, 20.0])}
    h1, h2 = D.h_thermal(0.01, orb, 0.14), D.h_thermal(0.04, orb, 0.14)
    assert np.allclose(h1 - h2, 5 * math.log10(2), atol=1e-6)  # 4x the flux: twice the diameter
    assert np.all(D.h_thermal(0.01, orb, 0.06) > h1)  # same size, darker: fainter in visible light, larger H


def test_rescoring_the_official_orbits_gives_the_official_score():
    import pytest
    pkg = pytest.importorskip("digest2")
    from digest2.model import find_model_path
    from digest2 import Digest2
    m = D.Model(find_model_path())
    cfg = __import__("pathlib").Path(pkg.__file__).parent / "data" / "MPC.config"
    vc = K / math.sqrt(2.7)
    for r0, v0 in (([2.7, 0.02, 0.01], [0.0, vc, 0.0]),
                   ([1.08, 0.06, 0.02], [-0.004, 1.3 * K / math.sqrt(1.08), 0.003])):
        obs = _tracklet(r0, v0)
        for o in obs:
            o["sun_earth"] = np.asarray(o["sun_obs"])  # the observer is the Earth here
        with Digest2(config_path=str(cfg), obscodes_path=_obscodes(), repeatable=True) as eng:
            orb, noid, raw = D.official_orbits(eng, obs, 19.0)
        mine = D.scores(m, orb, [orb["H"]])
        assert mine["NEO"]["noid"] == noid["NEO"] and mine["MC"]["noid"] == noid["MC"], (mine, noid)
        assert np.all(orb["r"] > 0) and np.all((orb["alpha"] >= 0) & (orb["alpha"] <= 180))


def _obscodes():
    """A minimal obscodes file: WISE (C51) has no parallax constants."""
    import tempfile
    p = __import__("pathlib").Path(tempfile.mkdtemp()) / "obscodes"
    p.write_text("Code  Long.   cos      sin    Name\nC51                           WISE\n500   0.0000 0.00000  0.00000  Geocentric\n")
    return str(p)


def test_weighted_auc_and_roc():
    s = np.array([0.9, 0.8, 0.3, 0.7, 0.2, 0.1])
    y = np.array([1, 1, 1, 0, 0, 0], bool)
    w = np.ones(6)
    # pairs (NEO, other) where the NEO scores higher: 0.9 and 0.8 beat all three, 0.3 beats two: 8 of 9
    assert abs(D._wauc(s, y, w) - 8 / 9) < 1e-12


def test_weighted_auc_counts_a_sampled_stratum_up():
    # one NEO at 0.5; negatives: one at 0.9 standing for 9 (sampled 1 in 9), one at 0.1
    s, y = np.array([0.5, 0.9, 0.1]), np.array([1, 0, 0], bool)
    assert D._wauc(s, y, np.ones(3)) == 0.5
    assert abs(D._wauc(s, y, np.array([1.0, 9.0, 1.0])) - 0.1) < 1e-12
    r = D._roc(s, y, np.array([1.0, 9.0, 1.0]))
    assert r[0] == [0.0, 0.0] and r[-1] == [1.0, 1.0] and r[1] == [0.9, 0.0]
    a = D._at(s, y, np.array([1.0, 9.0, 1.0]), 0.5)
    assert a["neo"] == 1 and a["other"] == 1 and abs(a["other_frac"] - 0.9) < 1e-12
    assert D._wauc(np.array([0.5, 0.5]), np.array([1, 0], bool), np.ones(2)) == 0.5  # ties count half
