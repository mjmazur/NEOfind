"""How comet-like a detection is (``neowise.cometness``): the apparent
orbit's Bayes factor tells a retrograde object from a main-belt asteroid
on a one-day arc, and an extended track on a comet's predicted path is
counted as the comet dropped by the extended-source cut."""
import json
import math

import numpy as np

from neowise import cometness as CM
from neowise import orbit

from test_orbit import _synthetic


def _priors():
    rng = np.random.default_rng(3)
    n = 3000
    a = rng.uniform(2.2, 3.2, n)
    e = rng.uniform(0, 0.25, n)
    ast = CM.QEIPrior(a * (1 - e), e, rng.uniform(0, 20, n))
    com = CM.QEIPrior(rng.uniform(1, 4, n), rng.uniform(0.3, 0.99, n), np.degrees(np.arccos(rng.uniform(-1, 1, n))))
    return ast, com


def _lbf(inc_deg, r=2.5, seed=0):
    mjd = 55300.0 + np.r_[np.arange(7), 9 + np.arange(7)] * 0.066
    th = math.sqrt(orbit.GM) * (mjd - mjd[0])
    c, sn = math.cos(orbit.EPS), math.sin(orbit.EPS)
    to_eq = np.array([[1, 0, 0], [0, c, -sn], [0, sn, c]])  # the geometry is set in ecliptic coordinates
    observer = np.stack([np.cos(th), np.sin(th), 0 * th], -1) @ to_eq.T
    inc, ang = math.radians(inc_deg), math.radians(80.0)
    v = math.sqrt(orbit.GM / r)
    r_obj = r * np.array([math.cos(ang), math.sin(ang), 0.0]) @ to_eq.T
    v_obj = v * np.array([-math.sin(ang) * math.cos(inc), math.cos(ang) * math.cos(inc), math.sin(inc)]) @ to_eq.T
    rg = orbit.ranging(_synthetic(r_obj, v_obj, mjd, observer, seed=seed), n_rho=80, n_rhod=41)
    return CM.orbit_log_odds(rg, *_priors())


def test_a_retrograde_mover_looks_more_like_a_comet_than_a_main_belt_one():
    mb, retro = _lbf(8.0), _lbf(150.0)
    assert mb < 0 and retro > 0 and retro - mb > 1


def test_an_extended_track_on_a_comets_path_is_the_comet_dropped(tmp_path):
    v = tmp_path / "data" / "r1_s0.6_w3" / "20100301"
    v.mkdir(parents=True)
    frames = [{"mjd": 55256.0 + 0.066 * k, "ra_deg": 30.0 + 0.002 * k, "dec_deg": 5.0, "in_frame": True}
              for k in range(6)]
    known = {"asteroids": [{"id": "C/2010 X1", "name": "C/2010 X1", "class": "Comet", "rate_deg_day": 0.0303,
                            "err_arcsec": 5.0, "frames": frames},
                           {"id": "1", "name": "Ceres", "class": "MB>Outer", "rate_deg_day": 0.2, "err_arcsec": 0.1,
                            "frames": [{**f, "ra_deg": 40.0} for f in frames]}]}
    (v / "known.json").write_text(json.dumps(known))
    ext = [{"ra_deg": 30.0 + 0.002 * 2.5 + 10 / 3600, "dec_deg": 5.0, "t_ref_mjd": 55256.0 + 0.066 * 2.5,
            "rate_deg_day": 0.03, "score": 12.0, "extendedness": 3.1},
           {"ra_deg": 50.0, "dec_deg": -3.0, "t_ref_mjd": 55256.1, "rate_deg_day": 0.1, "score": 9.0,
            "extendedness": 2.6}]
    (v / "detections.json").write_text(json.dumps({"detections": [], "extended": ext}))
    r = CM.extended(tmp_path, log=lambda *a: None)
    assert r["comets_on_visits"] == 1 and r["comets_dropped_as_extended"] == 1
    assert r["dropped"][0]["comet"] == "C/2010 X1" and r["unmatched_tracks"] == 1
    assert r["unmatched_top"][0]["ra_deg"] == 50.0


def test_classes_combine_with_their_base_rates():
    rates = {"asteroid": 0.9, "neo": 0.05, "distant": 0.03, "comet": 0.02}
    c = CM.classify({k: 0.0 for k in rates}, rates)  # the motion says nothing: the base rates
    assert abs(c["comet_lbf"]) < 1e-12 and abs(c["p"]["comet"] - 0.02) < 1e-12 and c["class"] == "asteroid"
    c = CM.classify({"asteroid": -3.0, "neo": 0.0, "distant": -3.0, "comet": -2.0}, rates)
    assert c["class"] == "neo" and c["comet_lbf"] < 0  # unusual motion an NEO explains isn't a comet's


def test_a_near_earth_mover_is_an_neo_not_a_comet():
    rng = np.random.default_rng(4)
    n = 3000
    pri = dict(zip(("asteroid", "comet"), _priors()))
    pri["neo"] = CM.QEIPrior(rng.uniform(0.8, 1.3, n), rng.uniform(0, 0.6, n), rng.uniform(0, 30, n))
    pri["distant"] = CM.QEIPrior(rng.uniform(6, 30, n), rng.uniform(0, 0.5, n), rng.uniform(0, 30, n))
    mjd = 55300.0 + np.r_[np.arange(7), 9 + np.arange(7)] * 0.066
    th = math.sqrt(orbit.GM) * (mjd - mjd[0])
    c, sn = math.cos(orbit.EPS), math.sin(orbit.EPS)
    to_eq = np.array([[1, 0, 0], [0, c, -sn], [0, sn, c]])
    observer = np.stack([np.cos(th), np.sin(th), 0 * th], -1) @ to_eq.T
    r, inc, ang = 1.15, math.radians(10.0), math.radians(40.0)
    v = math.sqrt(orbit.GM / r)
    r_obj = r * np.array([math.cos(ang), math.sin(ang), 0.0]) @ to_eq.T
    v_obj = v * np.array([-math.sin(ang) * math.cos(inc), math.cos(ang) * math.cos(inc), math.sin(inc)]) @ to_eq.T
    rg = orbit.ranging(_synthetic(r_obj, v_obj, mjd, observer), n_rho=80, n_rhod=41)
    ev = CM.class_evidence(rg, pri)
    res = CM.classify(ev, {k: 0.25 for k in pri})
    assert res["class"] == "neo" and res["comet_lbf"] < 0
