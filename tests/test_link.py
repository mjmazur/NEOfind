"""Linking tracklets months apart (``neowise.link``): the Kepler step,
and a synthetic asteroid seen twice 170 days apart linked, a different
one not."""
import math

import numpy as np

from neowise import link as L
from neowise import orbit as O


def test_kepler_matches_the_integrator():
    r0 = np.array([[2.5, 0.3, 0.1], [1.1, -0.4, 0.05]])
    v0 = np.array([[-0.002, 0.011, 0.001], [0.004, 0.016, 0.0005]])
    dts = np.array([-30.0, 0.5, 170.0])
    R1, V1 = L.kepler(r0, v0, dts)
    R2, V2 = O.propagate(r0, v0, dts, step=0.05)
    assert np.abs(R1 - R2).max() < 1e-9 and np.abs(V1 - V2).max() < 1e-11


def _earth(t):
    """A circular Earth (AU, equatorial-ish plane is fine for the test)."""
    w = 2 * math.pi / 365.25
    return np.array([math.cos(w * t), math.sin(w * t), 0.0])


def _tracklet(r0, v0, t_start, n=10, sig=0.5):
    """Positions of the asteroid (state r0, v0 at t=0) over ~1 day from t_start."""
    ts = t_start + np.linspace(0, 1.0, n)
    obs = []
    R, V = L.kepler(r0[None], v0[None], ts)
    for k, t in enumerate(ts):
        o = _earth(t)
        d = R[0, k] - o
        d = d - V[0, k] * np.linalg.norm(d) / L.C_AU_DAY
        u = d / np.linalg.norm(d)
        obs.append({"mjd": 55300.0 + t - L.TDB_UTC, "ra": math.degrees(math.atan2(u[1], u[0])) % 360,
                    "dec": math.degrees(math.asin(u[2])), "sig": sig, "obs": list(o), "frame": k})
    tr = {"key": int(t_start), "ids": [int(t_start)], "name": None, "obs": obs}
    tr.update(L._attributable(obs))
    return tr


def _mb(a=2.6, phase=0.6, inc=0.08):
    r = np.array([a * math.cos(phase), a * math.sin(phase), 0.0])
    v = math.sqrt(L.GM / a) * np.array([-math.sin(phase), math.cos(phase) * math.cos(inc), math.cos(phase) * math.sin(inc)])
    return r, v


def test_a_synthetic_asteroid_is_linked_and_another_is_not():
    r0, v0 = _mb()
    A = _tracklet(r0, v0, 0.0)
    B = _tracklet(r0, v0, 170.0)
    r1, v1 = _mb(a=2.9, phase=0.62, inc=0.05)
    C = _tracklet(r1, v1, 168.0)
    cl = L.cloud(A)
    found = {m: (rs, vs) for m, rs, vs, mis in L.candidates(A, cl, [B, C])}
    assert 0 in found
    f = L.fit_link([A, B], *found[0], cl["t0"])
    assert f["chi2_dof"] < 2 and abs(f["elements"]["a"] - 2.6) < 0.05
    if 1 in found:  # a chance candidate must fail the joint fit
        assert L.fit_link([A, C], *found[1], cl["t0"])["chi2_dof"] > L.CHI2_MAX


def test_a_faint_detection_uses_its_track_positions():
    meta = [{"path": f"f{k}", "sun2sc": [1.0, 0.0, 0.0]} for k in range(6)]
    fr = [{"frame": k, "mjd": 55300 + 0.13 * k, "ra_deg": 10 + 0.01 * k, "dec_deg": 5.0, "used": k != 4,
           "in_frame": True} for k in range(6)]
    d = {"astrometry": [{"frame": 1, "mjd": 55300.13, "ra": 10.01, "dec": 5.0, "sig": 0.6, "snr": 5}], "frames": fr}
    obs = L._positions(d, meta)
    assert sorted(o["frame"] for o in obs) == [0, 1, 2, 3, 5]
    assert [o["sig"] for o in obs if o["frame"] == 1] == [0.6] and all(o["track"] for o in obs if o["frame"] != 1)
    d["astrometry"] = [{**d["astrometry"][0], "frame": k} for k in range(4)]
    assert len(L._positions(d, meta)) == 4  # enough centroids: the track is not used


def _raw(lnD, colour=None):
    return {"lnD": lnD, "lnD_err": 0.05, "colour": colour, "colour_err": None if colour is None else 0.05}


def test_the_brightness_test():
    cal = {"size_sig": 0.15, "colour_off": 0.1, "colour_sig": 0.1}
    assert L.brightness_z([_raw(1.0), _raw(1.1)], cal)["ok"]
    z = L.brightness_z([_raw(1.0), _raw(1.0 + math.log(3))], cal)  # three times the size
    assert not z["ok"] and z["z_size"] > 3 and z["z_colour"] is None
    z = L.brightness_z([_raw(1.0, 0.15), _raw(1.05, 0.9)], cal)  # the colour says another distance
    assert not z["ok"] and z["z_size"] < 1 and z["z_colour"] > 3
    assert L.brightness_z([], cal) == {"z_size": None, "z_colour": None, "colour_tested": True, "ok": True}
    z = L.brightness_z([_raw(1.0, 0.15), _raw(1.05, 0.9)], cal, dt=4.0)  # a few days: the colour isn't used
    assert z["ok"] and not z["colour_tested"] and z["z_colour"] > 3
    assert not L.brightness_z([_raw(1.0, 0.15), _raw(1.05, 0.9)], cal, dt=-170.0)["ok"]


def test_the_calibration_recovers_the_scatter():
    rng = np.random.default_rng(1)
    raws = [[_raw(0.0, 0.2 + rng.normal(0, 0.12)), _raw(rng.normal(0, math.sqrt(2) * 0.2))] for _ in range(4000)]
    c = L.calibrate_brightness(raws)
    assert abs(c["size_sig"] - 0.2) < 0.02 and abs(c["colour_off"] - 0.2) < 0.01 and abs(c["colour_sig"] - 0.11) < 0.02


def test_brightness_on_a_synthetic_link():
    """The same asteroid twice: the fitted orbit gives the same diameter
    from fluxes made by NEATM at each epoch's geometry."""
    from neowise import value as V
    r0, v0 = _mb()
    A, B = _tracklet(r0, v0, 0.0), _tracklet(r0, v0, 170.0)
    cl = L.cloud(A)
    m, rs, vs, _ = L.candidates(A, cl, [B])[0]
    f = L.fit_link([A, B], rs, vs, cl["t0"])
    for tr, (r, dl, al) in zip((A, B), L.geometry([A, B], f)):
        f3 = 1e-3 * (5.0 / V.diameter_km(1e-3, r, dl, al)) ** 2  # a 5 km asteroid
        tr["phot"] = {"f3": f3, "e3": 0.05 * f3, "f4": None, "e4": None}
    raw = L.brightness_raw([A, B], f)
    assert abs(raw[0]["lnD"] - math.log(5.0)) < 1e-3 and abs(raw[1]["lnD"] - math.log(5.0)) < 1e-3
    assert L.brightness_z(raw)["ok"]


def test_the_validation_summary_text_and_figure(tmp_path):
    rng = np.random.default_rng(2)
    cands = []
    for k in range(60):  # true pairs: one size, colours near the offset
        d0 = rng.normal(0, 0.1)
        cands.append({"a": k, "b": 1000 + k, "dt": 170.0, "chi2_dof": 1.0, "true": True, "rate_mis": 5, "offsets": [1, 1],
                      "track": False, "bright": [_raw(1.0, -0.3 + rng.normal(0, 0.1)), _raw(1.0 + d0, -0.3 + rng.normal(0, 0.1))]})
    for k in range(40):  # false pairs that fit: sizes differ
        cands.append({"a": 2000 + k, "b": 3000 + k, "dt": 160.0, "chi2_dof": 2.0, "true": False, "rate_mis": 50,
                      "offsets": [9, 9], "track": True, "bright": [_raw(1.0), _raw(1.0 + (-1) ** k * 0.8)]})
    meta = {"made": "now", "tracklets": 200, "asteroids": 150, "from_track": 20, "true_pairs": 62, "pairs_tried": 10 ** 5,
            "pairs_by_gap": {"3-10": 10 ** 4, "10-100": 4 * 10 ** 4, "100-250": 5 * 10 ** 4},
            "true_by_gap": {"3-10": 0, "10-100": 0, "100-250": 62}, "missed": [["x", 170.0]], "settings": {}}
    (tmp_path / L.VAL_CANDS).write_text(__import__("json").dumps({"meta": meta, "cands": cands}))
    s = L.summarise(tmp_path, log=lambda *a: None)
    r = s["by_chi2_dof"]["3"]
    assert r["found"] == 60 and r["false"] == 40 and r["found_bright"] >= 58 and r["false_bright"] == 0
    assert abs(s["brightness_cal"]["colour_off"] + 0.3) < 0.03
    assert s["false_rate_by_gap"]["100-250"]["false_per_pair"] == 40 / (5 * 10 ** 4)
    d = L.data(tmp_path)
    assert "100-250 days" in L.text(d) and L.plot(d, tmp_path / "links.png").exists()
