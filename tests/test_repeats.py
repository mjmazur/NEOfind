"""Repeats: one object found in several searches (``neowise.repeats``),
reviewed once (``neowise.reviewer``) and fitted with every position
(``orbit.orbit_group``)."""
import json
import math

import numpy as np

from neowise import campaign as C
from neowise import orbit
from neowise import repeats
from neowise import reviewer as R

from test_orbit import _synthetic


def _row(i, ra, dec, t, rate=0.25, pa=100.0):
    return {"id": i, "ra": ra, "dec": dec, "t_ref": t, "rate": rate, "pa": pa}


def _along(ra, dec, rate, pa, dt):
    p = math.radians(pa)
    return ra + rate * dt * math.sin(p) / math.cos(math.radians(dec)), dec + rate * dt * math.cos(p)


def test_groups_follow_the_motion_not_the_position_alone():
    a = _row(1, 30.0, 10.0, 55400.0)
    b = _row(2, *_along(30.0, 10.0, 0.25, 100.0, 0.53), 55400.53)  # the next field, 12.7 h on
    c = _row(3, *_along(30.0, 10.0, 0.25, 100.0, 1.6), 55401.6, rate=0.26, pa=101.0)  # a day later
    d = _row(4, 30.0, 10.0, 55400.0, rate=0.25, pa=280.0)  # same place, moving the other way
    e = _row(5, b["ra"], b["dec"] + 0.03, 55400.53)  # 108" off
    f = _row(6, 30.0, 10.0, 55406.0)  # a week on: a new observation, not a repeat
    g = repeats.groups([a, b, c, d, e, f])
    assert g[1] == g[2] == g[3] == 1
    assert g[4] is None and g[5] is None and g[6] is None


def _write_visit(base, name, dets):
    d = base / "data" / f"{name}_s0.6_w3" / "20100719"
    (d / "review" / "blind").mkdir(parents=True)
    (d / "detections.json").write_text(json.dumps({"stats": {"pixel_scale_arcsec": 2.75}, "detections": dets,
                                                   "frames": []}))
    return d


def _det(ra, dec, t, score=12.0, rate=0.25, pa=100.0):
    fr = [{"frame": k, "mjd": t + 0.066 * (k - 2), "ra_deg": ra, "dec_deg": dec, "in_frame": True,
           "covered": True, "used": True} for k in range(5)]
    return {"score": score, "detected": True, "n_frames_used": 5, "ra_deg": ra, "dec_deg": dec, "t_ref_mjd": t,
            "rate_deg_day": rate, "pa_deg": pa, "mag": 10.0, "status": "suspect", "w4_gate": "pass", "frames": fr}


def test_review_shows_an_object_once_and_its_verdict_reaches_every_copy(tmp_path):
    camp = C.Campaign(tmp_path / "camp", C.Settings(hours="0-24", yield_gpu=False, keep_fits=True))
    C.add_fields(camp.db, [(30.0, 10.0, 0.0, 0.0)])
    ra2, dec2 = _along(30.0, 10.0, 0.25, 100.0, 0.53)
    v1 = _write_visit(camp.out, "r030.000+10.000", [_det(30.0, 10.0, 55400.0), _det(31.0, 10.0, 55400.0)])
    v2 = _write_visit(camp.out, "r030.600+10.000", [_det(ra2, dec2, 55400.53, score=20.0)])
    for v in (v1, v2):
        camp.sql("INSERT INTO visits (dir, field_id, status) VALUES (?, 1, 'searching')", (str(v),))
        camp.record(str(v), 60.0)
    rv = R.Reviewer(camp.out)
    todo = rv.candidates("todo")
    assert len(todo) == 2  # the repeat once, and the other object
    rep = next(c for c in todo if c["copies"])
    assert rep["visit_dir"] == str(v2)  # the strongest copy
    assert [x["visit_dir"] for x in rep["copies"]] == [str(v1)]
    assert rv.verdict(rep["id"], "confirmed", "moving in both")["n"] == 2
    for v in (v1, v2):
        assert [x["verdict"] for x in json.loads((v / "review.json").read_text())["verdicts"]] == ["confirmed"]
    assert len(rv.candidates("confirmed")) == 2  # both detections count
    assert len(rv.candidates("todo")) == 1

    # found again the next day: it gets the verdict, and doesn't come back to the queue
    ra3, dec3 = _along(30.0, 10.0, 0.25, 100.0, 1.5)
    v3 = _write_visit(camp.out, "r031.000+10.000", [_det(ra3, dec3, 55401.5)])
    camp.sql("INSERT INTO visits (dir, field_id, status) VALUES (?, 1, 'searching')", (str(v3),))
    camp.record(str(v3), 60.0)
    assert len(rv.candidates("todo")) == 1
    assert len(rv.candidates("confirmed")) == 3

    rv.verdict(rep["id"], None)  # undo: all of them
    assert len(rv.candidates("confirmed")) == 0
    assert len(rv.candidates("todo")) == 2


def _orbit_visit(base, name, obs, exposures, score):
    """A visit whose detection 0 has ``obs`` (from ``_synthetic``) as its
    saved astrometry, frame k being exposure ``exposures[k]``."""
    frames = [{"path": f"{e}-w3-int-1b.fits.gz", "sun2sc": o["obs"]} for e, o in zip(exposures, obs)]
    ast = [{k: o[k] for k in ("mjd", "ra", "dec", "sig", "snr")} | {"frame": i} for i, o in enumerate(obs)]
    d = base / name
    d.mkdir(parents=True)
    det = {"detected": True, "score": score, "astrometry": ast, "orbit": {"n_obs": len(obs), "own": True}}
    (d / "detections.json").write_text(json.dumps({"frames": frames, "detections": [det]}))
    return d


def test_one_orbit_from_every_copy_counting_shared_exposures_once(tmp_path):
    # the main-belt case of test_orbit: 14 exposures over ~1 day, the first
    # visit has 0-8, the second 5-13 (5-8 shared, measured in both)
    mjd = 55300.0 + np.r_[np.arange(7), 9 + np.arange(7)] * 0.066
    th = math.sqrt(orbit.GM) * (mjd - mjd[0])
    observer = np.stack([np.cos(th), np.sin(th), 0 * th], -1)
    a, e, inc = 2.7, 0.1, math.radians(12.0)
    r_p = a * (1 - e)
    v_p = math.sqrt(orbit.GM * (1 + e) / r_p)
    ang = math.radians(80.0)
    r_obj = r_p * np.array([math.cos(ang), math.sin(ang), 0.0])
    v_obj = v_p * np.array([-math.sin(ang) * math.cos(inc), math.cos(ang) * math.cos(inc), math.sin(inc)])
    obs = _synthetic(r_obj, v_obj, mjd, observer)
    exp = [f"0{k:04d}a001" for k in range(14)]
    v1 = _orbit_visit(tmp_path, "v1", obs[:9], exp[:9], 10.0)
    second = [dict(o) for o in obs[5:]]
    for o in second[:4]:
        o["sig"] = 0.5  # the shared ones measured worse here: the first visit's count
        o["ra"] += 5.0 / 3600  # (and these would spoil the fit if they counted)
    v2 = _orbit_visit(tmp_path, "v2", second, exp[5:], 20.0)
    fit = orbit.orbit_group([(v1, 0), (v2, 0)], log=lambda *_: None)
    assert fit["n_obs"] == 14 and fit["group"]["n_exposures"] == 14 and fit["group"]["n_positions"] == 18
    assert abs(fit["arc_h"] - (mjd[-1] - mjd[0]) * 24) < 0.01  # the whole arc, longer than either visit's
    assert fit["chi2_min"] < 3 * fit["dof"]
    for v in (v1, v2):
        d = json.loads((v / "detections.json").read_text())["detections"][0]
        assert d["orbit"]["group"]["members"] == [[str(v1), 0], [str(v2), 0]]
        assert d["orbit_single"] == {"n_obs": 9, "own": True}  # its own fit kept
    # once only: a second joint fit keeps the original single fit
    orbit.orbit_group([(v1, 0), (v2, 0)], log=lambda *_: None)
    assert json.loads((v1 / "detections.json").read_text())["detections"][0]["orbit_single"]["own"]
    assert orbit.group_key(fit) == f"{v1}#0"
    assert orbit.orbit_group([(v1, 0)], log=lambda *_: None) is None  # one alone: its own fit stands
