"""The figures on what the campaign is worth (``neowise.value``) and the
precovery check of detections near a catalogued prediction."""
import json
import math
import sqlite3

import pytest

from neowise import campaign as C
from neowise import precovery as PR
from neowise import value as V


def test_wise_object_ids():
    assert V._unpack_number("P6729") == "256729"
    assert V._unpack_number("80443") == "80443"
    assert V._unpack_number("a0001") == "360001"
    assert V.mch_key("(P6729)                  2008 AW113") == ("256729", "2008 AW113")
    assert V.mch_key("(80443)                  1999 YO8") == ("80443", "1999 YO8")
    assert V.mch_key("2003 QR43") == (None, "2003 QR43")


def test_near_name():
    assert PR.near_name('2026 AW11 5.6"') == "2026 AW11"
    assert PR.near_name('Anestin 9.4"') == "Anestin"
    assert PR.near_name("") == ""


def test_absolute_magnitude_and_diameter():
    assert V.absolute_mag(20.0, 2.5, 1.5, 0.0) == pytest.approx(20.0 - 5 * math.log10(3.75), abs=1e-9)
    assert V.absolute_mag(20.0, 2.5, 1.5, 20.0) < V.absolute_mag(20.0, 2.5, 1.5, 0.0)  # fainter at phase: brighter H
    d = V.diameter_km(0.05, 2.5, 1.6, 20.0)
    assert 1.0 < d < 100.0
    assert V.diameter_km(0.2, 2.5, 1.6, 20.0) == pytest.approx(2 * d, rel=1e-6)  # D ~ sqrt(flux)
    assert V.diameter_km(0.05, 2.5, 3.2, 20.0) == pytest.approx(2 * d, rel=1e-6)  # D ~ distance
    assert V.diameter_km(0.05, 3.5, 1.6, 20.0) > d  # colder farther out: bigger for the same flux
    assert V.diameter_km(0.0, 2.5, 1.6, 20.0) is None and V.diameter_km(0.05, None, 1.6, 20.0) is None


def test_precovery_checks_detections_near_a_catalogued_prediction(tmp_path, monkeypatch):
    db = C.connect(tmp_path)
    vd = tmp_path / "v"
    vd.mkdir()
    fr = [{"frame": k, "mjd": 55270.2 + 0.07 * k, "ra_deg": 90.4 + 0.001 * k, "dec_deg": 24.8, "used": True, "z": 6.0}
          for k in range(6)]
    det = {"detected": True, "frames": fr, "score": 12.0,
           "astrometry": [{"frame": f["frame"], "mjd": f["mjd"], "ra": f["ra_deg"], "dec": f["dec_deg"]} for f in fr]}
    (vd / "detections.json").write_text(json.dumps({"detections": [det], "frames": [{"erth2sc": [0, 0, 0]}] * 6}))
    db.execute("INSERT INTO candidates (visit_dir, det, status, t_ref, near, known_name, verdict) "
               "VALUES (?, 0, 'near-known', 55270.4, ?, '', 'confirmed')", (str(vd), '2026 AW11 5.6"'))
    db.commit()
    monkeypatch.setattr(PR, "jpl_arcs", lambda out, refresh=False, log=print: {
        "2026 AW11": {"first": "2016-04-11", "last": "2026-03-19", "cc": 2, "arc_days": 3629, "n_obs": 35}})
    monkeypatch.setattr(PR, "mpc_observations", lambda des: [("2016-04-11T07:26:42.144Z", "F51")])
    asked = []

    def horizons(des, mjds):
        asked.append(des)
        return {"pos": [(f["ra_deg"], f["dec_deg"] + 5.6 / 3600, 26.0, 6.3) for f in fr], "arc": "2016-2026"}
    monkeypatch.setattr(PR, "horizons", horizons)
    recs = PR.build(tmp_path, db=db, pause=0, log=lambda m: None)
    (r,) = recs.values()
    assert asked == ["2026 AW11"] and r["name"] == "2026 AW11"
    assert r["ident"] == "verified" and r["new"] and r["earlier"] and r["adds"]
    assert PR.reportable(r)


def _campaign(tmp_path):
    """A campaign of two visits: one catalogued asteroid found (faint on every
    frame), one missed, one detection not catalogued; WISE's list, JPL's arcs
    and NEOWISE's diameters as the lookups would leave them."""
    db = C.connect(tmp_path)
    db.execute("INSERT INTO fields (id, ra, dec, elon, elat, ord) VALUES (1, 90, 24, 90, 1.0, 1), "
               "(2, 10, 60, 40, 50.0, 2), (3, 200, -10, 200, 3.0, 3)")
    visits = {}
    for k, f in ((1, 1), (2, 2)):
        d = str(tmp_path / f"v{k}")
        db.execute("INSERT INTO visits (dir, field_id, status, searched_at) VALUES (?, ?, 'done', ?)", (d, f, k))
        visits[d] = {"crossed": [], "dets": {}, "kin": {}, "orbits": {},
                     "stats": {"frames": 12, "stack": 50, "seeds": 300, "refined": 100, "detected": 2}}
    v1, v2 = list(visits)
    # visit 1: 5591 found (det 0), 2010 AB missed; det 1 not catalogued
    visits[v1]["crossed"] = [["5591", "MB inner", 0.2, 8, 12.0, True, 0, 1.6],
                             ["2010 AB", "MB outer", 0.2, 8, 3.0, False, -1, 2.0]]
    visits[v1]["kin"] = {"5591": ["Koyo", 19.0, 1.6, 2.5, 20.0], "2010 AB": ["2010 AB", 22.5, 2.0, 2.9, 18.0]}
    visits[v1]["dets"] = {"0": [4.2, 0, 8], "1": [5.5, 1, 6]}
    visits[v1]["orbits"] = {"1": {"v": {"population": {"a": [2.5] * 5, "e": [0.1] * 5, "i": [5.0] * 5,
                                                       "q": [2.2] * 5, "r_helio": [2.0, 2.2, 2.4, 2.6, 2.8],
                                                       "rho": [1.0, 1.2, 1.4, 1.6, 1.8], "p_neo": 0.0}}}}
    db.execute("INSERT INTO candidates (id, visit_dir, det, status, score, mag, known_name, t_ref, verdict) "
               "VALUES (1, ?, 0, 'known', 11.0, 8.0, 'Koyo (5591)', 55270.4, 'confirmed')", (v1,))
    db.execute("INSERT INTO candidates (id, visit_dir, det, status, score, mag, t_ref, verdict) "
               "VALUES (2, ?, 1, 'suspect', 10.0, 9.5, 55270.4, 'confirmed')", (v1,))
    db.execute("INSERT INTO candidates (id, visit_dir, det, status, score, mag, t_ref) "
               "VALUES (3, ?, 0, 'suspect', 9.0, 9.8, 55300.0)", (v2,))
    db.commit()
    (tmp_path / V.ASSOC_NAME).write_text(json.dumps({"visits": {v1: {"objs": {
        "5591": [8, 3, 3, "1990 VO", 7.4], "2010 AB": [8, 6, 6, "2010 AB", 9.9]}}}}))
    (tmp_path / PR.JPL_NAME).write_text(json.dumps({"arcs": {
        "5591": {"first": "2014-11-14", "last": "2024-01-01", "cc": 1, "arc_days": 3335, "n_obs": 80}}}))
    (tmp_path / V.DIAM_NAME).write_text(json.dumps({"objects": {"5591": [10.0, 0.06, 2]}}))
    return db, visits


def test_value_figures(tmp_path):
    db, visits = _campaign(tmp_path)
    d = V.data(tmp_path, db, visits, include_likely=True)
    s = d["stacking"]
    assert s["n"] == 2 and s["never"]["all"] == (1, 2) and s["short"]["all"] == (2, 2)
    w = d["wise_catalog"]  # 5591: found here, WISE on 3 frames only; 2010 AB: the other way round
    assert (w["n"], w["us_only"], w["wise_only"], w["both"]) == (2, 1, 1, 0)
    o = d["orbit_gain"]
    assert o["objects"] == 1 and o["n_ext"] == 1 and o["extended"][0]["earlier_y"] > 4
    z = d["sizes"]
    assert len(z["catalogued"]) == 1 and z["n_neowise"] == 1 and len(z["new"]) == 1
    assert z["w3_offset"] is None  # one asteroid is too few to calibrate on
    st = {x["label"]: x["n"] for x in d["funnel"]["stages"]}
    assert st["W3 frames searched"] == 24 and st["detections"] == 3 and st["not catalogued, judged real"] == 1
    y = d["yield"]
    near = next(b for b in y["bins"] if b["lo"] == 0)
    assert near["fields"] == 1 and near["fields_all"] == 2 and near["cat_projected"] == pytest.approx(2.0)
    assert d["review"]["n"] == 0
    h = V.headlines(d)
    assert "50%" in h["stacking"] and "1 were found only here" in h["wise_catalog"]
    for name in V.NAMES:
        assert V.render(name, d, tmp_path / f"{name}.png").stat().st_size > 5000


def test_w3_offset_from_wise_magnitudes(tmp_path):
    db, visits = _campaign(tmp_path)
    v1 = next(iter(visits))
    objs = {str(5000 + k): [8, 6, 6, f"A{k}", 7.4] for k in range(25)}
    visits[v1]["crossed"] = [[k, "MB inner", 0.2, 8, 12.0, True, 10 + j, 1.6] for j, k in enumerate(objs)]
    for j, k in enumerate(objs):
        db.execute("INSERT INTO candidates (visit_dir, det, status, score, mag, known_name, verdict) "
                   "VALUES (?, ?, 'known', 12.0, 8.0, ?, 'confirmed')", (v1, 10 + j, f"A{j} ({k})"))
    (tmp_path / V.ASSOC_NAME).write_text(json.dumps({"visits": {v1: {"objs": objs}}}))
    off, n = V.w3_offset(tmp_path, db, visits)
    assert n == 25 and off == pytest.approx(0.6)


def test_review_reliability_from_the_game(tmp_path):
    db, visits = _campaign(tmp_path)
    (tmp_path / "game").mkdir()
    g = sqlite3.connect(tmp_path / "game" / "game.sqlite")
    g.execute("CREATE TABLE events (cid INTEGER PRIMARY KEY, at TEXT, verdict TEXT, kind TEXT, points INTEGER, "
              "test INTEGER, correct INTEGER, reveal TEXT)")
    g.execute("CREATE TABLE decoys (id INTEGER PRIMARY KEY, src INTEGER, row TEXT, sheet TEXT, made TEXT, answered TEXT)")
    g.execute("INSERT INTO decoys VALUES (1, 1, '', '', '', '')")
    g.executemany("INSERT INTO events VALUES (?, '', ?, ?, 1, ?, ?, '')",
                  [(1, "confirmed", "known", 1, 1), (-1, "rejected", "decoy", 1, 1), (2, "rejected", "suspect", 0, None)])
    g.commit()
    g.close()
    r = V.review(tmp_path, db)
    assert r["total"] == {"known": [1, 1], "decoy": [1, 1], "new": [0, 1]}
