"""The comets on the searched frames (``plots._comets``, ``plots.comets``)."""
import sqlite3

from neowise import plots as P


def _frames(ra0, rate, n=5, on=True):
    return [{"frame": k, "mjd": 55300.0 + k * 0.1, "ra_deg": ra0 + rate * k * 0.1, "dec_deg": 10.0, "in_frame": on}
            for k in range(n)]


def _det(ra0, rate, n=5):
    return {"detected": True, "rate_deg_day": rate,
            "frames": [dict(f, used=True) for f in _frames(ra0, rate, n)]}


def test_finds_the_comet_whatever_it_is_catalogued_as():
    known = [{"id": "107P/Wilson-Harrington", "name": "107P", "class": "Comet", "rate_deg_day": 0.5, "err_arcsec": 0.5,
              "v_mag": float("nan"), "dist_au": 1.3, "frames": _frames(10.0, 0.5)},
             {"id": "Maticic", "name": "C/2008 Q1", "class": "Comet", "rate_deg_day": 0.1, "err_arcsec": 0.4,
              "v_mag": 19.8, "dist_au": 4.5, "frames": _frames(20.0, 0.1)},
             {"id": "94P/Russell", "name": "94P", "class": "Comet", "rate_deg_day": 0.3, "err_arcsec": 0.7,
              "v_mag": 16.7, "dist_au": 1.9, "frames": _frames(30.0, 0.3)},
             {"id": "4015", "name": "Wilson-Harrington", "class": "NEA>Apollo", "rate_deg_day": 0.5,
              "frames": _frames(10.0, 0.5)},  # not a comet class
             {"id": "C/2099 A1", "name": "C/2099 A1", "class": "Comet", "rate_deg_day": 0.1,
              "frames": _frames(40.0, 0.1, on=False)}]  # never on the frames
    doc = {"detections": [_det(10.0, 0.5), _det(20.0 + 25 / 3600, 0.13), _det(50.0, 0.2)],
           "known_eval": [{"id": "94P/Russell", "measured_at_truth": 120.0}, {"id": "Maticic", "measured_at_truth": 10.0}],
           "stats": {"stack_rate_max": 0.25}}
    cs = P._comets(doc, known)
    assert [c["name"] for c in cs] == ["107P", "C/2008 Q1", "94P"]
    assert (cs[0]["det"], cs[0]["sep"]) == (0, 0.0) and cs[1]["det"] == 1 and cs[2]["det"] is None

    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE candidates (id INTEGER, visit_dir TEXT, det INTEGER, verdict TEXT, status TEXT, "
               "score REAL, known_name TEXT, near TEXT)")
    db.executemany("INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                   [(1, "v", 0, None, "known", 170.0, "Wilson-Harrington (4015)", None),
                    (2, "v", 1, "likely", "near-known", 8.5, "", 'C/2008 Q1 25.4"')])
    c = P.comets(db, {"v": {"comets": cs + [dict(cs[2], id="P/Russell", at_track=50.0)]}})  # listed twice: one kept
    assert (c["crossings"], c["comets"], c["identified"]) == (3, 3, 1)
    assert [(x["full"], x["match"], x["cid"]) for x in c["found"]] == [
        ("107P/Wilson-Harrington", "identified", 1), ("C/2008 Q1 (Maticic)", "possible", 2)]  # 25" off, rate 30% off
    assert [(x["name"], x["why"].split(":")[0]) for x in c["missed"]] == [("94P", "faster than the stacked rates")]
    t = P.comets_text(c)
    assert "3 catalogued comets" in t and "(107P)" in t and "near C/2008 Q1" in t and "1 more was bright" in t
    assert P.comets(db, {}) == {"crossings": 0, "comets": 0, "found": [], "missed": [], "identified": 0, "bright": 8.0}
