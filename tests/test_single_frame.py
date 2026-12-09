"""The catalogued detections seen only by stacking (``plots.single_frame``)."""
import sqlite3

from neowise import plots as P


def _db(rows):
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE candidates (visit_dir TEXT, det INTEGER, status TEXT, verdict TEXT, known_v REAL, "
               "score REAL)")
    db.executemany("INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?)", rows)
    return db


def test_counts_those_under_5_on_every_frame():
    rows, dets = [], {}
    for i in range(100):  # best frames z 3, 4, ... 102; V brighter as z grows
        rows.append(("v1", i, "known", "confirmed" if i % 10 else "likely", 23.0 - i * 0.05, 8.0 + i))
        dets[str(i)] = [3.0 + i, 1, 9]
    rows += [("v1", 200, "suspect", "confirmed", None, 9.0), ("v1", 201, "known", "rejected", 22.0, 9.0),
             ("v1", 202, "known", "confirmed", 22.0, 9.0)]  # not catalogued, discarded, not in the cache
    dets.update({"200": [3.5, 0, 9], "201": [3.5, 0, 9]})
    sf = P.single_frame(_db(rows), {"v1": {"dets": dets}}, True)
    assert sf["n"] == 100 and sf["under"] == 2 and sf["under_strict"] == 4 and sf["under4"] == 1
    assert sum(sf["confirmed"]) == 90 and sum(sf["likely"]) == 10
    assert P.EYE_Z in [round(e, 6) for e in sf["edges"]]  # no bin straddles the line
    assert sf["median_v_under"] == 22.975
    assert P.single_frame(_db(rows), {"v1": {"dets": dets}}, False)["n"] == 90  # confirmed only
    txt = P.single_frame_text(dict(sf, which="confirmed and likely"))
    assert "2 (2%) never reach z = 5" in txt and "4 (4%) never reach z = 7" in txt
    assert P.single_frame(_db([]), {}, True) == {"n": 0} and P.single_frame_text({"n": 0}) == ""
