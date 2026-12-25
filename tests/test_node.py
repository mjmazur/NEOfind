"""A chunk of the campaign on another machine (``neowise.node``): fields
assigned off the ecliptic, a node campaign made from the assignment, its
searched visits packed, and the pack merged back (paths rewritten, a
verdict given meanwhile kept, merging twice harmless)."""
import json

import pytest

from neowise import campaign as C
from neowise import cli
from neowise import node as N


def _main(tmp_path):
    out = tmp_path / "main"
    out.mkdir()
    db = C.connect(out)
    C.add_fields(db, [(10.0 + k, 0.0, 10.0 + k, 2.0) for k in range(3)])  # near the ecliptic
    C.add_fields(db, [(50.0 + k, 40.0, 60.0 + k, 30.0 + k) for k in range(5)])  # far from it
    with db:
        db.execute("INSERT OR REPLACE INTO meta VALUES ('settings', ?)",
                   (json.dumps({"lat_max": 10.0, "stack_rate_max": 0.25}),))
    (out / C.PRIOR_NAME).write_text(json.dumps({"x": 1}))
    return out, db


def _search(node, db, field_id):
    """What the node's campaign leaves after searching one visit of the field."""
    d = node / "data" / f"r{field_id:03d}_s0.6_w3" / "20100301"
    (d / "review" / "blind").mkdir(parents=True)
    w4 = node / "data" / f"r{field_id:03d}_s0.6_w4" / "20100301"
    w4.mkdir(parents=True)
    (w4 / "known.json").write_text("{}")
    (d / "x-w3-int-1b.fits.gz").write_bytes(b"w3")
    (d / "review" / "blind" / "det000.png").write_bytes(b"png")
    (d / "detections.json").write_text(json.dumps({"frames": [{"path": str(d / "x-w3-int-1b.fits.gz")}],
                                                   "detections": []}))
    with db:
        db.execute("INSERT INTO visits (dir, field_id, mjd, status, seconds) VALUES (?,?,55256.5,'done',900)",
                   (str(d), field_id))
        db.execute("INSERT INTO candidates (visit_dir, det, status, score, ra, dec, t_ref, rate, pa, sheet) "
                   "VALUES (?,0,'suspect',9.5,50.1,40.0,55256.5,0.1,30,?)",
                   (str(d), str(d / "review" / "blind" / "det000.png")))
        db.execute("UPDATE fields SET status='listed', n_visits=1 WHERE id=?", (field_id,))
    return d


def test_a_chunk_searched_elsewhere_comes_back(tmp_path):
    out, db = _main(tmp_path)
    a = N.assign(out, "meteorwrong", 3, log=lambda *x: None)
    doc = json.loads(a.read_text())
    ids = [f["id"] for f in doc["fields"]]
    assert len(ids) == 3 and all(abs(f["elat"]) > 10 for f in doc["fields"])
    assert doc["settings"]["stack_rate_max"] == 0.25 and doc["prior"] == {"x": 1}
    assert {r[0] for r in db.execute("SELECT status FROM fields WHERE id IN (?,?,?)", ids)} == {"node:meteorwrong"}
    assert db.execute("SELECT COUNT(*) FROM fields WHERE status='pending'").fetchone()[0] == 5

    node = tmp_path / "node"
    assert N.init(node, a, log=lambda *x: None) == 3
    ndb = C.connect(node)
    assert N.node_info(ndb)["name"] == "meteorwrong" and (node / C.PRIOR_NAME).exists()
    s = C.Settings(stack_rate_max=3.0)
    N.node_settings(ndb, s, log=lambda *x: None)
    assert s.stack_rate_max == 0.25  # the main campaign's search, whatever the command line says
    with pytest.raises(SystemExit):
        cli.main(["campaign", "add-fields", str(node)])

    d = _search(node, ndb, ids[0])
    p = N.pack(node, log=lambda *x: None)
    assert N.pack(node, log=lambda *x: None) is None  # nothing new since

    N.merge(out, p, log=lambda *x: None)
    md = str(out / "data" / f"r{ids[0]:03d}_s0.6_w3" / "20100301")
    v = db.execute("SELECT * FROM visits WHERE dir=?", (md,)).fetchone()
    assert v["status"] == "done" and v["node"] == "meteorwrong" and v["seconds"] == 900
    c = db.execute("SELECT * FROM candidates WHERE visit_dir=?", (md,)).fetchone()
    assert c["sheet"] == md + "/review/blind/det000.png" and c["score"] == 9.5
    assert (out / "data" / f"r{ids[0]:03d}_s0.6_w3" / "20100301" / "x-w3-int-1b.fits.gz").exists()
    assert str(d) not in (out / "data" / f"r{ids[0]:03d}_s0.6_w3" / "20100301" / "detections.json").read_text()
    assert (out / "data" / f"r{ids[0]:03d}_s0.6_w4" / "20100301" / "known.json").exists()
    assert db.execute("SELECT status FROM fields WHERE id=?", (ids[0],)).fetchone()[0] == "listed"
    assert list(out.glob("backup_*_before_merge_meteorwrong.sqlite"))

    with db:  # reviewed meanwhile; the same pack merged again
        db.execute("UPDATE candidates SET verdict='confirmed' WHERE visit_dir=?", (md,))
    N.merge(out, p, log=lambda *x: None)
    rows = db.execute("SELECT verdict FROM candidates WHERE visit_dir=?", (md,)).fetchall()
    assert [r[0] for r in rows] == ["confirmed"]

    assert N.release(out, "meteorwrong", log=lambda *x: None) == 2
    assert db.execute("SELECT COUNT(*) FROM fields WHERE status='pending'").fetchone()[0] == 7


def test_a_pack_with_a_field_not_assigned_is_refused(tmp_path):
    out, db = _main(tmp_path)
    a = N.assign(out, "meteorwrong", 1, log=lambda *x: None)
    node = tmp_path / "node"
    N.init(node, a, log=lambda *x: None)
    ndb = C.connect(node)
    other = db.execute("SELECT id FROM fields WHERE status='pending' AND ABS(elat) > 10").fetchone()[0]
    with ndb:
        ndb.execute("INSERT INTO fields (id, ra, dec, elon, elat, ord) VALUES (?, 1, 1, 1, 40, 99)", (other,))
    _search(node, ndb, other)
    p = N.pack(node, log=lambda *x: None)
    with pytest.raises(SystemExit):
        N.merge(out, p, log=lambda *x: None)


def test_a_node_says_how_far_it_has_got(tmp_path):
    out, db = _main(tmp_path)
    a = N.assign(out, "meteorwrong", 4, log=lambda *x: None)
    node = tmp_path / "node"
    N.init(node, a, log=lambda *x: None)
    ndb = C.connect(node)
    ids = [r[0] for r in ndb.execute("SELECT id FROM fields ORDER BY id")]
    p = N.progress(node)
    assert p["fraction_done"] == 0.0 and p["visits_total_est"] is None and p["fields_not_started"] == 4
    assert "0.0%" in N.progress_line(p)
    now = __import__("time").time()
    with ndb:  # two fields listed, 2 visits each: three searched, one queued
        for k, f in enumerate(ids[:2]):
            ndb.execute("UPDATE fields SET status='listed', n_visits=2 WHERE id=?", (f,))
            for j in range(2):
                st = "listed" if (k, j) == (1, 1) else "done"
                ndb.execute("INSERT INTO visits (dir, field_id, mjd, status, searched_at) VALUES (?,?,?,?,?)",
                            (f"v{k}{j}", f, 55256.5 + j, st, now - 3600 * (3 - k - j) if st == "done" else None))
    p = N.progress(node)
    assert p["fields_complete"] == 1 and p["visits_per_field"] == 2 and p["visits_total_est"] == 8
    assert abs(p["fraction_done"] - 3 / 8) < 1e-9
    assert p["visits_per_hour"] and abs(p["hours_left"] - 5 / p["visits_per_hour"]) < 0.1
    assert "37.5%" in N.progress_line(p) and "fields 1/4 complete" in N.progress_line(p)


def test_progress_starts_again_with_a_new_assignment(tmp_path):
    out, db = _main(tmp_path)
    node = tmp_path / "node"
    N.init(node, N.assign(out, "meteorwrong", 2, log=lambda *x: None), log=lambda *x: None)
    ndb = C.connect(node)
    a, b = [r[0] for r in ndb.execute("SELECT id FROM fields ORDER BY id")]
    now = __import__("time").time()
    with ndb:  # field a finished (2 visits), b listed with one of its 2 visits still to search
        for f, sts in ((a, ("done", "done")), (b, ("done", "listed"))):
            ndb.execute("UPDATE fields SET status='listed', n_visits=2 WHERE id=?", (f,))
            for j, st in enumerate(sts):
                ndb.execute("INSERT INTO visits (dir, field_id, mjd, status, searched_at) VALUES (?,?,?,?,?)",
                            (f"v{f}_{j}", f, 55256.5 + j, st, now - 3600 * (j + 1) if st == "done" else None))
    assert abs(N.progress(node)["fraction_done"] - 3 / 4) < 1e-9
    N.init(node, N.assign(out, "meteorwrong", 2, log=lambda *x: None), log=lambda *x: None)
    p = N.progress(node)  # the new 2 fields and b; a (finished before) left out
    assert p["fields"] == 3 and p["fields_complete"] == 0 and p["fields_not_started"] == 2
    assert p["visits_done"] == 1 and p["all_visits_done"] == 3
    assert abs(p["fraction_done"] - 1 / 6) < 1e-9  # 1 of b's 2 done; ~2 visits per field for the other two
