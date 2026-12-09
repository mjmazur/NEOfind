"""Score and reveal (``neowise.game``): after the verdict, what it was; test
cards and decoys for an accuracy; points; and the off switch."""
import json

from neowise import campaign as C
from neowise import game as G
from neowise import reviewer as R

from test_repeats import _det, _write_visit


def _camp(tmp_path):
    camp = C.Campaign(tmp_path / "camp", C.Settings(hours="0-24", yield_gpu=False, keep_fits=True))
    C.add_fields(camp.db, [(30.0, 10.0, 0.0, 0.0)])
    v = _write_visit(camp.out, "r030.000+10.000", [_det(30.0, 10.0, 55400.0), _det(40.0, 10.0, 55400.0),
                                                   _det(50.0, 10.0, 55400.0)])
    camp.sql("INSERT INTO visits (dir, field_id, status) VALUES (?, 1, 'searching')", (str(v),))
    camp.record(str(v), 60.0)
    camp.sql("UPDATE candidates SET status='known', known_name='Mimosa (1079)' WHERE ra < 35")
    rv = R.Reviewer(camp.out)
    return rv, v, {r["ra"]: r["id"] for r in rv.candidates("todo")}


def test_reveal_and_points_after_the_verdict(tmp_path):
    rv, v, ids = _camp(tmp_path)
    todo = rv.candidates("todo")
    assert all("known_name" not in c and "status" not in c for c in todo)  # still blind
    r = rv.verdict(ids[30.0], "confirmed")["game"]
    assert r["reveal"]["title"] == "Mimosa (1079)" and r["reveal"]["test"] and r["reveal"]["correct"]
    assert r["reveal"]["points"] == G.POINTS["known"] + G.TEST_BONUS["known"]
    s = rv.verdict(ids[40.0], "rejected")["game"]
    assert s["reveal"]["kind"] == "suspect" and not s["reveal"]["test"]
    assert s["reveal"]["points"] == G.POINTS["suspect"]  # the same whatever the verdict
    st = s["stats"]
    assert st["points"] == 7 and st["cards"] == 2 and st["accuracy"]["known"] == dict(right=1, of=1, recent_right=1,
                                                                                         recent_of=1)
    assert rv.verdict(ids[40.0], "confirmed")["game"] == {}  # changing a verdict doesn't score again
    rv.verdict(ids[30.0], None)  # undo: its points go
    assert rv.game.stats()["points"] == G.POINTS["suspect"]


def test_a_miss_on_a_catalogued_asteroid(tmp_path):
    rv, v, ids = _camp(tmp_path)
    r = rv.verdict(ids[30.0], "rejected")["game"]["reveal"]
    assert r["correct"] is False and r["points"] == G.POINTS["known"]


def test_decoys_are_scored_and_never_recorded(tmp_path):
    rv, v, ids = _camp(tmp_path)
    row = dict(rv.candidates("todo")[0], id=-1, decoy=True, sheet_url="/game/sheet/1.png", copies=[])
    with rv.game.gdb:
        rv.game.gdb.execute("INSERT INTO decoys (id, src, row, sheet, made) VALUES (1, ?, ?, 'x.png', 'now')",
                            (ids[30.0], json.dumps(row)))
    many = [{"id": i} for i in range(30)]
    out = rv.game.interleave(many)
    assert len(out) == 31 and out[G.FIRST]["id"] == -1
    r = rv.verdict(-1, "rejected")["game"]["reveal"]
    assert r["kind"] == "decoy" and r["correct"] and "Mimosa" in r["lines"][0]
    assert rv.game.interleave(many) == many  # answered: gone
    assert rv.db.execute("SELECT COUNT(*) FROM candidates WHERE verdict IS NOT NULL").fetchone()[0] == 0
    assert not (v / "review.json").exists() or json.loads((v / "review.json").read_text())["verdicts"] == []
    assert rv.game.stats()["accuracy"]["decoy"]["right"] == 1


def test_off_means_no_decoys_no_reveal_nothing_recorded(tmp_path):
    rv, v, ids = _camp(tmp_path)
    rv.game.set_enabled(False)
    with rv.game.gdb:
        rv.game.gdb.execute("INSERT INTO decoys (id, src, row, sheet, made) VALUES (1, 1, '{\"id\": -1}', 'x', 'now')")
    many = [{"id": i} for i in range(30)]
    assert rv.game.interleave(many) == many
    assert rv.verdict(ids[30.0], "confirmed")["game"] == {}
    assert rv.game.stats()["cards"] == 0 and not rv.game.stats()["enabled"]
    assert R.Reviewer(rv.out).game.enabled is False  # remembered
    rv.game.set_enabled(True)
    assert rv.game.enabled


def test_mirror_reverses_the_motion_about_the_middle():
    d = _det(30.0, 10.0, 55400.0)
    for k, f in enumerate(d["frames"]):
        f["ra_deg"] += 0.01 * (k - 2)
    m = G.mirror(d)
    assert m["pa_deg"] == 280.0
    assert [round(f["ra_deg"] - 30.0, 6) for f in m["frames"]] == [0.02, 0.01, 0.0, -0.01, -0.02]
    assert d["frames"][0]["ra_deg"] == 29.98  # the original untouched


def test_precovery_in_the_reveal(tmp_path):
    rv, v, ids = _camp(tmp_path)
    rec = {"id": ids[30.0], "new": True, "earlier": True, "ident": "verified", "adds": True, "mjd": 55400.0,
           "mpc": {"first": "2015-01-21"}}
    (rv.out / "precovery.json").write_text(json.dumps({"detections": {str(ids[30.0]): rec}}))
    r = rv.verdict(ids[30.0], "confirmed")["game"]["reveal"]
    assert r["points"] == G.POINTS["known"] + G.PRECOVERY[True] + G.TEST_BONUS["known"]
    assert "4.5 years before" in r["lines"][-1] and "improves" in r["lines"][-1]


def test_the_page_script_declares_each_name_once():
    # a browser refuses the whole script on a redeclaration (a second
    # ``pct`` once left the page stuck on "Loading…")
    import re
    from collections import Counter
    js = R.PAGE.split("<script>")[1].split("</script>")[0]
    top = re.findall(r"^function\s+(\w+)|^const\s+(\w+)\s*=", js, re.M)
    top = [a or b for a, b in top]
    top += [n for line in re.findall(r"^let (.*)$", js, re.M) for n in re.findall(r"(?:^|,\s*)(\w+)=", line)]
    dup = [n for n, k in Counter(top).items() if k > 1]
    assert not dup, f"declared twice in the page script: {dup}"


def test_wise_discoveries_counted_once_and_revealed(tmp_path):
    rv, v, ids = _camp(tmp_path)
    cache = {"1079": {"date": "2010-Feb-08", "who": "WISE", "location": "WISE"}}
    (rv.out / "discovery_cache.json").write_text(json.dumps(cache))
    r = rv.verdict(ids[30.0], "confirmed")["game"]
    assert any("WISE itself discovered it" in ln for ln in r["reveal"]["lines"])
    assert r["stats"]["wise"] == {"wise": 1, "of": 1, "pending": 0}
    # the reactivated mission's discoveries aren't WISE's own
    from neowise import plots as P
    assert not P.wise_discovery({"date": "2014-Mar-01", "who": "NEOWISE"})
    assert not P.wise_discovery({"date": "2010-Feb-08", "who": "Mt. Lemmon Survey"})


def test_to_review_keeps_the_catalogued_share_per_uncatalogued(tmp_path):
    camp = C.Campaign(tmp_path / "camp", C.Settings(hours="0-24", yield_gpu=False, keep_fits=True))
    C.add_fields(camp.db, [(30.0, 10.0, 0.0, 0.0)])
    v = _write_visit(camp.out, "r030.000+10.000", [_det(30.0 + 0.5 * k, 10.0, 55400.0) for k in range(200)])
    camp.sql("INSERT INTO visits (dir, field_id, status) VALUES (?, 1, 'searching')", (str(v),))
    camp.record(str(v), 60.0)
    camp.sql("UPDATE candidates SET status='known', known_name='Mimosa (1079)' WHERE det >= 10")  # 190 known, 10 not
    rv = R.Reviewer(camp.out)
    rv.game.set_enabled(False)
    every, todo = rv.candidates("all"), rv.candidates("todo")
    assert len(every) == 200 and all("status" not in c for c in every + todo)  # both blind
    status = dict(rv.db.execute("SELECT id, status FROM candidates").fetchall())
    unknown = {c["id"] for c in every if status[c["id"]] != "known"}
    picked = [c["id"] for c in todo if status[c["id"]] == "known"]
    assert unknown <= {c["id"] for c in todo} and len(picked) == R.KNOWN_PER_UNKNOWN * len(unknown)
    assert [c["id"] for c in todo] == [c["id"] for c in every if c["id"] in set(c["id"] for c in todo)]  # same order
    assert rv.state()["counts"]["todo"] == len(todo) and rv.state()["counts"]["all"] == 200
    for k, cid in enumerate(sorted(unknown)[:5]):
        rv.verdict(cid, "rejected")
    fewer = [c["id"] for c in rv.candidates("todo") if status[c["id"]] == "known"]
    assert set(fewer) <= set(picked) and len(fewer) < len(picked)  # half the uncatalogued: about half the catalogued
    for cid in sorted(unknown)[5:]:
        rv.verdict(cid, "rejected")
    assert rv.candidates("todo") == [] and len(rv.candidates("all")) == 190


def test_possible_precoveries_always_in_to_review(tmp_path):
    rv, v, ids = _camp(tmp_path)
    for cid in (ids[40.0], ids[50.0]):
        rv.verdict(cid, "rejected")
    assert rv.candidates("todo") == [] or all(c.get("decoy") for c in rv.candidates("todo"))  # no uncatalogued: none
    (rv.out / "precovery.json").write_text(json.dumps({"detections": {str(ids[30.0]): {
        "id": ids[30.0], "new": True, "earlier": True, "ident": "verified"}}}))
    assert [c["id"] for c in rv.candidates("todo") if not c.get("decoy")] == [ids[30.0]]


def test_include_not_reviewed_in_the_map_and_plots(tmp_path):
    from neowise import plots as P
    from neowise.skymap import points
    rv, v, ids = _camp(tmp_path)
    assert points(rv.db, include_likely=True)["objects"] == []  # nothing reviewed yet
    rv.verdict(ids[50.0], "rejected")
    objs = {o["id"]: o for o in points(rv.db, include_likely=P.ALL)["objects"]}
    assert set(objs) == {ids[30.0], ids[40.0]}  # all but the discarded
    assert objs[ids[30.0]]["verdict"] == "confirmed" and objs[ids[40.0]]["verdict"] == "likely"  # as drawn
    assert objs[ids[30.0]]["unreviewed"] and objs[ids[40.0]]["unreviewed"]
    rv.verdict(ids[40.0], "confirmed")
    objs = {o["id"]: o for o in points(rv.db, include_likely=P.ALL)["objects"]}
    assert not objs[ids[40.0]]["unreviewed"] and objs[ids[40.0]]["verdict"] == "confirmed"
    assert R._chosen({"all": ["1"]}) == P.ALL and R._chosen({"likely": ["0"]}) is False
    assert P.which(P.ALL) == "confirmed, likely and not reviewed"
