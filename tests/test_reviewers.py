"""Several reviewers (``neowise.reviewer``): every verdict kept with the
reviewer's initials, the first one closing a detection for everyone, a
confirmation winning a disagreement (flagged as disputed), detections held
while on someone's screen, per-reviewer filters and scores, and the
attribution of the verdicts from before."""
import json

import pytest

from neodetect import review
from neowise import reviewer as R

from test_game import _camp


def test_initials():
    assert R.initials(" mjm ") == "MJM"
    for bad in ("", "M", "MJMXY", "M.J", None):
        with pytest.raises(ValueError):
            R.initials(bad)


def test_first_verdict_closes_and_names_the_reviewer(tmp_path):
    rv, v, ids = _camp(tmp_path)
    rv.game.set_enabled(False)
    a = ids[40.0]
    rv.verdict(a, "likely", "faint", "ABC")
    assert a not in {c["id"] for c in rv.candidates("all", "XYZ")}  # off everyone's list
    c = next(c for c in rv.candidates("likely") if c["id"] == a)
    assert c["reviewers"] == "ABC" and not c["disputed"] and c["note"] == "faint"
    assert [x["reviewer"] for x in c["reviews"]] == ["ABC"]
    (j,) = review.load_verdicts(v)
    assert j["reviewer"] == "ABC" and j["verdict"] == "likely" and "reviews" not in j
    assert {r["detection"]: r["reviewers"] for r in _csv(rv)}[str(c["det"])] == "ABC"
    # undo takes back only one's own verdict
    rv.verdict(a, None, reviewer="XYZ")
    assert rv.db.execute("SELECT verdict FROM candidates WHERE id=?", (a,)).fetchone()[0] == "likely"
    rv.verdict(a, None, reviewer="ABC")
    assert rv.db.execute("SELECT verdict, reviewers FROM candidates WHERE id=?", (a,)).fetchone()[:] == (None, None)
    assert review.load_verdicts(v) == []


def test_a_confirmation_wins_and_the_disagreement_is_flagged(tmp_path):
    rv, v, ids = _camp(tmp_path)
    rv.game.set_enabled(False)
    a = ids[50.0]
    rv.verdict(a, "rejected", "streak", "ABC")
    r = rv.verdict(a, "confirmed", "moves", "XYZ")  # another tab got there at the same time
    assert r["others"] == [{"reviewer": "ABC", "verdict": "rejected"}]
    (c,) = rv.candidates("disputed")
    assert c["id"] == a and c["verdict"] == "confirmed" and c["disputed"] == 1
    assert set(c["reviewers"].split(",")) == {"ABC", "XYZ"}
    assert "ABC: streak" in c["note"] and "XYZ: moves" in c["note"]
    (j,) = review.load_verdicts(v)
    assert j["verdict"] == "confirmed" and {x["reviewer"] for x in j["reviews"]} == {"ABC", "XYZ"}
    assert [x["id"] for x in rv.candidates("rejected", by="ABC")] == []  # combined verdict: confirmed
    assert [x["id"] for x in rv.candidates("confirmed", by="ABC")] == [a]
    assert rv.results(by="ABC") == {"rejected": {"suspect": 1}}
    s = rv.reviewers()
    assert s["disputed"] == 1 and s["pairs"] == [{"a": "ABC", "b": "XYZ", "n": 1, "same": 0}]
    assert {o["reviewer"]: o["total"] for o in s["reviewers"]} == {"ABC": 1, "XYZ": 1}
    assert len(s["reviewers"][0]["per_day"]) == len(s["days"]) == 30
    # XYZ changes their mind: they agree now
    rv.verdict(a, "rejected", reviewer="XYZ")
    assert rv.candidates("disputed") == [] and rv.candidates("rejected")[0]["id"] == a


def test_a_detection_on_screen_is_held_for_its_reviewer(tmp_path, monkeypatch):
    rv, v, ids = _camp(tmp_path)
    rv.game.set_enabled(False)
    a, b = ids[40.0], ids[50.0]
    assert rv.claim(a, "ABC") == {"ok": True}
    assert rv.claim(a, "ABC") == {"ok": True}  # still theirs
    assert rv.claim(a, "XYZ") == {"ok": False, "by": "ABC"}
    order = [c["id"] for c in rv.candidates("all", "XYZ")]
    assert order[-1] == a  # last on the other reviewer's list
    assert rv.claim(b, "ABC")["ok"] and rv.claim(a, "XYZ")["ok"]  # one at a time: a is let go
    t = R.time.time()
    monkeypatch.setattr(R.time, "time", lambda: t + R.CLAIM_S + 1)
    assert rv.claim(b, "XYZ")["ok"]  # held too long: free
    rv.verdict(a, "confirmed", reviewer="XYZ")
    assert rv.claim(a, "ABC") == {"ok": False, "verdict": "confirmed", "by": "XYZ"}


def test_scores_are_per_reviewer(tmp_path):
    rv, v, ids = _camp(tmp_path)
    g1 = rv.verdict(ids[30.0], "confirmed", reviewer="ABC")["game"]["stats"]
    g2 = rv.verdict(ids[40.0], "rejected", reviewer="XYZ")["game"]["stats"]
    assert g1["cards"] == 1 and g2["cards"] == 1 and rv.game.stats()["cards"] == 2
    assert rv.game.stats("ABC")["accuracy"]["known"] == {"right": 1, "of": 1, "recent_right": 1, "recent_of": 1}
    by = rv.game.by_reviewer()
    assert by["ABC"]["known"] == {"right": 1, "of": 1} and by["XYZ"]["cards"] == 1
    rv.verdict(ids[30.0], None, reviewer="XYZ")  # not XYZ's card: ABC keeps the points
    assert rv.game.stats("ABC")["cards"] == 1
    rv.verdict(ids[30.0], None, reviewer="ABC")
    assert rv.game.stats("ABC")["cards"] == 0
    assert rv.reviewers()["reviewers"][0]["game"]["cards"] == 1  # XYZ's


def test_repeats_inherit_every_reviewers_verdict(tmp_path):
    rv, v, ids = _camp(tmp_path)
    rv.game.set_enabled(False)
    a, b = ids[40.0], ids[50.0]
    rv.db.execute("UPDATE candidates SET grp=7 WHERE id=?", (a,))
    rv.db.commit()
    rv.verdict(a, "confirmed", reviewer="ABC")
    rv.db.execute("UPDATE candidates SET grp=7 WHERE id=?", (b,))  # found again later
    rv.db.commit()
    assert rv.propagate_verdicts() == 1
    assert rv.db.execute("SELECT verdict, reviewers FROM candidates WHERE id=?", (b,)).fetchone()[:] == ("confirmed", "ABC")


def test_attribute_the_verdicts_from_before(tmp_path):
    rv, v, ids = _camp(tmp_path)
    rv.verdict(ids[30.0], "confirmed")  # no initials: as before there were several reviewers
    rv.verdict(ids[40.0], "rejected", reviewer="ABC")
    rv.db.execute("DELETE FROM reviews WHERE reviewer=''")  # a verdict from before the table
    rv.db.commit()
    out = rv.out
    r = R.attribute(out, "mjm", log=lambda m: None)
    assert r["reviews"] == 1 and r["game_events"] == 1
    rows = dict(rv.db.execute("SELECT cid, reviewer FROM reviews").fetchall())
    assert rows == {ids[30.0]: "MJM", ids[40.0]: "ABC"}
    names = dict(rv.db.execute("SELECT id, reviewers FROM candidates WHERE verdict IS NOT NULL").fetchall())
    assert names == {ids[30.0]: "MJM", ids[40.0]: "ABC"}
    assert sorted(x["reviewer"] for x in review.load_verdicts(v)) == ["ABC", "MJM"]
    assert R.attribute(out, "MJM", log=lambda m: None)["reviews"] == 0  # once is enough
    assert set(R.Reviewer(out).game.by_reviewer()) == {"MJM", "ABC"}


def _csv(rv):
    import csv
    with open(rv.out / "confirmed.csv") as fh:
        return list(csv.DictReader(fh))


def test_confirmed_csv_written_in_the_background(tmp_path, monkeypatch):
    """The service: a verdict returns without rewriting confirmed.csv; the writer thread does, once for a burst."""
    import time
    rv, v, ids = _camp(tmp_path)
    rv.game.set_enabled(False)
    rv.write_final_list()
    before = len(_csv(rv))
    rv.csv_background = True
    monkeypatch.setattr(R, "CSV_DELAY", 0.2)
    writes = []
    real = rv.write_final_list
    monkeypatch.setattr(rv, "write_final_list", lambda: writes.append(1) or real())
    for cid in list(ids.values())[:3]:
        rv.verdict(cid, "confirmed", reviewer="ABC")
    assert writes == []  # not in the request
    for _ in range(50):
        if writes and len(_csv(rv)) == before + 3:
            break
        time.sleep(0.05)
    assert len(writes) == 1 and len(_csv(rv)) == before + 3
