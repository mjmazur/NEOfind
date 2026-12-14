"""Uncatalogued detections waiting with P(real) below 0.5 are discarded
without review (``Reviewer.discard_unlikely``), undone when P(real) rises,
never over a reviewer's verdict, and never learnt from (``rank._docs``)."""
from neowise import rank as K
from neowise import reviewer as R

from test_game import _camp


def _p(rv, cid, p):
    with rv.lock, rv.db:
        rv.db.execute("UPDATE candidates SET p_real=? WHERE id=?", (p, cid))


def _row(rv, cid):
    return dict(rv.db.execute("SELECT verdict, note, reviewers FROM candidates WHERE id=?", (cid,)).fetchone())


def test_unlikely_ones_are_discarded_and_come_back(tmp_path):
    rv, v, ids = _camp(tmp_path)
    _p(rv, ids[30.0], 0.1)  # catalogued: never
    _p(rv, ids[40.0], 0.3)
    _p(rv, ids[50.0], 0.7)
    assert rv.discard_unlikely() == (1, 0)
    assert _row(rv, ids[40.0]) == {"verdict": "rejected", "note": R.AUTO_DISCARD_NOTE, "reviewers": None}
    assert _row(rv, ids[30.0])["verdict"] is None and _row(rv, ids[50.0])["verdict"] is None
    assert ids[40.0] not in rv.todo_ids()
    assert all(r["verdict"] is None for rs in K._docs(rv.db).values() for r in rs if r["id"] == ids[40.0])
    assert rv.discard_unlikely() == (0, 0)
    _p(rv, ids[40.0], 0.6)  # a new model
    assert rv.discard_unlikely() == (0, 1) and _row(rv, ids[40.0])["verdict"] is None


def test_a_reviewers_verdict_stands(tmp_path):
    rv, v, ids = _camp(tmp_path)
    rv.verdict(ids[40.0], "rejected", reviewer="MM")
    rv.verdict(ids[50.0], "confirmed", reviewer="MM")
    _p(rv, ids[40.0], 0.9)
    _p(rv, ids[50.0], 0.1)
    assert rv.discard_unlikely() == (0, 0)
    assert _row(rv, ids[40.0])["verdict"] == "rejected" and _row(rv, ids[50.0])["verdict"] == "confirmed"


def test_an_object_goes_only_when_all_its_detections_are_unlikely(tmp_path):
    rv, v, ids = _camp(tmp_path)
    with rv.lock, rv.db:
        rv.db.execute("UPDATE candidates SET grp=7 WHERE id IN (?, ?)", (ids[40.0], ids[50.0]))
    _p(rv, ids[40.0], 0.2)
    _p(rv, ids[50.0], 0.8)
    assert rv.discard_unlikely() == (0, 0)
    _p(rv, ids[50.0], 0.4)
    assert rv.discard_unlikely() == (2, 0)
