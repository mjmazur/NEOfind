"""``neowise w4-backfill``: which visits get their sheets redrawn."""
import json

from neowise import campaign as C, w4backfill as W


def test_only_old_visits_with_confirmed_or_likely_and_a_w4_twin(tmp_path):
    out = tmp_path / "camp"
    out.mkdir()
    db = C.connect(out)
    dirs = {}
    for name, verdict, searched, twin in (("a", "confirmed", W.SINCE - 10, True), ("b", "rejected", W.SINCE - 10, True),
                                          ("c", "likely", W.SINCE + 10, True), ("d", "likely", None, False),
                                          ("e", "likely", None, True)):
        d = out / "data" / f"r{name}_s0.6_w3" / "20100301"
        d.mkdir(parents=True)
        if twin:
            (W.twin(d)).mkdir(parents=True)
            (W.twin(d) / "visit.json").write_text("{}")
        dirs[name] = str(d)
        with db:
            db.execute("INSERT INTO visits (dir, field_id, mjd, status, searched_at) VALUES (?,1,55256.5,'done',?)",
                       (str(d), searched))
            db.execute("INSERT INTO candidates (visit_dir, det, status, verdict) VALUES (?,0,'suspect',?)",
                       (str(d), verdict))
            db.execute("INSERT INTO candidates (visit_dir, det, status, verdict) VALUES (?,1,'known','confirmed')",
                       (str(d),))
    assert W.todo(out) == [dirs["a"], dirs["e"]]
    (out / W.STATE).write_text(json.dumps({"visits": {dirs["a"]: {}}, "failed": {}}))
    assert W.todo(out) == [dirs["e"]]
    assert W.todo(out, ("rejected",)) == [dirs["b"]]
