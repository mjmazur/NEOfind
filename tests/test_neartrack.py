"""The flux strip and the near-track line (``neowise.neartrack``): per-frame
fluxes, catalogued asteroids crossing the track (never the detection's own
match), AllWISE sources by the track, and the review page's /api/track."""
import json

from neowise import neartrack as N
from neowise import reviewer as R

from test_game import _camp

T0 = 55400.0


def _track(n=4, ra0=30.0, dec0=10.0, step=0.01):
    fr = [{"frame": k, "mjd": T0 + 0.13 * k, "ra_deg": ra0 + step * k, "dec_deg": dec0, "in_frame": True,
           "covered": True, "used": k != 2, "z": 6.0, "flux": 600.0 if k != 2 else 3800.0, "flux_err": 120.0}
          for k in range(n)]
    fr.append({"frame": n, "mjd": T0 + 0.13 * n, "ra_deg": float("nan"), "dec_deg": float("nan"), "in_frame": False,
               "covered": False, "used": False, "z": None, "flux": None, "flux_err": None})
    return {"frames": fr, "known_id": "1079",
            "w4_phot": {"flux": 120.0, "flux_err": 20.0, "frame_flux": [90.0, 80.0, 400.0, 85.0, None], "frame_flux_err": [48.0] * 4 + [None]}}


def _ast(id_, name, pos, v=19.6):
    return {"id": id_, "name": name, "v_mag": v,
            "frames": [{"ra_deg": r, "dec_deg": d} for r, d in pos]}


def test_frames_keep_only_those_on_the_image():
    fs = N.frames(_track())
    assert [f["k"] for f in fs] == [0, 1, 2, 3]
    assert fs[2] == {"k": 2, "t_h": 6.24, "w3": 3800.0, "w3e": 120.0, "w4": 400.0, "w4e": 48.0, "used": False, "z": 6.0}


def test_a_crossing_asteroid_is_listed_but_never_the_match():
    d = _track()
    on = [(f["ra_deg"], f["dec_deg"]) for f in d["frames"][:4]]
    known = {"asteroids": [
        _ast("98058", "2000 RH46", [(r + 0.02 * (k - 2), dc) for k, (r, dc) in enumerate(on)] + [(0, 0)]),  # frame 2 only
        _ast("1079", "Mimosa", on + [(0, 0)]),  # its own catalogue entry
        _ast("2000 AB1", "2000 AB1", [(r, dc + 2 / 3600) for r, dc in on] + [(0, 0)]),  # moves with it: a near match
        _ast("5", "Far", [(r + 1, dc) for r, dc in on] + [(0, 0)])]}
    cr = N.crossings(d, known, exclude=["1079"])
    assert cr == [{"name": "(98058) 2000 RH46", "frame": 2, "sep": 0.0, "v": 19.6}]


def test_stars_near_the_track_from_one_lookup():
    calls = []

    def query(ra, dec, radius):
        calls.append(radius)
        return [{"designation": "J1", "ra": "30.02", "dec": str(10.0 + 5 / 3600), "w3mpro": "9.1", "w3snr": "20",
                 "w4mpro": "7.0", "w4snr": "4"},
                {"designation": "J2", "ra": "30.02", "dec": "10.1", "w3mpro": "5", "w3snr": "50", "w4mpro": "",
                 "w4snr": ""}]  # 6' off the track

    s = N.stars(_track(), query)
    assert len(calls) == 1 and s == [{"name": "AllWISE J1", "frame": 2, "sep": 5.0, "w3": 9.1, "w3snr": 20.0,
                                      "w4": 7.0, "w4snr": 4.0}]


def test_the_lookup_is_cached_and_a_failure_is_not(tmp_path):
    calls = []

    def query(ra, dec, radius):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("no network")
        return []

    nt = N.NearTrack(tmp_path, query)
    assert nt.info(_track(), {})["stars"] is None and nt.info(_track(), {})["stars"] == []
    assert nt.info(_track(), {})["w4_snr"] == 6.0
    assert N.NearTrack(tmp_path, query).info(_track(), {})["stars"] == [] and len(calls) == 2
    assert json.loads((tmp_path / N.CACHE).read_text())


def test_a_slow_lookup_runs_in_the_background(tmp_path):
    import threading
    go, calls = threading.Event(), []

    def query(ra, dec, radius):
        calls.append(1)
        go.wait(5)
        return []

    nt = N.NearTrack(tmp_path, query, background=True)
    t = nt.info(_track(), {})  # answers at once, the lookup still running
    assert t["stars"] is None and t["stars_pending"] and t["stars_error"] is None and len(t["frames"]) == 4
    assert nt.info(_track(), {})["stars_pending"]  # asked again while it runs: not looked up twice
    go.set()
    nt._pool.shutdown(wait=True)
    t = nt.info(_track(), {})
    assert t["stars"] == [] and not t["stars_pending"] and len(calls) == 1


def test_review_page_track_for_a_detection_and_a_decoy(tmp_path, monkeypatch):
    monkeypatch.setattr(N, "_allwise", lambda ra, dec, r: [])
    rv, v, ids = _camp(tmp_path)
    rv._near = N.NearTrack(rv.out, lambda ra, dec, r: [])
    (v / "known.json").write_text(json.dumps({"asteroids": []}))
    doc = json.loads((v / "detections.json").read_text())
    for d in doc["detections"]:
        for f in d["frames"]:
            f.update(flux=500.0, flux_err=100.0, z=5.0)
    (v / "detections.json").write_text(json.dumps(doc))
    t = rv.track(ids[30.0])
    assert len(t["frames"]) == 5 and t["crossing"] == [] and t["stars"] == []
    row = dict(rv.candidates("todo")[0], id=-1, decoy=True, in_frame=[True, True, False, True, True])
    with rv.game.gdb:
        rv.game.gdb.execute("INSERT INTO decoys (id, src, row, sheet, made) VALUES (1, ?, ?, 'x.png', 'now')",
                            (row.get("src", 0), json.dumps(row)))
    td = rv.track(-1)
    assert [f["k"] for f in td["frames"]] == [0, 1, 3, 4]  # the frames its sheet shows
    assert "/api/track" in R.PAGE or "api/track" in R.PAGE
