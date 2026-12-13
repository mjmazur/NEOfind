"""Brightness changes within a visit: the trimmed range, the flag, and the epochs summary (no network)."""

import json

from neowise import campaign as C
from neowise import variable as VA


def _det(fluxes, err=100.0, w4=None):
    fr = [{"frame": k, "mjd": 55400.0 + 0.066 * k, "ra_deg": 10.0 + 0.001 * k, "dec_deg": 5.0, "covered": True,
           "used": True, "flux": f, "flux_err": err} for k, f in enumerate(fluxes)]
    d = {"frames": fr}
    if w4:
        d["w4_phot"] = {"frame_flux": w4, "frame_flux_err": [20.0] * len(w4)}
    return d


def test_a_steady_fade_is_measured():  # 245406-like: ~1.8 mag over the visit
    amp, sig, w4 = C.variability(_det([5200, 5000, 2900, 1900, 1100, 820, 990],
                                      w4=[700, 670, 390, 230, 130, 95, 117]))
    assert 1.5 < amp < 2.0 and sig > 20
    assert w4 > 3  # W4 fades the same way on the same two frames


def test_one_bright_frame_does_not_make_a_variable():  # a star or a cosmic ray on the track
    amp, sig, _ = C.variability(_det([1000, 1050, 98000, 980, 1020, 990]))
    assert amp < 0.1


def test_one_faint_frame_does_not_either():  # masked pixels or a star residual
    amp, _, _ = C.variability(_det([1000, 1050, 520, 980, 1020, 990]))
    assert amp < 0.1


def test_too_few_bright_frames_measure_nothing():
    assert C.variability(_det([1000, 1000, 200, 100])) == (None, None, None)  # two at SNR >= 5
    assert C.variability({"frames": []}) == (None, None, None)


def test_fill_variability_and_the_flag(tmp_path):
    out = tmp_path / "camp"
    out.mkdir()
    db = C.connect(out)
    v = out / "v1"
    v.mkdir()
    dets = [_det([5200, 5000, 2900, 1900, 1100, 820, 990]), _det([1000, 1050, 98000, 980, 1020, 990]),
            _det([1000, 1000])]
    (v / "detections.json").write_text(json.dumps({"detections": dets}))
    for i in range(3):
        db.execute("INSERT INTO candidates (visit_dir, det, status, known_name, score) VALUES (?,?,?,?,?)",
                   (str(v), i, "known", f"A{i}", 20.0))
    db.commit()
    assert C.fill_variability(db) == 3
    rows = db.execute("SELECT known_name, var_amp, var_sig FROM candidates ORDER BY det").fetchall()
    assert rows[0]["var_amp"] > 1.5 and rows[1]["var_amp"] < 0.1 and rows[2]["var_amp"] == -1  # -1: none
    assert C.fill_variability(db) == 0  # done once
    flagged = db.execute(f"SELECT known_name FROM candidates WHERE {VA.flagged_sql()}").fetchall()
    assert [r[0] for r in flagged] == ["A0"]


def test_epochs_summary_groups_visits_and_trims():
    rows = [{"mjd": 55404.5 + 0.066 * k, "table": "allsky_4band_p1bs_psd", "r": 2.3, "delta": 2.0, "phase": 26.0,
             "w3mpro": m, "w3snr": 20.0} for k, m in enumerate([7.6, 7.8, 8.4, 9.0, 9.6, 9.9, 9.7, 3.0])]
    rows += [{"mjd": 57210.0 + 0.066 * k, "table": "neowiser_p1bs_psd", "r": 2.4, "delta": 2.1, "phase": 25.0,
              "w2mpro": 14.0 + 0.1 * k, "w2snr": 8.0} for k in range(5)]
    s = VA.epochs_summary({"rows": rows})
    assert [x["n"] for x in s] == [8, 5]
    w3 = s[0]["bands"]["W3"]
    assert w3["full"] > 6 and abs(w3["range"] - (9.7 - 7.6)) < 1e-6  # the 3.0 outlier is trimmed
    assert "W2" in s[1]["bands"] and "W3" not in s[1]["bands"]
    assert "2010-07-" in VA.epochs_text("245406", s)


def test_number_from_a_name():
    assert VA._number("2005 HF5 (245406)") == "245406"
    assert VA._number("Orosei (19224)") == "19224"
    assert VA._number("2016 SR28") is None


def test_epochs_keeps_what_worked_and_retries_failures(tmp_path, monkeypatch):
    calls, fail = [], {55400.5}
    monkeypatch.setattr(VA, "_quadratures", lambda n: [55401.0])
    monkeypatch.setattr(VA, "_horizons", lambda *a, **k: [["2455400.5", "10", "5", "2.3", "0", "2.0", "0", "26"],
                                                      ["2455402.5", "10", "5", "2.3", "0", "2.0", "0", "26"]])

    def piece(number, E, a, b):
        calls.append(a)
        if a in fail:
            raise RuntimeError("IRSA: HTTP Error 503")
        return [{"mjd": a + 0.1, "table": "allsky_4band_p1bs_psd", "w3mpro": 8.0, "w3snr": 20.0}]

    monkeypatch.setattr(VA, "_epoch_piece", piece)
    p = VA.epochs(tmp_path, "245406", days=1.0, log=lambda *a: None)
    d = json.loads(p.read_text())
    assert len(d["rows"]) == 3 and d["failed"] == [[55400.5, 55401.0]]
    calls.clear()
    fail.clear()
    d = json.loads(VA.epochs(tmp_path, "245406", days=1.0, log=lambda *a: None).read_text())
    assert calls == [55400.5] and len(d["rows"]) == 4 and d["failed"] == []


def test_noise_is_taken_out_of_the_range():
    k = VA._noise_k()[12]
    assert 2.0 < k < 3.0  # second-largest minus second-smallest of 12 normals
    a, e = VA.corrected_range(0.30, 30.0, 12)  # per-frame error 0.30/30/sqrt(2) = 0.007 mag: hardly any noise
    assert abs(a - 0.30) < 0.005 and abs(e - 0.00707) < 1e-4
    a, _ = VA.corrected_range(0.10, 1.6, 12)  # sigma ~ k / sqrt(2): what the noise alone gives
    assert a < 0.05
    assert VA.corrected_range(None, 5.0, 12) == (None, None)


def test_epochs_line_counts_repeats():
    big = {"mjd0": 55220.0, "n": 16, "bands": {"W3": {"range": 1.9}}}
    small = {"mjd0": 55405.0, "n": 17, "bands": {"W3": {"range": 0.4}}}
    t = VA.epochs_line({"245406": [big, dict(big, mjd0=55405.0)], "1335": [big, small], "6868": [big]})
    assert "2 have a second visit" in t and "again for 1 ((245406))" in t


def test_epoch_summary_keeps_the_nearest_source_per_frame():
    base = {"table": "neowiser_p1bs_psd", "r": 2.5, "delta": 2.0, "phase": 20.0, "w1mpro": None, "w2snr": 20.0}
    rows = []
    for k in range(5):
        t = 57846.0 + 0.13 * k
        rows.append(dict(base, mjd=t, sep=0.4, w2mpro=13.0 + 0.01 * k))
        rows.append(dict(base, mjd=t, sep=1.5, w2mpro=11.0))  # a star in the same frame, farther away
        rows.append(dict(base, mjd=t + 1e-3, sep=3.5, w2mpro=10.0))  # beyond the match radius
    s = VA.epochs_summary({"rows": rows})
    assert len(s) == 1 and s[0]["n"] == 5 and s[0]["bands"]["W2"]["range"] == 0.02


def test_figures_for_repeats_and_zones(tmp_path):
    def visit(t0, band, mags):
        pts = [(t0 + 0.13 * k, m) for k, m in enumerate(mags)]
        m = sorted(mags)
        return {"mjd0": t0, "mjd1": pts[-1][0], "n": len(mags), "bands": {band: {
            "n": len(m), "median": m[len(m) // 2], "range": round(m[-2] - m[1], 2), "full": m[-1] - m[0], "pts": pts}}}
    big, small = [10, 10.6, 11.4, 11.9, 11.2, 10.4], [10, 10.1, 10.2, 10.1, 10.0]
    ep = {"7": [visit(55300.0, "W3", big), visit(57000.0, "W2", big), visit(58000.0, "W2", small)],
          "8": [visit(55300.0, "W3", big)]}
    assert VA._repeats(ep["7"]) and not VA._repeats(ep["8"])
    assert "(7)" in VA.epochs_line(ep) and "again for 1" in VA.epochs_line(ep)
    assert VA.plot_epochs(ep, tmp_path / "e.png").stat().st_size > 0
    b = {"n": 1, "bins": [{"lo": 1, "hi": 2, "n": 60, "median": 0.1, "q25": 0.05, "q75": 0.2, "over03": 0.1,
                           "over05": 0.05}],
         "by_r": [{"lo": 2.0, "hi": 2.5, "label": "inner belt, r 2.0–2.5 AU",
                   "bins": [{"lo": 1, "hi": 2, "n": 40, "median": 0.1}, {"lo": 2, "hi": 3, "n": 40, "median": 0.12}]}]}
    assert VA.plot_size(b, tmp_path / "s.png").stat().st_size > 0
    assert "inner belt 0.10 to 0.12" in VA._zones_text(b)
