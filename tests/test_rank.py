"""P(real) beyond the track score (``neowise.rank``): features from how a
detection's signal is spread over its frames, a model learnt from
catalogued asteroids, scrambled copies and the review, and its prior."""
import json
import math

import numpy as np
import pytest

from neowise import campaign as C
from neowise import rank as K

from test_repeats import _write_visit


def _frames(z, flux_err=None):
    fe = flux_err or [100.0] * len(z)
    return [{"frame": k, "covered": True, "used": True, "z": float(x), "flux": float(x) * e, "flux_err": e,
             "mjd": 55400 + 0.07 * k, "ra_deg": 30.0, "dec_deg": 10.0, "in_frame": True}
            for k, (x, e) in enumerate(zip(z, fe))]


def _det(z, flux_err=None, cons=0.5, status="suspect", ra=30.0):
    zs = np.asarray(z, float)
    return {"score": float(zs.sum() / math.sqrt(len(zs))), "detected": True, "n_frames_used": len(zs),
            "n_frames_covered": len(zs), "consistency_p": cons, "ra_deg": ra, "dec_deg": 10.0, "t_ref_mjd": 55400.2,
            "rate_deg_day": 0.25, "pa_deg": 100.0, "mag": 10.0, "status": status, "w4_gate": "pass",
            "frames": _frames(z, flux_err)}


def _real(rng, n=8):  # the same flux on every frame, the same noise
    return list(3.2 + rng.normal(0, 0.7, n))


def _false(rng, n=5):  # one frame carries it; the noise differs from frame to frame
    z = list(rng.normal(0.5, 0.8, n))
    z[int(rng.integers(n))] = 9.0 + rng.normal(0, 1)
    return z, list(100 * (1 + rng.uniform(0, 1.2, n)))


def test_features_measure_how_the_signal_is_spread():
    even = K.features(_det([3.0] * 8), {"noise_alpha": [0.7, 0.8]})
    spike = K.features(_det([0.2, 0.1, 9.0, 0.3, -0.4], [100, 180, 90, 210, 120], cons=1e-5), {})
    assert set(even) == set(K.FEATURES)
    assert even["zmax_frac"] == pytest.approx(1 / 8) and spike["zmax_frac"] > 0.9
    assert even["ferr_cv"] == 0 and spike["ferr_cv"] > 0.2  # the noise along the track
    assert even["evenodd"] == pytest.approx(0) and even["n_neg"] == 0 and spike["n_neg"] == 1
    assert spike["log_cons_p"] == pytest.approx(-5) and even["alpha_med"] == pytest.approx(0.75)
    assert even["zmin_frac"] == pytest.approx(1) and spike["zmin_frac"] < 0
    assert K.features(_det([5.0]), {}) is None  # one frame: nothing to compare
    assert K.threshold({"3": 20, "4": 10, "5+": 9}, 7) == 9 and K.threshold({}, 4) is None


def _examples(rng, n_known=300, n_conf=40, n_disc=40, n_scr=200):
    st = {"noise_alpha": [0.7]}
    cid = iter(range(1, 10 ** 6))
    known = [(next(cid), "known", None, 1.2, K.features(_det(_real(rng)), st)) for _ in range(n_known)]
    conf = [(next(cid), "suspect", "confirmed", 1.1, K.features(_det(_real(rng, 6)), st)) for _ in range(n_conf)]
    disc = [(next(cid), "suspect", "rejected", 1.1, K.features(_det(*_false(rng)), st)) for _ in range(n_disc)]
    pend_r = [(next(cid), "suspect", None, 1.1, K.features(_det(_real(rng, 6)), st)) for _ in range(30)]
    pend_f = [(next(cid), "suspect", None, 1.1, K.features(_det(*_false(rng)), st)) for _ in range(30)]
    false = [(1.0, K.features(_det(*_false(rng)), st)) for _ in range(n_scr)]
    return {"cands": known + conf + disc + pend_r + pend_f, "false": false, "visits_scrambled": 10,
            "false_passing": 0, "visits": 100}, pend_r, pend_f


def test_the_model_tells_real_from_false_and_checks_itself():
    rng = np.random.default_rng(0)
    ex, pend_r, pend_f = _examples(rng)
    m = K.train(ex, log=lambda s: None)
    assert m["checks"]["auc_reviewed_cv"] > 0.9 and m["checks"]["catalogued_above_half"] > 0.9
    assert m["checks"]["auc_scrambled_vs_catalogued"] > 0.9
    pr, pf = K.p_real(m, [c[4] for c in pend_r]), K.p_real(m, [c[4] for c in pend_f])
    assert K.auc(np.r_[np.ones(len(pr)), np.zeros(len(pf))], np.r_[pr, pf]) > 0.9
    assert np.median(pr) > 0.8 and np.median(pf) < 0.2
    # the prior: from the review while few visits have scrambled copies ...
    assert m["prior"] == pytest.approx(41 / 82) and m["prior_from"].startswith("review")
    # ... then from the false ones the copies predict, against the uncatalogued detections of those visits
    ex2 = dict(ex, visits_scrambled=K.MIN_SCRAMBLED_VISITS, false_passing=K.MIN_FALSE_PASSING, unc_scrambled=80)
    assert K.prior(ex2, 140, 40, 40)[0] == pytest.approx(1 - K.MIN_FALSE_PASSING / 80)
    # too few false ones passing: still the review
    assert K.prior(dict(ex2, false_passing=5), 140, 40, 40)[1].startswith("review")


def test_few_scrambled_examples_weigh_little():
    rng = np.random.default_rng(1)
    ex, _, _ = _examples(rng, n_scr=2)
    assert K.train(ex, log=lambda s: None)["checks"]["auc_reviewed_cv"] > 0.9


def test_scrambled_detections_counted_and_kept():
    from neodetect import nullcal
    rng = np.random.default_rng(2)
    thr = {"3": 20.0, "4": 10.0, "5+": 9.0}
    ds = [dict(_det(*_false(rng)), score=s) for s in (9.5, 8.5, 7.0)] + [dict(_det(*_false(rng), ra=31.0), score=12.0)]
    n_pass, kept = K._false([ds], thr, [[31.0, 10.0]], {}, nullcal)
    assert n_pass == 1  # 9.5 passes; 12.0 sits on a veto site
    assert sorted(round(r, 2) for r, _ in kept) == [0.94, 1.06]  # 7.0 is below 0.9 of the threshold


def test_run_scores_the_campaign_and_new_detections(tmp_path):
    rng = np.random.default_rng(3)
    camp = C.Campaign(tmp_path / "camp", C.Settings(hours="0-24", yield_gpu=False, keep_fits=True))
    C.add_fields(camp.db, [(30.0, 10.0, 0.0, 0.0)])
    real = [_det(_real(rng), ra=30 + 0.01 * k) for k in range(30)]
    fake = [_det(*_false(rng), ra=31 + 0.01 * k) for k in range(30)]
    v = _write_visit(camp.out, "r030.000+10.000", real + fake)
    doc = json.loads((v / "detections.json").read_text())
    doc["stats"]["noise_alpha"] = [0.7]
    doc["null_calibration"] = {"thresholds": {"3": 99, "4": 1, "5+": 1}, "veto_sites": [],
                               "copy_detections": [[_det(*_false(rng)) for _ in range(40)]]}
    (v / "detections.json").write_text(json.dumps(doc))
    camp.sql("INSERT INTO visits (dir, field_id, status) VALUES (?, 1, 'searching')", (str(v),))
    camp.record(str(v), 60.0)
    ids = [r[0] for r in camp.sql("SELECT id FROM candidates ORDER BY det")]
    camp.sql("UPDATE candidates SET status='known' WHERE det < 20")  # catalogued: real
    for i in ids[20:25]:
        camp.sql("UPDATE candidates SET verdict='confirmed' WHERE id=?", (i,))
    for i in ids[30:35]:
        camp.sql("UPDATE candidates SET verdict='rejected' WHERE id=?", (i,))
    m = K.run(camp.out, log=lambda s: None)
    assert m["n"]["scrambled"] == 40 and m["n"]["own_copies"] == 1 and m["n"]["visits_scrambled"] == 0
    p = dict(camp.sql("SELECT id, p_real FROM candidates"))
    assert np.mean([p[i] for i in ids[25:30]]) > np.mean([p[i] for i in ids[35:]])  # unreviewed real above false
    assert (camp.out / K.DIR / K.MODEL).exists()
    # a past visit's scrambled copy: its strong detection is its own veto site, but not the search's
    strong = dict(_det(*_false(rng), ra=33.0), score=12.0)
    sc = camp.out / K.DIR / K.SCRAMBLES
    sc.mkdir(parents=True)
    (sc / "x.json").write_text(json.dumps({"visit": str(v), "thresholds": {"3": 99, "4": 99, "5+": 99},
                                           "veto_sites": [[33.0, 10.0]], "copy_detections": [[strong]]}))
    ex = K.examples(camp.out, camp.db, log=lambda s: None)
    assert (ex["visits_scrambled"], ex["false_passing"], ex["unc_scrambled"]) == (1, 1, 40)
    camp.sql("UPDATE candidates SET p_real=NULL WHERE id=?", (ids[-1],))  # found after the model was made
    assert K.score_missing(camp.out, camp.db) == 1 and K.score_missing(camp.out, camp.db) == 0


@pytest.mark.slow
def test_images_measure_real_asteroids_as_points_on_their_track(tmp_path):
    from neodetect import nullcal
    from neodetect.detector import detect
    from neowise import rankimg
    from test_end_to_end import DETECT, _simulate
    seq = _simulate(tmp_path, "ast", 3)
    res = detect(seq, DETECT)
    real = [d for d in res.detections if d["detected"]]
    assert len(real) >= 3
    f = rankimg.measure_all(res.reg, res.pre, real)
    for x in f:
        assert set(x) == set(rankimg.IMAGE_FEATURES)
        assert 0.75 < x["width_ratio"] < 1.35 and x["elong"] < 1.5 and x["half_sep"] < 0.5
        assert abs(x["vfall"]) < 0.08 and abs(x["v0_excess"]) < 0.1 and x["ring_chi"] < 1.5
    # the search's grid again, from the frames on disk and its config
    reg, pre = rankimg.grid(tmp_path / "ast", res.config)
    assert all(a == pytest.approx(b, rel=1e-4, abs=1e-6) for a, b in zip(rankimg.measure_all(reg, pre, real), f))
    # a scrambled copy: as the null calibration makes it, its false detections measured on its own images
    s = K.scrambled_copy(seq, DETECT, seed=0)
    cal = nullcal.self_calibrate(seq, DETECT, n=1, seed=0)
    assert s["thresholds"] == cal["thresholds"] and s["veto_sites"] == cal["veto_sites"]
    assert s["copy_detections"] == cal["copy_detections"]
    assert len(s["image"][0]) == len(s["copy_detections"][0])


def _img(rng, real):
    """Image features: a point source on its track, or not quite."""
    f = {k: float(rng.normal(0, 0.05)) for k in ("vfall", "v0_excess")}
    f.update(psf_chi2=float(rng.uniform(0.3, 0.6)), ring_chi=float(rng.uniform(0.5, 0.7)), static_z=0.3,
             width_ratio=float(rng.normal(1.05, 0.1) if real else rng.normal(1.6, 0.3)),
             elong=float(1 + abs(rng.normal(0, 0.2 if real else 0.8))),
             half_sep=float(abs(rng.normal(0, 0.3 if real else 2.0))))
    return f


def test_an_image_model_where_the_images_were_measured():
    from neowise import rankimg
    rng = np.random.default_rng(4)
    # the frames alike for both: only the images tell them apart
    st = {"noise_alpha": [0.7]}
    cid = iter(range(1, 10 ** 6))

    def cand(status, verdict, real, img=True):
        f = K.features(_det(_real(rng, 6)), st)
        return (next(cid), status, verdict, 1.1, K._with_image(f, _img(rng, real) if img else None))
    ex = {"cands": [cand("known", None, True) for _ in range(200)]
          + [cand("suspect", "confirmed", True) for _ in range(40)] + [cand("suspect", "rejected", False) for _ in range(40)]
          + [cand("suspect", "confirmed", True, False) for _ in range(20)]
          + [cand("suspect", "rejected", False, False) for _ in range(20)],
          "false": [(0.85, K._with_image(K.features(_det(_real(rng, 6)), st), _img(rng, False))) for _ in range(100)]
          + [(0.85, K.features(_det(*_false(rng)), st)) for _ in range(5)],  # below 0.9: not for the frames' model
          "visits_scrambled": 10, "false_passing": 0, "visits": 100}
    m = K.train(ex, log=lambda s: None)
    assert m["n"]["scrambled"] == 0 and m["image"]["n"]["scrambled"] == 100
    assert set(m["image"]["features"]) == set(K.FEATURES) | set(rankimg.IMAGE_FEATURES)
    assert m["image"]["checks"]["auc_reviewed_cv"] > 0.9 > 0.7 > m["image"]["checks_without_images"]["auc_reviewed_cv"]
    real = K._with_image(K.features(_det(_real(rng, 6)), st), _img(rng, True))
    false = K._with_image(K.features(_det(_real(rng, 6)), st), _img(rng, False))
    bare = K.features(_det(_real(rng, 6)), st)  # no images: the frames' model
    p = K.p_real(m, [real, false, bare])
    assert p[0] > 0.8 and p[1] < 0.2 and 0.2 < p[2] < 0.8
    assert K.p_real(m, [bare])[0] == pytest.approx(K.p_real({k: v for k, v in m.items() if k != "image"}, [bare])[0])


def test_the_description_quotes_the_model():
    m = {"features": list(K.FEATURES), "coef": [0.0] + [0.1 * i for i in range(len(K.FEATURES))],
         "prior": 0.93, "prior_from": "scrambled copies of 298 visits: 26 false passing against their 348 uncatalogued",
         "n": {"catalogued": 100, "confirmed": 60, "scrambled": 40, "discarded": 40, "visits_scrambled": 298,
               "own_copies": 5},
         "checks": {"auc_reviewed_cv": 0.88, "auc_scrambled_vs_catalogued": 0.93, "catalogued_above_half": 0.998}}
    text = " ".join(K.describe(m))
    assert "prior 0.93" in text and "judges 60%" in text  # the gap between the two priors is stated
    assert "0.88" in text and "0.93" in text and "99.8%" in text
    assert K.coefficients(m)[0][0] == K.FEATURES[-1]  # the largest first
