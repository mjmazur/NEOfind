"""Diameters calibrated on NEOWISE: the eta relation and the scale come back from synthetic fits (no network)."""

import math

import numpy as np

from neowise import diameters as DM
from neowise import value as V


def _synthetic(n=400, scale=0.9, c=(0.05, 0.01, -0.08), seed=1):
    """Detections whose W3 flux is that of a body of NEOWISE's diameter x
    ``scale`` with eta from the relation ``c``; NEOWISE's fits (eta fitted)
    at the same epoch."""
    rng = np.random.default_rng(seed)
    dets, fits = [], {}
    for i in range(n):
        D = float(10 ** rng.uniform(0.0, 1.6))
        r, delta = float(rng.uniform(2.0, 3.2)), float(rng.uniform(1.6, 2.8))
        alpha = float(rng.uniform(15, 32))
        eta = DM._eta(c, alpha, D)
        f1 = V.diameter_km(1.0, r, delta, alpha, eta=eta)  # D of a 1 Jy source -> flux of D: (D / f1)^2
        f3 = (D * scale / f1) ** 2
        dets.append({"id": i, "visit_dir": "v", "kid": str(1000 + i), "name": f"A{i}", "v": 17.0, "r": r,
                     "delta": delta, "alpha": alpha, "t": 55400.0, "f3": f3})
        fits[str(1000 + i)] = [[55400.5, D, 0.1, eta, DM.ETA_FITTED, 10, 10, 14.0, "Mas11"]]
    return dets, fits


def test_calibration_recovers_eta_relation_and_scale():
    dets, fits = _synthetic()
    cal = DM.calibrate(dets, fits)
    assert np.allclose(cal["c"], (0.05, 0.01, -0.08), atol=1e-6)
    assert abs(cal["scale"] - 0.9) < 0.01  # flux from a body 0.9 x NEOWISE's size
    rows, sized = DM.objects(dets, cal, fits)
    ratios = [r["D"] / r["nw_D"] for r in rows]
    assert abs(np.median(ratios) - 1.0) < 0.01 and len(sized) == len(dets)


def test_a_fit_far_in_time_is_not_used():
    dets, fits = _synthetic(n=100)
    for v in fits.values():
        v[0][0] = 55600.0  # 200 days away
    cal = DM.calibrate(dets, fits)
    assert cal["c"] is None and cal["scale"] == 1.0 and cal["n_same"] == 0


def test_albedo_from_h():
    dets, fits = _synthetic(n=60)
    rows, _ = DM.objects(dets, DM.calibrate(dets, fits), fits)
    r = rows[0]
    assert math.isclose(r["pV"], (1329.0 / r["D"]) ** 2 * 10 ** (-0.4 * r["H"]))


def test_text_without_data():
    assert "No catalogued asteroid" in DM.text({})


def test_checks_figure(tmp_path):
    d = {"completeness": {DM.ETA_FITTED: [{"lo": 0.5, "hi": 0.7, "n": 40, "ratio": 0.95, "scatter": 0.05}],
                          DM.ETA_FIXED: []},
         "known_wise_frames": {"none": 1, "1-2": 0, "3-4": 1, "5 or more": 8},
         "new_wise_frames": {"none": 5, "1-2": 1, "3-4": 1, "5 or more": 3}}
    assert DM.plot_checks(d, tmp_path / "c.png").stat().st_size > 0
