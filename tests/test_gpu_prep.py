"""Pixel maps (interpolated WCS) and registration / preprocessing on the GPU."""

from pathlib import Path

import numpy as np
import pytest
from astropy.wcs import WCS

from neodetect import register as R
from neodetect.io import world2pix

TESTDATA = Path(__file__).resolve().parent.parent / "testdata"


def _sip_wcs(ra=150.0, dec=20.0, rot_deg=7.0, n=500):
    """A WISE-like frame: 2.75"/px TAN with a SIP distortion of a few px at the corners."""
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN-SIP", "DEC--TAN-SIP"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [n / 2, n / 2]
    c, s = np.cos(np.radians(rot_deg)), np.sin(np.radians(rot_deg))
    sc = 2.75 / 3600
    w.wcs.cd = [[-sc * c, sc * s], [sc * s, sc * c]]
    from astropy.wcs import Sip
    a = np.zeros((4, 4)); b = np.zeros((4, 4))
    a[2, 0], a[0, 2], a[1, 1], a[3, 0] = 2e-5, -1e-5, 1.5e-5, 2e-8
    b[0, 2], b[2, 0], b[1, 1], b[0, 3] = 1.8e-5, -1.2e-5, 1e-5, -2e-8
    w.sip = Sip(a, b, None, None, w.wcs.crpix)
    w.pixel_shape = (n, n)
    return w


def test_pixel_map_matches_the_exact_map():
    f = _sip_wcs()
    g = WCS(naxis=2)
    g.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    g.wcs.crval = [150.05, 20.02]
    g.wcs.cd = [[-2.75 / 3600, 0], [0, 2.75 / 3600]]
    g.wcs.crpix = [350.0, 340.0]
    gh, gw = 700, 680

    def fn(x, y):
        return world2pix(f, *g.all_pix2world(x, y, 0))
    u, v = R.pixel_map(fn, gh, gw)
    yy, xx = np.mgrid[0:gh, 0:gw]
    eu, ev = fn(xx.ravel().astype(float), yy.ravel().astype(float))
    err = np.hypot(u.ravel() - eu, v.ravel() - ev)
    assert err.max() < 1e-4, err.max()


def test_pixel_map_falls_back_to_exact_where_the_map_jumps():
    def fn(x, y):  # smooth, but with a step (like world2pix's linear fallback far off a frame)
        x, y = np.asarray(x, float), np.asarray(y, float)
        return x + 0.001 * y + np.where(x > 101.3, 3.0, 0.0), y - 0.002 * x
    u, v = R.pixel_map(fn, 120, 200)
    yy, xx = np.mgrid[0:120, 0:200]
    eu, ev = fn(xx, yy)
    assert np.allclose(u, eu, atol=1e-4) and np.allclose(v, ev, atol=1e-4)


def _seq():
    from neodetect.io import load_sequence
    d = TESTDATA / "neowise"
    if not d.exists():
        pytest.skip("test data missing")
    cands = [p for p in sorted(d.rglob("*")) if p.is_dir() and list(p.glob("*-w3-int-1b.fits*"))]
    if not cands:
        pytest.skip("no W3 frames in the test data")
    return load_sequence(str(cands[0]))


def test_gpu_registration_and_preprocessing_match_the_cpu():
    from neodetect import xp as X
    if not X.use_gpu("auto"):
        pytest.skip("no GPU (CuPy) available")
    from neodetect.preprocess import preprocess
    seq = _seq()
    rc, rg = R.register(seq, gpu=False), R.register(seq, gpu=True)
    assert np.array_equal(rc.valid, rg.valid)
    assert rc.n_outlier_px == rg.n_outlier_px
    assert np.allclose(rc.data, rg.data, rtol=1e-5, atol=1e-6 * np.abs(rc.data).max())
    pc, pg = preprocess(rc, gpu=False), preprocess(rc, gpu=True)
    for name in ("psi", "phi", "weight"):
        a, b = getattr(pc, name), getattr(pg, name)
        assert np.abs(a - b).max() <= 1e-5 * np.abs(a).max(), name
    assert np.allclose(pc.alpha, pg.alpha, rtol=1e-5) and np.allclose(pc.calib, pg.calib, rtol=1e-5)


def test_prep_gpu_can_be_switched_off(monkeypatch):
    from neodetect import xp as X
    monkeypatch.setenv(X.PREP_GPU_ENV, "0")
    assert X.use_gpu("auto") is False
    monkeypatch.delenv(X.PREP_GPU_ENV)
    assert X.use_gpu("numpy") is False and X.use_gpu("numba") is False  # only with the GPU stack
