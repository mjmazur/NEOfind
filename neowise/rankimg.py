"""What the images say about a detection (``neowise.rank``, phase 2).

``rank.features`` reads the per-frame numbers the search stores. These
look at the pixels again, on the search's own grid (the visit's W3 FITS,
registered and preprocessed as the search did: the tracks of
``detections.json`` land on the same pixels), for what the per-frame
numbers can't show of a source too faint to see on any one frame:

* ``width_ratio``, ``elong``: an elliptical Gaussian fitted to the stack
  along the track, its size over the PSF's and its axis ratio (a real
  asteroid stacks into the PSF; a cosmic ray is sharper, a star residual
  or a chance alignment of unrelated peaks broader or lopsided);
* ``psf_chi2``, ``ring_chi``: how well the PSF alone fits the stack's core,
  and the scatter around it out to 3 FWHM (junk nearby);
* ``half_sep``: where the stacks of the first and the second half of the
  frames put the source, apart in PSF sigmas (one place for a real one);
* ``vfall``, ``v0_excess``: the score when the velocity is off by what
  moves the end frames one PSF sigma, and with no motion at all, each
  less what a point source on those frames would give (a signal that
  doesn't fade as it should is not a point moving along the track);
* ``static_z``: the brightest static sky under the path (log).

All are measured on W3 alone (the W4 twin is gone after the search) and
none is the score or the motion. ``measure`` works on a search's own
result too: ``rank.scramble_past`` measures its scrambled copies' false
detections the same way."""

import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

IMAGE_FEATURES = ("width_ratio", "elong", "psf_chi2", "ring_chi", "half_sep", "vfall", "v0_excess", "static_z")
IMAGES = "images"  # OUT/rank/images/<visit key>.json
STAMP_FWHM = 3.0  # stamp half-size


def grid(vdir, config: dict):
    """(Registered, Preprocessed) of visit ``vdir``'s W3 frames, as the search
    with ``config`` (its ``detections.json`` ``config``) made them."""
    from neodetect.io import load_sequence
    from neodetect.preprocess import preprocess
    from neodetect.register import register
    seq = load_sequence(str(vdir))
    reg = register(seq, ref=config.get("ref_frame"), region=tuple(config["region"]) if config.get("region") else None,
                   second_pass=config.get("sharp_second_pass", True), streaks=config.get("mask_streaks", True))
    return reg, preprocess(reg, local_noise_px=config.get("local_noise_px", 31))


def _stack(pre, xs, ys, frames, R):
    """Inverse-variance weighted stack of ``frames`` on a (2R+1)^2 stamp
    centred on the track (bilinear): (stack, its weight, x offsets, y offsets)."""
    from scipy.ndimage import map_coordinates
    d = np.arange(-R, R + 1, dtype=float)
    gy, gx = np.meshgrid(d, d, indexing="ij")
    num, W = np.zeros_like(gx), np.zeros_like(gx)
    for k in frames:
        c = np.array([gy.ravel() + ys[k], gx.ravel() + xs[k]])
        ok = (map_coordinates((pre.weight[k] > 0).astype(np.float32), c, order=1, cval=0) > 0.999).reshape(gx.shape)
        r = map_coordinates(pre.resid[k], c, order=1, cval=0).reshape(gx.shape)
        w = np.where(ok, map_coordinates(pre.weight[k], c, order=1, cval=0).reshape(gx.shape), 0.0)
        num += w * r
        W += w
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(W > 0, num / W, 0.0), W, gx, gy


def _gauss(gx, gy, x, y, s1, s2, th):
    c, s = math.cos(th), math.sin(th)
    u = (gx - x) * c + (gy - y) * s
    v = -(gx - x) * s + (gy - y) * c
    return np.exp(-0.5 * (u * u / (s1 * s1) + v * v / (s2 * s2))) / (2 * math.pi * s1 * s2)


def _centre(S, W, gx, gy, sig, R) -> Optional[np.ndarray]:
    """(x, y) of a PSF fitted with free position to a stack."""
    from scipy.optimize import least_squares
    sel = W > 0
    if sel.sum() < 10:
        return None
    sw = np.sqrt(W[sel])

    def res(q):
        return sw * (S[sel] - q[2] * _gauss(gx, gy, q[0], q[1], sig, sig, 0.0)[sel] - q[3])
    try:
        return least_squares(res, [0.0, 0.0, max(float(S[sel].max()), 1e-3) * 2 * math.pi * sig * sig, 0.0],
                             bounds=([-R / 2, -R / 2, -np.inf, -np.inf], [R / 2, R / 2, np.inf, np.inf])).x[:2]
    except ValueError:
        return None


def measure(pre, ev, static_z, det: dict) -> Optional[Dict[str, float]]:
    """``IMAGE_FEATURES`` of detection ``det`` (with its ``grid_track``) on
    preprocessed frames ``pre``; ``ev`` a ``TrackEvaluator`` of ``pre``
    alone; ``static_z`` the static sky's significance
    (``detector._static_significance``). None if it can't be measured."""
    from scipy.optimize import least_squares
    from neodetect.trackfit import Track
    gt, fr = det.get("grid_track"), det.get("frames") or []
    if not gt or len(fr) != pre.n:
        return None
    tr = Track(gt["x0"], gt["y0"], gt["vx_px_day"], gt["vy_px_day"], det["t_ref_mjd"],
               gt.get("ax_px_day2", 0.0), gt.get("ay_px_day2", 0.0))
    U = np.array([bool(f.get("used")) for f in fr])
    if U.sum() < 2:
        return None
    u = np.flatnonzero(U)
    t = pre.times
    xs, ys = tr.position(t)
    sig = float(np.median(pre.psf_sigma_px[U]))
    se = math.sqrt(sig * sig + 1 / 12 + 1 / 6)  # as sampled: pixels, then bilinear interpolation
    fwhm = 2.3548 * sig
    R = int(math.ceil(STAMP_FWHM * fwhm))
    S, W, gx, gy = _stack(pre, xs, ys, u, R)
    rr = np.hypot(gx, gy)
    sel = W > 0
    core = sel & (rr <= 2 * fwhm)
    if core.sum() < 6:
        return None
    m0 = _gauss(gx, gy, 0, 0, se, se, 0)
    X = np.c_[m0[sel], np.ones(sel.sum())]
    w = W[sel]
    try:
        A, b = np.linalg.solve((X * w[:, None]).T @ X, (X * w[:, None]).T @ S[sel])
    except np.linalg.LinAlgError:
        return None
    r = S - (A * m0 + b)
    out = {"psf_chi2": float((W[core] * r[core] ** 2).sum() / max(1, core.sum() - 2))}
    ring = sel & (rr > 2 * fwhm)
    out["ring_chi"] = float(np.sqrt((W[ring] * r[ring] ** 2).mean())) if ring.sum() > 5 else np.nan
    sw = np.sqrt(w)

    def res(q):
        return sw * (S[sel] - q[5] * _gauss(gx, gy, q[0], q[1], math.exp(q[2]), math.exp(q[3]), q[4])[sel] - q[6])
    lo, hi = math.log(0.3 * se), math.log(4 * se)
    try:
        q = least_squares(res, [0, 0, math.log(se), math.log(se), 0, max(A, 1e-3), b],
                          bounds=([-R / 2, -R / 2, lo, lo, -math.pi, 0, -np.inf],
                                  [R / 2, R / 2, hi, hi, math.pi, np.inf, np.inf])).x
        s1, s2 = math.exp(q[2]), math.exp(q[3])
        out["width_ratio"], out["elong"] = math.sqrt(s1 * s2) / se, max(s1, s2) / min(s1, s2)
    except ValueError:
        out["width_ratio"] = out["elong"] = np.nan
    h1, h2 = u[: len(u) // 2], u[len(u) // 2:]
    p1, p2 = _centre(*_stack(pre, xs, ys, h1, R), se, R), _centre(*_stack(pre, xs, ys, h2, R), se, R)
    out["half_sep"] = float(math.hypot(*(p1 - p2)) / se) if p1 is not None and p2 is not None else np.nan
    s = ev.score(tr, used=U)
    if s is None or s.score <= 0:
        return None
    dt = t - tr.t_ref
    den, sk = s.den[U], pre.psf_sigma_px[U]
    dv = sig / max(float(np.max(np.abs(dt[U]))), 1e-3)
    off = [ev.score(Track(tr.x0, tr.y0, tr.vx + ex * dv, tr.vy + ey * dv, tr.t_ref, tr.ax, tr.ay), used=U)
           for ex, ey in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    off = [o.score / s.score for o in off if o is not None]
    g = np.exp(-(dv * dt[U]) ** 2 / (4 * sk ** 2))  # a point source's overlap with itself, off by dv*dt
    out["vfall"] = float(np.mean(off) - (den * g).sum() / den.sum()) if off else np.nan
    x0, y0 = tr.position(tr.t_ref)
    st = ev.score(Track(float(x0), float(y0), 0.0, 0.0, tr.t_ref), used=U)
    vx, vy = tr.velocity(t[U])
    g0 = np.exp(-((vx * dt[U]) ** 2 + (vy * dt[U]) ** 2) / (4 * sk ** 2))
    out["v0_excess"] = float((st.score / s.score if st is not None else 0.0) - (den * g0).sum() / den.sum())
    h, wd = static_z.shape
    zs = [float(static_z[yi - 1:yi + 2, xi - 1:xi + 2].max())
          for xi, yi in ((int(round(xs[k])), int(round(ys[k]))) for k in u) if 1 <= yi < h - 1 and 1 <= xi < wd - 1]
    out["static_z"] = math.log10(1 + max(0.0, max(zs))) if zs else np.nan
    return out


def measure_all(reg, pre, detections: List[dict], log=None) -> List[Optional[Dict[str, float]]]:
    """``measure`` of each of ``detections`` (None where it can't)."""
    from neodetect.detector import _static_significance
    from neodetect.trackfit import TrackEvaluator
    ev = TrackEvaluator(pre, min_frames=1)  # pre's own band: no companion
    sz = _static_significance(reg)
    out = []
    for i, d in enumerate(detections):
        try:
            out.append(measure(pre, ev, sz, d))
        except Exception as e:  # one odd track must not lose the visit's others
            if log:
                log(f"rankimg: detection {i}: {type(e).__name__}: {e}")
            out.append(None)
    return out


def key(vdir) -> str:
    p = Path(vdir)
    return f"{p.parent.name}_{p.name}"


def has_fits(vdir) -> bool:
    return next(Path(vdir).glob("*-w3-int-*.fits*"), None) is not None


def visit(out, vdir, log=None) -> Path:
    """Measure every detection of visit ``vdir`` into ``OUT/rank/images``."""
    from . import rank
    V = Path(vdir)
    doc = json.loads((V / "detections.json").read_text())
    t0 = time.time()
    reg, pre = grid(V, doc.get("config") or {})
    f = measure_all(reg, pre, doc["detections"], log)
    dest = Path(out) / rank.DIR / IMAGES / f"{key(V)}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_text(json.dumps({"visit": str(V), "made": datetime.now().isoformat(timespec="seconds"),
                               "n_detections": len(doc["detections"]), "s": round(time.time() - t0, 1),
                               "features": [None if x is None else {k: (None if not np.isfinite(v) else round(v, 5))
                                                                    for k, v in x.items()} for x in f]}))
    tmp.replace(dest)
    return dest


def load(out, vdir) -> Optional[List[Optional[dict]]]:
    """A visit's measured features, per detection (None: not measured)."""
    from . import rank
    try:
        doc = json.loads((Path(out) / rank.DIR / IMAGES / f"{key(vdir)}.json").read_text())
    except (OSError, ValueError):
        return None
    return [None if x is None else {k: (np.nan if v is None else v) for k, v in x.items()} for x in doc["features"]]


def todo(out, db) -> List[str]:
    """Visits with candidates, their W3 FITS still here and not measured
    (or measured before their detections changed): the uncatalogued ones' first."""
    from . import rank
    d = Path(out) / rank.DIR / IMAGES
    rows = db.execute("SELECT visit_dir, MAX(status != 'known') FROM candidates GROUP BY visit_dir").fetchall()
    vs = []
    for v, unc in rows:
        p = d / f"{key(v)}.json"
        if p.exists() and p.stat().st_mtime >= (Path(v) / "detections.json").stat().st_mtime:
            continue
        if has_fits(v):
            vs.append((-int(unc or 0), v))
    return [v for _, v in sorted(vs)]


def _one(args):
    out, v, threads = args
    t = time.time()
    try:
        visit(out, v)
        return v, time.time() - t, None
    except Exception as e:  # FITS deleted meanwhile: skip it
        return v, time.time() - t, f"{type(e).__name__}: {e}"


THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS")


def _init():
    try:
        os.nice(19)
    except OSError:
        pass


def collect(out, db, workers: int = 4, threads: int = 4, limit: Optional[int] = None, log=print) -> int:
    """Measure the visits of ``todo``, ``workers`` processes at a time on the
    CPU at the lowest priority; how many measured."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    vs = todo(out, db)[:limit]
    if not vs:
        return 0
    log(f"rankimg: measuring the detections of {len(vs)} visits, {workers} at a time")
    made, t0 = 0, time.time()
    saved = {k: os.environ.get(k) for k in THREAD_VARS}
    os.environ.update({k: str(threads) for k in THREAD_VARS})  # spawned workers read them as numpy loads
    try:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init) as ex:
            for k, (v, sec, err) in enumerate(ex.map(_one, [(str(out), v, threads) for v in vs]), 1):
                made += err is None
                if err or k % 25 == 0 or k == len(vs):
                    log(f"rankimg: {k}/{len(vs)} {Path(v).parent.name}/{Path(v).name}: "
                        + (f"{sec:.0f} s" if err is None else f"skipped ({err})")
                        + f"; {made} measured in {(time.time() - t0) / 3600:.1f} h")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return made
