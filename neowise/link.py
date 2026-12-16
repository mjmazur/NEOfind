"""Linking detections of one object months apart.

``repeats`` groups the detections of an object found again within a few
days. WISE sees a main-belt asteroid again five to seven months later,
when it next comes to ~90 deg from the Sun, and a straight line carries
nothing that far. Each tracklet (a detection, its repeats merged) is a
one-day arc: its orbit is undetermined along two directions, distance and
radial speed (``orbit.ranging``). Its cloud of possible orbits, carried
to a later tracklet's time, covers a two-dimensional region of the sky;
the later tracklet must lie inside that region *and* move at the rate the
cloud predicts there. That rate test is what makes a chance pairing rare.

1. ``cloud``: a coarse ranging grid (``GRID``) for each tracklet, the
   nodes that fit it (within ``DCHI`` of the best, bound to the Sun).
2. ``candidates``: the grid carried to each later tracklet's time with an
   exact two-body step (``kepler``); the grid cells whose predicted
   positions enclose the tracklet give, by interpolation, the predicted
   rate there and a starting orbit. Kept when the rates agree to
   ``RATE_TOL``.
3. ``fit_link``: one orbit fitted to all the positions of the tracklets
   together (least squares, two-body, light time). The planets, Jupiter
   above all, move a main-belt asteroid by up to tens of arcsec over
   months, so each tracklet after the first has a free offset with a
   Gaussian prior of ``PERTURB_ARCSEC`` per 100 days apart.

``validate`` runs the same on catalogued asteroids, as if they were not:
the share of true pairs found and the false links among all the pairs
tried, against ``CHI2_MAX``. Nothing here talks to an outside service.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import orbit as O

GM, C_AU_DAY = O.GM, O.C_AU_DAY
TDB_UTC = 66.184 / 86400.0  # 2010: 32.184 s + 34 leap seconds
MIN_DT, MAX_DT = 3.0, 250.0  # days: closer ones are repeats (``repeats.MAX_DT_DAYS``)
GRID = (60, 31)  # rho x rho_dot nodes for the candidate stage
RHO = (0.01, 6.0)  # AU
DCHI = 25.0  # nodes within this of the best chi2 (scaled to the fit)
RATE_TOL = 120.0  # arcsec/day: candidate stage, generous (the grid is coarse)
PERTURB_ARCSEC = 30.0  # per 100 days: prior width of a later tracklet's offset (planets)
CHI2_MAX = 3.0  # accepted: chi2 per degree of freedom of the joint fit
MIN_OBS = 4
TRACK_SIG = 1.5  # arcsec: a stacked track's position in one frame (centroids differ by ~1" at score 8-12)
# The brightness check (``brightness``): defaults until ``validate`` calibrates them on true pairs
BRIGHT_CAL = {"size_sig": 0.15, "colour_off": 0.0, "colour_sig": 0.15}
BRIGHT_Z = 3.0  # a link fails when a size or colour mismatch is beyond this many sigma
COLOUR_SNR = 3.0  # W4 measured at least this well for the colour to count
COLOUR_MIN_GAP = 10.0  # days: below this the orbit's distance from the Sun is too loose for the colour test
RUN_CANDS = "link_run_candidates.json"  # the run's candidate pairs, to re-test without searching again
GAPS = ((3.0, 10.0), (10.0, 100.0), (100.0, 250.0))  # days: false links counted by gap
LINKS = "links.json"
VALIDATION, VAL_CANDS = "link_validation.json", "link_validation_candidates.json"


# ------------------------------------------------------------- two-body

def kepler(r0, v0, dt):
    """Two-body states at ``dt`` (days; array (M,)) from states (N,3), bound
    orbits only: (R, V), each (N, M, 3); NaN where unbound."""
    r0, v0 = np.asarray(r0, float), np.asarray(v0, float)
    dt = np.atleast_1d(np.asarray(dt, float))
    rn = np.linalg.norm(r0, axis=1)[:, None]
    v2 = (v0 * v0).sum(1)[:, None]
    sig0 = ((r0 * v0).sum(1) / math.sqrt(GM))[:, None]
    alpha = 2.0 / rn - v2 / GM  # 1/a
    bad = alpha <= 0
    alpha = np.where(bad, 1.0, alpha)
    a = 1.0 / alpha
    n = np.sqrt(GM * alpha ** 3)
    Md = n * dt[None, :]
    c1, c2 = 1.0 - rn * alpha, sig0 * np.sqrt(alpha)
    x = Md.copy()
    for _ in range(40):
        sx, cx = np.sin(x), np.cos(x)
        F = x - c1 * sx + c2 * (1 - cx) - Md
        dF = 1 - c1 * cx + c2 * sx
        step = np.clip(F / dF, -1.0, 1.0)
        x = x - step
        if np.max(np.abs(step)) < 1e-12:
            break
    sx, cx = np.sin(x), np.cos(x)
    r = a + (rn - a) * cx + sig0 * np.sqrt(a) * sx
    f = 1 - a / rn * (1 - cx)
    g = dt[None, :] - (x - sx) / n
    fd = -np.sqrt(GM * a) * sx / (r * rn)
    gd = 1 - a / r * (1 - cx)
    R = f[..., None] * r0[:, None, :] + g[..., None] * v0[:, None, :]
    V = fd[..., None] * r0[:, None, :] + gd[..., None] * v0[:, None, :]
    R[np.broadcast_to(bad, f.shape)] = np.nan
    V[np.broadcast_to(bad, f.shape)] = np.nan
    return R, V


# ------------------------------------------------------------- tracklets

def _attributable(obs):
    """A tracklet at its mean time: direction ``u`` and the tangent basis
    (e1 east, e2 north), its rate there (deg/day, (2,)) and the rate's
    error, and the spacecraft's position and velocity then (a quadratic
    through the frames, as ``orbit.ranging``)."""
    t = np.array([o["mjd"] for o in obs]) + TDB_UTC
    t0 = float(t.mean())
    dt = t - t0
    u = O._unit(np.array([o["ra"] for o in obs]), np.array([o["dec"] for o in obs]))
    um = u.mean(0)
    um /= np.linalg.norm(um)
    ra0, de0 = math.atan2(um[1], um[0]), math.asin(um[2])
    e1 = np.array([-math.sin(ra0), math.cos(ra0), 0.0])
    e2 = np.array([-math.sin(de0) * math.cos(ra0), -math.sin(de0) * math.sin(ra0), math.cos(de0)])
    den = u @ um
    x, y = (u @ e1) / den, (u @ e2) / den
    sig = np.radians(np.array([o["sig"] for o in obs]) / 3600.0)
    deg = 2 if np.ptp(dt) > 0.3 and len(obs) >= 5 else 1
    A = np.vander(dt, deg + 1, increasing=True) / sig[:, None]
    cov = np.linalg.pinv(A.T @ A)
    bx = cov @ A.T @ (x / sig)
    by = cov @ A.T @ (y / sig)
    pos = um + bx[0] * e1 + by[0] * e2
    pos /= np.linalg.norm(pos)
    Ob = np.array([o["obs"] for o in obs])
    co, *_ = np.linalg.lstsq(np.vander(dt, 3, increasing=True), Ob, rcond=None)
    return {"t0": t0, "u": pos, "e1": e1, "e2": e2, "rate": np.degrees([bx[1], by[1]]),
            "rate_err": np.degrees(np.sqrt(np.diag(cov))[1]) * np.ones(2), "O": co[0], "Od": co[1]}


def tracklets(db, where: str = "1", args=(), min_obs: int = MIN_OBS) -> list:
    """The tracklets of the detections matching ``where`` (repeats merged,
    a position on an exposure two visits share counted once): dicts with
    "key" (the first id), "ids", "name" (the catalogue's, for the tests
    only), "obs" (per-frame astrometry with the spacecraft position)."""
    rows = [dict(r) for r in db.execute(
        f"SELECT id, visit_dir, det, grp, status, known_name FROM candidates WHERE {where}", args)]
    by_visit = defaultdict(list)
    for r in rows:
        by_visit[r["visit_dir"]].append(r)
    groups = defaultdict(lambda: {"ids": [], "by_exp": {}, "names": set(), "phot": []})
    for vd, rs in by_visit.items():
        try:
            doc = json.loads((Path(vd) / "detections.json").read_text())
        except (OSError, ValueError):
            continue
        meta = doc["frames"]
        for r in rs:
            if r["det"] >= len(doc["detections"]):
                continue
            d = doc["detections"][r["det"]]
            g = groups[("g", r["grp"]) if r["grp"] is not None else ("i", r["id"])]
            g["ids"].append(r["id"])
            if r["known_name"] and r["status"] == "known":
                g["names"].add(r["known_name"])
            ph = _phot(d)
            if ph:
                g["phot"].append(ph)
            for o in _positions(d, meta, min_obs):
                k = O.exposure_key(meta[o["frame"]]["path"])
                if k not in g["by_exp"] or o["sig"] < g["by_exp"][k]["sig"]:
                    g["by_exp"][k] = {**o, "obs": meta[o["frame"]]["sun2sc"]}
    out = []
    for g in groups.values():
        obs = sorted(g["by_exp"].values(), key=lambda o: o["mjd"])
        if len(obs) < min_obs:
            continue
        tr = {"key": min(g["ids"]), "ids": sorted(g["ids"]), "name": next(iter(g["names"])) if len(g["names"]) == 1
              else None, "obs": obs, "from_track": sum(bool(o.get("track")) for o in obs),
              "phot": _combine_phot(g["phot"])}
        tr.update(_attributable(obs))
        out.append(tr)
    return sorted(out, key=lambda t: t["t0"])


def _finite(x) -> bool:
    return x is not None and x == x and abs(x) != math.inf


def _positions(d: dict, meta: list, min_obs: int = MIN_OBS) -> list:
    """A detection's positions: its astrometry (a PSF fit per frame); when
    fewer than ``min_obs`` frames gave one (a faint object), also the
    stacked track's positions on the other frames the search used, with an
    error of ``TRACK_SIG`` arcsec."""
    ast = [o for o in d.get("astrometry") or [] if o["frame"] < len(meta) and "sun2sc" in meta[o["frame"]]]
    if len(ast) >= min_obs:
        return ast
    have = {o["frame"] for o in ast}
    for f in d.get("frames") or []:
        k = f.get("frame")
        if (k is None or k in have or not f.get("used") or not f.get("in_frame") or k >= len(meta)
                or "sun2sc" not in meta[k] or not _finite(f.get("ra_deg")) or not _finite(f.get("dec_deg"))):
            continue
        ast.append({"frame": k, "mjd": f["mjd"], "ra": f["ra_deg"], "dec": f["dec_deg"], "sig": TRACK_SIG,
                    "track": True})
    return ast


def _phot(d: dict):
    """A detection's thermal fluxes (Jy): W3 from its magnitude on this
    search's scale, W4 from the gate's forced photometry, as ``orbit.fit_obs``:
    (f3, e3, f4, e4), f4 and e4 None without W4."""
    if d.get("mag") is None:
        return None
    f3 = O.to_jy(d["mag"], "3")
    sc = d.get("score")
    e3 = f3 * max(1.0 / sc if sc and sc > 0 else 0.1, 0.03)
    p4 = d.get("w4_phot") or {}
    f4 = e4 = None
    if _finite(p4.get("flux")) and p4.get("flux_err") and p4.get("magzp") is not None:
        jy = O.F0_JY["4"] * 10 ** (-0.4 * p4["magzp"])
        f4, e4 = p4["flux"] * jy, p4["flux_err"] * jy
    return (f3, e3, f4, e4)


def _combine_phot(ph: list):
    """A tracklet's fluxes: the mean over its detections (repeats a few
    days apart; the geometry barely changes): f3, e3, f4, e4 (Jy)."""
    if not ph:
        return None
    f3 = float(np.mean([p[0] for p in ph]))
    e3 = float(math.sqrt(sum(p[1] ** 2 for p in ph)) / len(ph))
    w4 = [p for p in ph if p[2] is not None]
    if not w4:
        return {"f3": f3, "e3": e3, "f4": None, "e4": None}
    return {"f3": f3, "e3": e3, "f4": float(np.mean([p[2] for p in w4])),
            "e4": float(math.sqrt(sum(p[3] ** 2 for p in w4)) / len(w4))}


# ------------------------------------------------------------- the cloud

def cloud(tr: dict) -> dict | None:
    """The orbits that fit tracklet ``tr`` on a coarse grid: states at its
    time (TDB) and which nodes count (``DCHI``, bound)."""
    rg = O.ranging(tr["obs"], n_rho=GRID[0], n_rhod=GRID[1], rho_min=RHO[0], rho_max=RHO[1])
    if not math.isfinite(rg["chi2_min"]):
        return None
    m = rg["ok"] & ((rg["chi2"] - rg["chi2_min"]) / rg["chi2_scale"] < DCHI)
    return {"t0": rg["t0_tdb"], "r0": rg["r0"], "v0": rg["v0"], "mask": m}


def _predict(cl, Bs):
    """The cloud's predicted direction and rate at each later tracklet's
    time, in its tangent plane: x, y (rad), rx, ry (deg/day), each
    (n_rho, n_rhod, M), and a validity mask."""
    tB = np.array([b["t0"] for b in Bs])
    R, V = kepler(cl["r0"], cl["v0"], tB - cl["t0"])
    Ob = np.array([b["O"] for b in Bs])[None]
    Od = np.array([b["Od"] for b in Bs])[None]
    d = R - Ob
    tau = np.linalg.norm(d, axis=-1, keepdims=True) / C_AU_DAY
    d = d - V * tau
    dist = np.linalg.norm(d, axis=-1, keepdims=True)
    u = d / dist
    ub, e1, e2 = (np.array([b[k] for b in Bs])[None] for k in ("u", "e1", "e2"))
    den = (u * ub).sum(-1)
    x, y = (u * e1).sum(-1) / den, (u * e2).sum(-1) / den
    w = V - Od
    du = (w - u * (u * w).sum(-1, keepdims=True)) / dist
    rx, ry = np.degrees((du * e1).sum(-1)), np.degrees((du * e2).sum(-1))
    ok = cl["mask"][:, None] & (den > 0.2) & np.isfinite(x)
    sh = GRID + (len(Bs),)
    return [a.reshape(sh) for a in (x, y, rx, ry, ok)]


def candidates(A: dict, cl: dict, Bs: list) -> list:
    """The later tracklets ``Bs`` that lie in ``A``'s predicted region and
    move as predicted there: (index in Bs, starting state (r, v) at A's
    time, rate mismatch in arcsec/day)."""
    x, y, rx, ry, ok = _predict(cl, Bs)
    r0 = cl["r0"].reshape(GRID + (3,))
    v0 = cl["v0"].reshape(GRID + (3,))
    out = []
    corners = [((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))]
    n0, n1 = GRID
    for tri in corners:
        (a0, a1), (b0, b1), (c0, c1) = tri
        sa = np.s_[a0:n0 - 1 + a0, a1:n1 - 1 + a1]
        sb = np.s_[b0:n0 - 1 + b0, b1:n1 - 1 + b1]
        sc = np.s_[c0:n0 - 1 + c0, c1:n1 - 1 + c1]
        xa, ya, xb, yb, xc, yc = x[sa], y[sa], x[sb], y[sb], x[sc], y[sc]
        den = (yb - yc) * (xa - xc) + (xc - xb) * (ya - yc)
        with np.errstate(divide="ignore", invalid="ignore"):
            la = ((yb - yc) * (0 - xc) + (xc - xb) * (0 - yc)) / den
            lb = ((yc - ya) * (0 - xc) + (xa - xc) * (0 - yc)) / den
        lc = 1 - la - lb
        inside = ok[sa] & ok[sb] & ok[sc] & (la >= 0) & (lb >= 0) & (lc >= 0) & np.isfinite(den) & (den != 0)
        for i, j, m in zip(*np.nonzero(inside)):
            wa, wb, wc = la[i, j, m], lb[i, j, m], lc[i, j, m]
            pr = np.array([wa * rx[sa][i, j, m] + wb * rx[sb][i, j, m] + wc * rx[sc][i, j, m],
                           wa * ry[sa][i, j, m] + wb * ry[sb][i, j, m] + wc * ry[sc][i, j, m]])
            mis = float(np.hypot(*(pr - Bs[m]["rate"]))) * 3600.0
            if mis > RATE_TOL:
                continue
            ia, ib, ic = (i + a0, j + a1), (i + b0, j + b1), (i + c0, j + c1)
            rs = wa * r0[ia] + wb * r0[ib] + wc * r0[ic]
            vs = wa * v0[ia] + wb * v0[ib] + wc * v0[ic]
            out.append((int(m), rs, vs, mis))
    best = {}
    for m, rs, vs, mis in out:  # one start per pair: the best rate match
        if m not in best or mis < best[m][3]:
            best[m] = (m, rs, vs, mis)
    return list(best.values())


# ------------------------------------------------------------- the joint fit

def fit_link(trs: list, r0, v0, t_ref: float) -> dict:
    """One orbit through all the positions of tracklets ``trs`` (the first
    is the reference, at ``t_ref``, TDB), from the state (r0, v0); each
    later tracklet has an offset with a prior of ``PERTURB_ARCSEC`` per
    100 days. chi2, dof, chi2 per dof, elements, offsets (arcsec) and each
    tracklet's rms (arcsec)."""
    from scipy.optimize import least_squares
    obs = [(k, o) for k, tr in enumerate(trs) for o in tr["obs"]]
    t = np.array([o["mjd"] for _, o in obs]) + TDB_UTC - t_ref
    Ob = np.array([o["obs"] for _, o in obs])
    a, dl = np.radians([o["ra"] for _, o in obs]), np.radians([o["dec"] for _, o in obs])
    e_ra = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
    e_de = np.stack([-np.sin(dl) * np.cos(a), -np.sin(dl) * np.sin(a), np.cos(dl)], -1)
    uo = O._unit(np.degrees(a), np.degrees(dl))
    sig = np.array([o["sig"] for _, o in obs])
    kk = np.array([k for k, _ in obs])
    nt = len(trs)
    pw = np.array([max(PERTURB_ARCSEC * abs(tr["t0"] - t_ref) / 100.0, 1.0) for tr in trs])
    rad = 180 / math.pi * 3600

    def resid(p):
        R, V = kepler(p[None, :3], p[None, 3:6], t)
        R, V = R[0], V[0]
        d = R - Ob
        d = d - V * (np.linalg.norm(d, axis=1, keepdims=True) / C_AU_DAY)
        u = d / np.linalg.norm(d, axis=1, keepdims=True)
        off = np.concatenate([[0.0, 0.0], p[6:]]).reshape(nt, 2)
        rx = ((u - uo) * e_ra).sum(1) * rad - off[kk, 0]
        ry = ((u - uo) * e_de).sum(1) * rad - off[kk, 1]
        r = np.concatenate([rx / sig, ry / sig, p[6:] / np.repeat(pw[1:], 2)])
        return np.where(np.isfinite(r), r, 1e6)

    p0 = np.concatenate([r0, v0, np.zeros(2 * (nt - 1))])
    scale = np.concatenate([[1e-3] * 3, [1e-5] * 3, [1.0] * (2 * (nt - 1))])
    try:
        s = least_squares(resid, p0, x_scale=scale, method="lm", max_nfev=400)
    except Exception:
        return {"chi2": math.inf, "dof": 1, "chi2_dof": math.inf}
    r = s.fun
    chi2 = float((r ** 2).sum())
    dof = max(2 * len(obs) - 6, 1)
    el = O.elements(s.x[None, :3], s.x[None, 3:6])
    n = len(obs)
    res2 = (r[:n] * sig) ** 2 + (r[n:2 * n] * sig) ** 2
    rms = [round(float(np.sqrt(res2[kk == k].mean())), 2) for k in range(nt)]
    return {"chi2": round(chi2, 2), "dof": dof, "chi2_dof": round(chi2 / dof, 3),
            "elements": {k: round(float(v[0]), 5) for k, v in el.items()},
            "offsets": [round(float(x), 2) for x in s.x[6:]], "rms": rms,
            "state": [float(x) for x in s.x[:6]], "t_ref": t_ref}


# ------------------------------------------------------------- brightness

def geometry(trs: list, fit: dict) -> list:
    """Each tracklet's distances from the Sun (r) and from WISE (delta),
    AU, and phase angle (deg) on the fitted orbit."""
    st = np.array(fit["state"])
    R, _ = kepler(st[None, :3], st[None, 3:], np.array([tr["t0"] - fit["t_ref"] for tr in trs]))
    out = []
    for k, tr in enumerate(trs):
        r = R[0, k]
        d = np.asarray(tr["O"]) - r
        rn, dn = float(np.linalg.norm(r)), float(np.linalg.norm(d))
        ca = float(-r @ d) / (rn * dn) if rn > 0 and dn > 0 else 1.0
        out.append((rn, dn, math.degrees(math.acos(max(-1.0, min(1.0, ca))))))
    return out


def brightness_raw(trs: list, fit: dict) -> list:
    """Per tracklet, on the fitted orbit: r, delta, phase, the NEATM
    diameter from its W3 flux (``value.diameter_km``) and its error in
    ln D; where W4 is measured (``COLOUR_SNR``), the colour residual
    ln[(F3/F4) / NEATM's F3/F4 at that r and phase] and its error."""
    from . import value as V
    if not fit.get("state"):
        return []
    out = []
    for tr, (r, dl, al) in zip(trs, geometry(trs, fit)):
        p = tr.get("phot") or {}
        x = {"r": round(r, 4), "delta": round(dl, 4), "alpha": round(al, 2), "lnD": None, "lnD_err": None,
             "colour": None, "colour_err": None}
        f3, e3 = p.get("f3"), p.get("e3")
        if f3 and f3 > 0 and math.isfinite(r):
            D = V.diameter_km(f3, r, dl, min(al, 150.0))
            if D:
                x["lnD"], x["lnD_err"] = round(math.log(D), 4), round(0.5 * e3 / f3, 4)
            f4, e4 = p.get("f4"), p.get("e4")
            if f4 and e4 and f4 > COLOUR_SNR * e4:
                m = O.RED_SOURCE * float(np.ravel(O.thermal_ratio(np.array([r]), math.radians(min(al, 150.0)),
                                                                   V.eta_default(al)))[0])
                x["colour"] = round(math.log(f3 / f4 / m), 4)
                x["colour_err"] = round(math.hypot(e3 / f3, e4 / f4), 4)
        out.append(x)
    return out


def brightness_z(raw: list, cal: dict | None = None, dt: float | None = None) -> dict:
    """The size and colour tests from ``brightness_raw``: z_size, the
    largest difference in ln D between two of the tracklets over its sigma
    (rotation and beaming, ``size_sig`` per tracklet, plus the flux
    errors); z_colour, the largest colour residual (less ``colour_off``)
    over its sigma (``colour_sig`` plus the errors); ok when neither is
    beyond ``BRIGHT_Z``. None where untestable. Over a gap ``dt`` shorter
    than ``COLOUR_MIN_GAP`` days the orbit fixes the distance from the Sun
    too loosely for the colour to test the link: z_colour is reported but
    not used (``colour_tested`` False)."""
    c = {**BRIGHT_CAL, **(cal or {})}
    D = [(x["lnD"], x["lnD_err"]) for x in raw if x.get("lnD") is not None]
    zs = None
    for i in range(len(D)):
        for j in range(i + 1, len(D)):
            z = abs(D[i][0] - D[j][0]) / math.sqrt(2 * c["size_sig"] ** 2 + D[i][1] ** 2 + D[j][1] ** 2)
            zs = z if zs is None else max(zs, z)
    zc = None
    for x in raw:
        if x.get("colour") is not None:
            z = abs(x["colour"] - c["colour_off"]) / math.hypot(c["colour_sig"], x["colour_err"])
            zc = z if zc is None else max(zc, z)
    tested = dt is None or abs(dt) >= COLOUR_MIN_GAP
    ok = (zs is None or zs <= BRIGHT_Z) and (zc is None or zc <= BRIGHT_Z or not tested)
    return {"z_size": None if zs is None else round(zs, 2), "z_colour": None if zc is None else round(zc, 2),
            "colour_tested": tested, "ok": ok}


def _colour_tested_only(raw: list, dt: float) -> list:
    """``raw`` without the colours when the gap is too short to test them
    (so they don't enter the colour calibration)."""
    return raw if abs(dt) >= COLOUR_MIN_GAP else [{**x, "colour": None, "colour_err": None} for x in raw]


def _robust_sig(v) -> float:
    v = np.asarray(v, float)
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else float("nan")


def calibrate_brightness(raws: list) -> dict:
    """``BRIGHT_CAL`` from true links' ``brightness_raw``: the scatter of
    ln D between two tracklets of one asteroid (per tracklet, less the
    flux errors), and the colour residuals' median and scatter."""
    dd, de, cc, ce = [], [], [], []
    for raw in raws:
        D = [x for x in raw if x.get("lnD") is not None]
        if len(D) >= 2:
            dd.append(D[1]["lnD"] - D[0]["lnD"])
            de.append(D[0]["lnD_err"] ** 2 + D[1]["lnD_err"] ** 2)
        for x in raw:
            if x.get("colour") is not None:
                cc.append(x["colour"])
                ce.append(x["colour_err"] ** 2)
    cal = dict(BRIGHT_CAL)
    if len(dd) >= 20:
        cal["size_sig"] = round(math.sqrt(max(_robust_sig(dd) ** 2 - float(np.median(de)), 0.03 ** 2) / 2), 4)
    if len(cc) >= 20:
        cal["colour_off"] = round(float(np.median(cc)), 4)
        cal["colour_sig"] = round(math.sqrt(max(_robust_sig(cc) ** 2 - float(np.median(ce)), 0.03 ** 2)), 4)
    cal["n_size"], cal["n_colour"] = len(dd), len(cc)
    return cal


def load_calibration(out) -> dict:
    """The brightness calibration ``validate`` saved, else the defaults."""
    try:
        return {**BRIGHT_CAL, **json.loads((Path(out) / VALIDATION).read_text()).get("brightness_cal", {})}
    except (OSError, ValueError):
        return dict(BRIGHT_CAL)


# ------------------------------------------------------------- the search

_POOL = None


def _work(i):
    """Candidates and joint fits of tracklet i with every later one."""
    trs, clouds = _POOL
    A, cl = trs[i], clouds[i]
    if cl is None:
        return []
    later = [j for j in range(i + 1, len(trs)) if MIN_DT < trs[j]["t0"] - A["t0"] <= MAX_DT
             and clouds[j] is not None]
    out = []
    for c in range(0, len(later), 400):
        js = later[c:c + 400]
        for m, rs, vs, mis in candidates(A, cl, [trs[j] for j in js]):
            j = js[m]
            f = fit_link([A, trs[j]], rs, vs, cl["t0"])
            out.append({"a": i, "b": j, "rate_mis": round(mis, 1), **{k: f[k] for k in ("chi2", "dof", "chi2_dof")},
                        "fit": f, "bright": brightness_raw([A, trs[j]], f) if f["chi2_dof"] <= 30 else []})
    return out


def _cloud_work(i):
    try:
        return cloud(_POOL[0][i])
    except Exception:
        return None


def search(trs: list, workers: int = 8, log=print) -> list:
    """Every tracklet with every later one: the candidate pairs and their
    joint fits (``fit_link``)."""
    global _POOL
    from multiprocessing import get_context
    _POOL = (trs, [None] * len(trs))
    t = time.time()
    with get_context("fork").Pool(workers) as p:
        clouds = p.map(_cloud_work, range(len(trs)), chunksize=8)
    log(f"link: clouds of {len(trs)} tracklets in {time.time() - t:.0f} s "
        f"({sum(c is not None for c in clouds)} usable)")
    _POOL = (trs, clouds)
    t = time.time()
    res = []
    with get_context("fork").Pool(workers) as p:
        for k, r in enumerate(p.imap_unordered(_work, range(len(trs)), chunksize=4)):
            res += r
            if k and k % 500 == 0:
                log(f"link: {k} of {len(trs)} tracklets searched, {len(res)} candidate pairs, "
                    f"{time.time() - t:.0f} s")
    log(f"link: {len(res)} candidate pairs in {time.time() - t:.0f} s")
    return res


def _pairs_tried(trs, lo: float = MIN_DT, hi: float = MAX_DT) -> int:
    t = np.array([tr["t0"] for tr in trs])
    d = t[None, :] - t[:, None]
    return int(((d > lo) & (d <= hi)).sum())


def validate(out, db, n_true: int = 400, n_other: int = 800, workers: int = 8, seed: int = 0, log=print) -> dict:
    """The search on catalogued asteroids as if they weren't: ``n_true``
    seen more than ``MIN_DT`` days apart, and ``n_other`` seen once, all
    their tracklets mixed. Recall (true pairs found, by chi2 per dof
    threshold) and false links per pair tried."""
    rows = db.execute("SELECT known_name, t_ref FROM candidates WHERE status='known' AND known_name IS NOT NULL "
                      "AND COALESCE(verdict, '') != 'rejected'").fetchall()
    ts = defaultdict(list)
    for n, t in rows:
        ts[n].append(t)
    multi = [n for n, v in ts.items() if max(v) - min(v) > MIN_DT + 1]
    single = [n for n, v in ts.items() if max(v) - min(v) <= 1]
    rnd = random.Random(seed)
    names = rnd.sample(multi, min(n_true, len(multi))) + rnd.sample(single, min(n_other, len(single)))
    q = ",".join("?" * len(names))
    trs = tracklets(db, f"status='known' AND known_name IN ({q}) AND COALESCE(verdict, '') != 'rejected'", names)
    by = defaultdict(list)
    for k, tr in enumerate(trs):
        by[tr["name"]].append(k)
    true_pairs = {(a, b) for v in by.values() for a in v for b in v
                  if a < b and MIN_DT < trs[b]["t0"] - trs[a]["t0"] <= MAX_DT}
    log(f"link validate: {len(trs)} tracklets of {len(names)} catalogued asteroids, {len(true_pairs)} true pairs, "
        f"{_pairs_tried(trs):,} pairs to try")
    res = search(trs, workers, log)
    cand_true = {(r["a"], r["b"]) for r in res if (r["a"], r["b"]) in true_pairs}
    meta = {"made": time.strftime("%Y-%m-%d %H:%M"), "tracklets": len(trs), "asteroids": len(names),
            "from_track": sum(bool(tr["from_track"]) for tr in trs),
            "true_pairs": len(true_pairs), "pairs_tried": _pairs_tried(trs),
            "pairs_by_gap": {f"{lo:g}-{hi:g}": _pairs_tried(trs, lo, hi) for lo, hi in GAPS},
            "true_by_gap": {f"{lo:g}-{hi:g}": sum(lo < trs[b]["t0"] - trs[a]["t0"] <= hi for a, b in true_pairs)
                            for lo, hi in GAPS},
            "missed": [[trs[a]["name"], round(trs[b]["t0"] - trs[a]["t0"], 1)] for a, b in
                       sorted(true_pairs - cand_true)][:200],
            "settings": {"grid": GRID, "rho": RHO, "dchi": DCHI, "rate_tol": RATE_TOL, "track_sig": TRACK_SIG,
                         "perturb_arcsec": PERTURB_ARCSEC, "min_dt": MIN_DT, "max_dt": MAX_DT}}
    cands = [{"a": r["a"], "b": r["b"], "dt": round(trs[r["b"]]["t0"] - trs[r["a"]]["t0"], 2),
              "chi2_dof": r["chi2_dof"], "true": (r["a"], r["b"]) in true_pairs, "rate_mis": r["rate_mis"],
              "offsets": r["fit"].get("offsets"), "bright": r.get("bright") or [],
              "track": bool(trs[r["a"]]["from_track"] or trs[r["b"]]["from_track"])} for r in res]
    (Path(out) / VAL_CANDS).write_text(json.dumps({"meta": meta, "cands": cands}))
    return summarise(out, log)


def _gap(dt) -> str | None:
    for lo, hi in GAPS:
        if lo < dt <= hi:
            return f"{lo:g}-{hi:g}"
    return None


def summarise(out, log=print) -> dict:
    """``OUT/link_validation.json`` from the saved candidates (so the
    brightness test can be re-tuned without searching again): the
    brightness calibration from the true links with chi2 per dof up to
    ``CHI2_MAX``; per chi2/dof threshold the true pairs found and the false
    links, without and with the brightness test, overall and by gap; the
    false-link rate per pair tried, by gap, to scale to another search."""
    doc = json.loads((Path(out) / VAL_CANDS).read_text())
    meta, cands = doc["meta"], doc["cands"]
    cal = calibrate_brightness([_colour_tested_only(c["bright"], c["dt"]) for c in cands
                                if c["true"] and c["chi2_dof"] <= CHI2_MAX])
    for c in cands:
        c["bz"] = brightness_z(c["bright"], cal, c["dt"])
    th = {}
    for t in (1.5, 2, 3, 5, 10, 30):
        acc = [c for c in cands if c["chi2_dof"] <= t]
        row = {"found": len({(c["a"], c["b"]) for c in acc if c["true"]}), "false": sum(not c["true"] for c in acc),
               "found_bright": len({(c["a"], c["b"]) for c in acc if c["true"] and c["bz"]["ok"]}),
               "false_bright": sum(not c["true"] and c["bz"]["ok"] for c in acc), "by_gap": {}}
        for g in meta["pairs_by_gap"]:
            ag = [c for c in acc if _gap(c["dt"]) == g]
            row["by_gap"][g] = {"found": sum(c["true"] for c in ag), "false": sum(not c["true"] for c in ag),
                                "found_bright": sum(c["true"] and c["bz"]["ok"] for c in ag),
                                "false_bright": sum(not c["true"] and c["bz"]["ok"] for c in ag)}
        th[str(t)] = row
    acc = [c for c in cands if c["chi2_dof"] <= CHI2_MAX]
    rate = {g: {"false_per_pair": th[f"{CHI2_MAX:g}"]["by_gap"][g]["false"] / max(n, 1),
                "false_bright_per_pair": th[f"{CHI2_MAX:g}"]["by_gap"][g]["false_bright"] / max(n, 1)}
            for g, n in meta["pairs_by_gap"].items()}
    tested = lambda key, sel: [c for c in acc if sel(c) and c["bz"][key] is not None]
    summary = {**{k: v for k, v in meta.items() if k != "missed"}, "summarised": time.strftime("%Y-%m-%d %H:%M"),
               "candidates": len(cands), "true_among_candidates": len({(c["a"], c["b"]) for c in cands if c["true"]}),
               "chi2_dof_max": CHI2_MAX, "brightness_cal": cal, "bright_z": BRIGHT_Z, "by_chi2_dof": th,
               "false_rate_by_gap": rate,
               "tested": {k: {"true": len(tested(k, lambda c: c["true"])),
                              "true_pass": sum(c["bz"][k] <= BRIGHT_Z for c in tested(k, lambda c: c["true"])),
                              "false": len(tested(k, lambda c: not c["true"])),
                              "false_fail": sum(c["bz"][k] > BRIGHT_Z for c in tested(k, lambda c: not c["true"]))}
                          for k in ("z_size", "z_colour")},
               "track_pairs": {"true": sum(c["true"] and c["track"] for c in acc),
                               "false": sum(not c["true"] and c["track"] for c in acc),
                               "chi2_dof_true_median": float(np.median([c["chi2_dof"] for c in cands
                                                                        if c["true"] and c["track"]] or [np.nan]))},
               "chi2_dof_true": sorted(c["chi2_dof"] for c in cands if c["true"]),
               "chi2_dof_false_lowest": sorted(c["chi2_dof"] for c in cands if not c["true"])[:50],
               "chi2_dof_false": sorted(round(c["chi2_dof"], 2) for c in cands if not c["true"] and math.isfinite(c["chi2_dof"])),
               "colour_true": [round(x["colour"] - cal["colour_off"], 3) for c in acc if c["true"] and c["bz"]["colour_tested"]
                               for x in c["bright"] if x.get("colour") is not None],
               "colour_false": [round(x["colour"] - cal["colour_off"], 3) for c in acc if not c["true"]
                                and c["bz"]["colour_tested"] for x in c["bright"] if x.get("colour") is not None],
               "offsets_true": [c["offsets"] for c in cands if c["true"]][:400],
               "dln_d_true": [round(b[1]["lnD"] - b[0]["lnD"], 3) for c in acc if c["true"] and len(b := c["bright"]) == 2
                              and b[0]["lnD"] is not None and b[1]["lnD"] is not None],
               "dln_d_false": [round(b[1]["lnD"] - b[0]["lnD"], 3) for c in acc if not c["true"]
                               and len(b := c["bright"]) == 2 and b[0]["lnD"] is not None and b[1]["lnD"] is not None],
               "colour_min_gap": COLOUR_MIN_GAP,
               "colour_untested": {"true": sum(c["true"] and not c["bz"]["colour_tested"] for c in acc),
                                   "true_fail": sum(c["true"] and not c["bz"]["colour_tested"] and c["bz"]["z_colour"]
                                                    is not None and c["bz"]["z_colour"] > BRIGHT_Z for c in acc),
                                   "false": sum(not c["true"] and not c["bz"]["colour_tested"] for c in acc)},
               "missed": meta["missed"]}
    (Path(out) / VALIDATION).write_text(json.dumps(summary, indent=1))
    r = th[f"{CHI2_MAX:g}"]
    log(f"link validate: {summary['true_among_candidates']} of {meta['true_pairs']} true pairs among {len(cands)} "
        f"candidates; chi2/dof <= {CHI2_MAX:g}: {r['found']} true, {r['false']} false; with the brightness test "
        f"{r['found_bright']} true, {r['false_bright']} false; calibration {cal}")
    return summary


def run(out, db, workers: int = 8, log=print, research: bool = True) -> dict:
    """The search on every uncatalogued detection not rejected (confirmed,
    likely or not reviewed yet): ``OUT/links.json``. A pair is linked when
    its joint fit has chi2 per dof up to ``CHI2_MAX`` and it passes the
    brightness test (``brightness_z``, calibrated by ``validate``); the
    objects are the tracklets joined through shared ones, fitted together.
    Also the pairs that fit but fail the brightness test, and the false
    links to expect (``validate``'s rate per pair tried, by gap, times the
    pairs tried here). With ``research`` False the candidate pairs saved
    by the last run (``RUN_CANDS``) are re-tested instead of searched
    again, when the tracklets are unchanged."""
    trs = tracklets(db, "COALESCE(status, '') != 'known' AND COALESCE(verdict, '') != 'rejected'")
    cal = load_calibration(out)
    log(f"link: {len(trs)} uncatalogued tracklets ({sum(bool(t['from_track']) for t in trs)} using the stacked "
        f"track's positions), {_pairs_tried(trs):,} pairs to try; brightness calibration {cal}")
    key = [tr["ids"] for tr in trs]
    res = None
    if not research:
        try:
            saved = json.loads((Path(out) / RUN_CANDS).read_text())
            res = saved["cands"] if saved["tracklets"] == key else None
        except (OSError, ValueError, KeyError):
            pass
        log("link: re-testing the saved candidate pairs" if res is not None else
            "link: no saved candidates for these tracklets, searching")
    if res is None:
        res = search(trs, workers, log)
        (Path(out) / RUN_CANDS).write_text(json.dumps({"tracklets": key, "cands": [
            {k: v for k, v in r.items() if k != "bz"} for r in res]}, default=float))
    dt = lambda r: trs[r["b"]]["t0"] - trs[r["a"]]["t0"]
    for r in res:
        r["bz"] = brightness_z(r.get("bright") or [], cal, dt(r))
    fits = [r for r in res if r["chi2_dof"] <= CHI2_MAX]
    acc = [r for r in fits if r["bz"]["ok"]]
    parent = list(range(len(trs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for r in acc:
        parent[root(r["a"])] = root(r["b"])
    comps = defaultdict(list)
    for r in acc:
        comps[root(r["a"])].append(r)

    def desc(k):
        tr = trs[k]
        return {"ids": tr["ids"], "mjd": round(tr["t0"] - TDB_UTC, 4), "n_obs": len(tr["obs"]),
                "from_track": tr["from_track"], "phot": tr.get("phot")}
    objects = []
    for rs in comps.values():
        ks = sorted({r["a"] for r in rs} | {r["b"] for r in rs}, key=lambda k: trs[k]["t0"])
        best = min(rs, key=lambda r: r["chi2_dof"])
        f, raw = best["fit"], best["bright"]
        if len(ks) > 2:  # all of them together, from the best pair's orbit carried to the first one's time
            st = f["state"]
            R, V = kepler(np.array([st[:3]]), np.array([st[3:]]), [trs[ks[0]]["t0"] - f["t_ref"]])
            fa = fit_link([trs[k] for k in ks], R[0, 0], V[0, 0], trs[ks[0]]["t0"])
            if fa["chi2_dof"] <= CHI2_MAX:
                f, raw = fa, brightness_raw([trs[k] for k in ks], fa)
            else:
                f = {**f, "all_together": fa["chi2_dof"]}
        objects.append({"tracklets": [desc(k) for k in ks], "arc_days": round(trs[ks[-1]]["t0"] - trs[ks[0]]["t0"], 1),
                        "fit": f, "brightness": raw,
                        "bright_z": brightness_z(raw, cal, trs[ks[-1]]["t0"] - trs[ks[0]]["t0"])})
    objects.sort(key=lambda o: o["fit"]["chi2_dof"])
    try:
        rate = json.loads((Path(out) / VALIDATION).read_text()).get("false_rate_by_gap") or {}
    except (OSError, ValueError):
        rate = {}
    by_gap = {f"{lo:g}-{hi:g}": _pairs_tried(trs, lo, hi) for lo, hi in GAPS}
    expect = None
    if rate:
        expect = {"fit_only": round(sum(rate[g]["false_per_pair"] * n for g, n in by_gap.items() if g in rate), 1),
                  "with_brightness": round(sum(rate[g]["false_bright_per_pair"] * n for g, n in by_gap.items()
                                               if g in rate), 1),
                  "by_gap": {g: {"pairs": n, "fit_only": round(rate[g]["false_per_pair"] * n, 2),
                                 "with_brightness": round(rate[g]["false_bright_per_pair"] * n, 2)}
                             for g, n in by_gap.items() if g in rate}}
    pair = lambda r: {"a": trs[r["a"]]["ids"], "b": trs[r["b"]]["ids"], "chi2_dof": r["chi2_dof"],
                      "rate_mis": r["rate_mis"], "dt": round(trs[r["b"]]["t0"] - trs[r["a"]]["t0"], 1), **r["bz"]}
    doc = {"made": time.strftime("%Y-%m-%d %H:%M"), "tracklets": len(trs),
           "from_track": sum(bool(t["from_track"]) for t in trs), "pairs_tried": _pairs_tried(trs),
           "pairs_by_gap": by_gap, "candidates": len(res), "chi2_dof_max": CHI2_MAX, "brightness_cal": cal,
           "bright_z": BRIGHT_Z, "colour_min_gap": COLOUR_MIN_GAP, "fit_pairs": len(fits), "linked_pairs": len(acc), "expected_false": expect,
           "objects": objects, "failed_brightness": [pair(r) for r in fits if not r["bz"]["ok"]],
           "pairs": [pair(r) for r in sorted(res, key=lambda r: r["chi2_dof"])[:500]]}
    (Path(out) / LINKS).write_text(json.dumps(doc, indent=1))
    log(f"link: {len(fits)} pairs fit, {len(acc)} pass the brightness test, {len(objects)} objects "
        f"(false links expected: {expect and expect['with_brightness']}); {Path(out) / LINKS}")
    return doc


# ------------------------------------------------------------- report and paper

def data(out) -> dict:
    """The validation and the search on the uncatalogued detections, for
    the report and the paper: {"val": ..., "run": ...}, either missing
    until made."""
    out = Path(out)
    d = {}
    try:
        v = json.loads((out / VALIDATION).read_text())
        if "by_chi2_dof" in v and "brightness_cal" in v:
            d["val"] = v
    except (OSError, ValueError):
        pass
    try:
        r = json.loads((out / LINKS).read_text())
        if "objects" in r and "fit_pairs" in r:
            r.pop("pairs", None)
            d["run"] = r
    except (OSError, ValueError):
        pass
    return d


def _per_m(n, pairs) -> str:
    return f"{1e6 * n / pairs:.0f}" if pairs else "–"


def text(d: dict) -> str:
    """The section's paragraph."""
    v, r = d.get("val"), d.get("run")
    if not v:
        return ""
    th = v["by_chi2_dof"][f"{v['chi2_dof_max']:g}"]
    cal = v["brightness_cal"]
    t = (f"On {v['asteroids']:,} catalogued asteroids treated as unknown ({v['tracklets']:,} tracklets, "
         f"{v['true_pairs']:,} true pairs 3–250 days apart among {v['pairs_tried']:,} pairs tried), "
         f"{v['true_among_candidates']:,} true pairs ({v['true_among_candidates'] / max(v['true_pairs'], 1):.0%}) "
         f"pass the candidate stage and {th['found']:,} ({th['found'] / max(v['true_pairs'], 1):.0%}) fit one orbit "
         f"with χ²/dof ≤ {v['chi2_dof_max']:g}, but so do {th['false']:,} false pairs "
         f"({_per_m(th['false'], v['pairs_tried'])} per million tried): two one-day arcs barely constrain an orbit. "
         f"The brightness test (the W3 diameter at both epochs agreeing to σ = {cal['size_sig']:.2f} in ln D per "
         f"epoch, and, for tracklets {COLOUR_MIN_GAP:g} days apart or more, the W3/W4 colour matching the orbit's "
         f"distance from the Sun to σ = {cal['colour_sig']:.2f}, "
         f"both from the true pairs; {BRIGHT_Z:g}σ) keeps {th['found_bright']:,} true pairs and "
         f"{th['false_bright']:,} false ones ({_per_m(th['false_bright'], v['pairs_tried'])} per million). By gap: "
         + "; ".join(f"{g} days, {x['found_bright']:,} true and {x['false_bright']:,} false "
                     f"({_per_m(x['false_bright'], v['pairs_by_gap'][g])} per million)"
                     for g, x in th["by_gap"].items()) + ".")
    if r:
        e = r.get("expected_false") or {}
        n2 = sum(len(o["tracklets"]) > 2 for o in r["objects"])
        n_split = sum("all_together" in o["fit"] for o in r["objects"])
        t += (f" On the {r['tracklets']:,} uncatalogued tracklets not rejected ({r['from_track']:,} faint enough to "
              f"use the stacked track's positions; {r['pairs_tried']:,} pairs tried), {r['fit_pairs']:,} pairs fit "
              f"one orbit and {r['linked_pairs']:,} also pass the brightness test, making {len(r['objects']):,} "
              f"objects ({n2} seen three or more times"
              + (f"; for {n_split} of them no one orbit fits all the tracklets, so at least one of its pairs is "
                 "false" if n_split else "") + ")"
              + (f", against {e['with_brightness']:.1f} false links expected at the validation's rate "
                 f"({e['fit_only']:.1f} without the brightness test)" if e else "") + ".")
        if e:
            for g, x in e["by_gap"].items():
                lo, hi = (float(y) for y in g.split("-"))
                k = sum(lo < o["arc_days"] <= hi for o in r["objects"])
                if not k:
                    continue
                vf = th["by_gap"][g]["false_bright"]
                t += (f" {k} of the objects span {g} days, where "
                      + (f"the validation found no false link among {v['pairs_by_gap'][g]:,} pairs (fewer than "
                         f"{3.0 * x['pairs'] / max(v['pairs_by_gap'][g], 1):.1f} expected here, 95%), so these are "
                         "very likely one object each" if vf == 0 else
                         f"{x['with_brightness']:.1f} false links are expected, so these are candidates only")
                      + ".")
    return t


def objects_table(d: dict, n: int = 30) -> list:
    """The linked objects, best fit first: ids, first date (MJD), arc
    (days), tracklets, chi2/dof, a, e, i, and the size and colour z."""
    r = d.get("run") or {}
    rows = []
    for o in r.get("objects", [])[:n]:
        el = o["fit"].get("elements") or {}
        bz = o.get("bright_z") or {}
        one = "all_together" not in o["fit"]
        rows.append({"ids": " + ".join(",".join(str(i) for i in t["ids"]) for t in o["tracklets"]),
                     "mjd": o["tracklets"][0]["mjd"], "arc": o["arc_days"], "n": len(o["tracklets"]), "one_orbit": one,
                     "seen": f"{len(o['tracklets'])}" + ("" if one else "*"),
                     "chi2_dof": o["fit"]["chi2_dof"], "a": el.get("a"), "e": el.get("e"), "i": el.get("i"),
                     "z_size": bz.get("z_size"), "z_colour": bz.get("z_colour")})
    return rows


def plot(d: dict, path) -> Path:
    """Left: chi2 per dof of the joint fit, true and false pairs (the
    validation). Middle: the difference in ln D between the two epochs of
    the pairs that fit, true and false. Right: false links per million
    pairs tried, by gap, with and without the brightness test."""
    from .plots import COLORS, INK, MUTE, _plt, _style
    plt = _plt()
    v = d.get("val") or {}
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), dpi=150)
    TRUE, FALSE = COLORS["catalogued"], COLORS["not catalogued"]
    a = ax[0]
    ct, cf = np.array(v.get("chi2_dof_true") or []), np.array(v.get("chi2_dof_false") or [])
    if len(ct):
        bins = np.logspace(-1.5, 4, 45)
        a.hist(np.clip(cf, bins[0], bins[-1]), bins=bins, histtype="step", lw=2, color=FALSE,
               label=f"false ({len(cf):,})")
        a.hist(np.clip(ct, bins[0], bins[-1]), bins=bins, histtype="step", lw=2, color=TRUE,
               label=f"true ({len(ct):,})")
        a.axvline(v.get("chi2_dof_max", CHI2_MAX), color=MUTE, lw=1, ls="--")
        a.set_xscale("log")
        a.set_yscale("log")
        a.legend(fontsize=8, frameon=False, loc="upper left")
    a.set_xlabel("χ²/dof of the joint fit", fontsize=9)
    a.set_ylabel("candidate pairs", fontsize=9)
    a.set_title("One orbit through two tracklets", fontsize=10, color=INK, loc="left")
    a = ax[1]
    dt, df = np.array(v.get("dln_d_true") or []), np.array(v.get("dln_d_false") or [])
    if len(dt):
        s = (v.get("brightness_cal") or {}).get("size_sig", BRIGHT_CAL["size_sig"])
        bins = np.linspace(-2.5, 2.5, 51)
        a.hist(np.clip(df, -2.5, 2.5), bins=bins, histtype="step", lw=2, color=FALSE, label=f"false ({len(df):,})")
        a.hist(np.clip(dt, -2.5, 2.5), bins=bins, histtype="step", lw=2, color=TRUE, label=f"true ({len(dt):,})")
        for x in (-1, 1):
            a.axvline(x * BRIGHT_Z * math.sqrt(2) * s, color=MUTE, lw=1, ls="--")
        a.legend(fontsize=8, frameon=False, loc="upper left")
    a.set_xlabel("ln D, later − earlier tracklet", fontsize=9)
    a.set_ylabel("pairs that fit", fontsize=9)
    a.set_title(f"Same size? (χ²/dof ≤ {v.get('chi2_dof_max', CHI2_MAX):g})", fontsize=10, color=INK, loc="left")
    a = ax[2]
    th = (v.get("by_chi2_dof") or {}).get(f"{v.get('chi2_dof_max', CHI2_MAX):g}")
    if th:
        gaps = list(th["by_gap"])
        x = np.arange(len(gaps))
        n = [max(v["pairs_by_gap"][g], 1) for g in gaps]
        f0 = [1e6 * th["by_gap"][g]["false"] / m for g, m in zip(gaps, n)]
        f1 = [1e6 * th["by_gap"][g]["false_bright"] / m for g, m in zip(gaps, n)]
        b0 = a.bar(x - 0.2, f0, 0.38, color=FALSE, alpha=0.45, label="orbit fit only")
        b1 = a.bar(x + 0.2, f1, 0.38, color=FALSE, label="and the brightness test")
        for bars, key in ((b0, "false"), (b1, "false_bright")):  # how many, so a zero shows
            a.bar_label(bars, [f"{th['by_gap'][g][key]:,}" for g in gaps], fontsize=7.5, color=MUTE, padding=2)
        a.set_ylim(0, max(f0 + f1 + [1.0]) * 1.18)
        a.set_xticks(x, [f"{g} d" for g in gaps])
        a.legend(fontsize=8, frameon=False, loc="upper left")
    a.set_xlabel("time between the tracklets", fontsize=9)
    a.set_ylabel("false links per million pairs tried", fontsize=9)
    a.set_title("False links", fontsize=10, color=INK, loc="left")
    for a in ax:
        _style(a)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)
