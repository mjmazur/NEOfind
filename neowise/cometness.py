"""How comet-like the campaign's detections are.

Two kinds of evidence, kept apart so each can be judged on its own:

**The apparent orbit.** A detection's one-day arc allows a wide range of
orbits (``orbit.ranging``: a grid over distance and radial speed, each node
weighted by its fit). Weighted by the orbits of known comets (JPL's
Small-Body Database, ``comet_prior.json``) and, separately, by those of the
catalogued asteroids the campaign has detected (``orbit_prior.json``), the
grid gives how much better a comet's orbit explains the motion than an
asteroid's: ``orbit_lbf``, the log10 Bayes factor, comet over asteroid. Both
priors are densities in the same variables (log perihelion distance,
eccentricity, cos inclination: retrograde and near-parabolic orbits
included), so the grid's Jacobian is the same for both and cancels. Only
bound orbits are on the grid (e < 1).

**The image.** ``neodetect`` measures how extended each track is (Gaussian
flux at 2x the PSF width over the PSF-fit flux, combined over the frames
used) and drops tracks above 2.2: an active comet is extended, so most
comets the search could see are among the dropped tracks. Since
2026-12-19 every detection keeps its ``extendedness`` and the dropped tracks
are kept, in brief, as ``extended`` in detections.json; ``extended``
matches them to the comets SkyBoT predicts on the visit, which says how
many comets the cut removes, and lists the extended tracks that match
nothing catalogued (the place to look for new comets).

``score`` writes ``comet_lbf`` and ``extendedness`` to the candidates
table and ``OUT/comet_scores.json``: the calibration (the Bayes factors of a
sample of catalogued asteroids, and of the comets the search found) and the
extended tracks. Nothing here sends anything about the campaign anywhere:
the comet orbits are one query for all comets.
"""

from __future__ import annotations

import json
import math
import random
import time
import urllib.request
from pathlib import Path

import numpy as np

from . import campaign as C
from . import orbit as O

COMET_PRIOR = "comet_prior.json"
SCORES = "comet_scores.json"
SBDB_QUERY = "https://ssd-api.jpl.nasa.gov/sbdb_query.api?fields=full_name,q,e,i&sb-kind=c"
E_MAX = 0.999  # the grid's orbits are bound; comets' e clipped to this
L_MIN = 1e-8  # grid nodes whose fit is this much worse than the best don't count
PRIOR_SAMPLE = 6000  # orbits a prior's KDE is built from (a random subset beyond that)
FLAT_SHARE = 0.05  # each prior's flat part: an orbit unlike the sample is unlikely, not impossible
CALIBRATION_ASTEROIDS = 1500
EXT_MATCH_ARCSEC = 60.0  # an extended track this close to a predicted comet (or 3x its error) ...
EXT_RATE_FRAC = 0.3  # ... at a rate this close is the comet


# ---------------------------------------------------------------- priors

def fetch_comets(out, log=print) -> int:
    """``OUT/comet_prior.json``: every comet's q, e, i from JPL's
    Small-Body Database (one query, no object named). How many."""
    req = urllib.request.Request(SBDB_QUERY, headers={"User-Agent": "NEOfind"})
    with urllib.request.urlopen(req, timeout=120) as r:
        doc = json.loads(r.read().decode())
    rows = []
    for name, q, e, i in doc["data"]:
        try:
            rows.append([float(q), float(e), float(i), name.strip()])
        except (TypeError, ValueError):
            continue
    p = Path(out) / COMET_PRIOR
    p.write_text(json.dumps({"source": "JPL Small-Body Database query API, all comets (q, e, i)",
                             "made": time.strftime("%Y-%m-%d %H:%M"), "orbits": rows}))
    log(f"comet prior: {len(rows)} comet orbits -> {p}")
    return len(rows)


class QEIPrior:
    """A density over (log q, e, cos i) from a sample of orbits (a Gaussian
    KDE), mixed with a flat share over log q in [ln 0.05, ln 50], e in
    [0, 1], cos i in [-1, 1]."""

    LQ = (math.log(0.05), math.log(50.0))

    def __init__(self, q, e, i_deg, flat: float = FLAT_SHARE, n_max: int = PRIOR_SAMPLE, seed: int = 0):
        from scipy.stats import gaussian_kde
        q, e, i_deg = (np.asarray(x, float) for x in (q, e, i_deg))
        keep = np.isfinite(q) & (q > 0) & np.isfinite(e) & np.isfinite(i_deg)
        q, e, i_deg = q[keep], np.clip(e[keep], 0, E_MAX), i_deg[keep]
        if len(q) > n_max:
            k = np.random.default_rng(seed).choice(len(q), n_max, replace=False)
            q, e, i_deg = q[k], e[k], i_deg[k]
        self.n = len(q)
        self.kde = gaussian_kde(np.vstack([np.log(q), e, np.cos(np.radians(i_deg))]))
        self.flat = flat
        self.flat_density = 1.0 / ((self.LQ[1] - self.LQ[0]) * 1.0 * 2.0)

    def __call__(self, q, e, i_deg):
        x = np.vstack([np.log(np.clip(q, 1e-4, None)), np.clip(e, 0, E_MAX), np.cos(np.radians(i_deg))])
        return (1 - self.flat) * self.kde(x) + self.flat * self.flat_density


def priors(out):
    """(asteroid prior, comet prior) for campaign ``out``."""
    out = Path(out)
    a = np.array(json.loads((out / O.PRIOR_NAME).read_text())["orbits"], float)
    c = json.loads((out / COMET_PRIOR).read_text())["orbits"]
    return (QEIPrior(a[:, 0] * (1 - a[:, 1]), a[:, 1], a[:, 2]),
            QEIPrior([x[0] for x in c], [x[1] for x in c], [x[2] for x in c]))


# ---------------------------------------------------------------- orbit evidence

def orbit_log_odds(rg: dict, ast, com):
    """log10 of the evidence for a comet orbit over an asteroid's, from a
    ranging grid (``orbit.ranging``); None if the grid has no usable orbit."""
    n_rho, n_rhod = rg["shape"]
    lq = np.log(np.clip(rg["q"], 1e-6, None)).reshape(n_rho, n_rhod)
    e = rg["e"].reshape(n_rho, n_rhod)
    rho = rg["rho"].reshape(n_rho, n_rhod)[:, 0]
    rhod = rg["rhod"].reshape(n_rho, n_rhod)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        q_r, q_d = np.gradient(lq, rho, rhod)
        e_r, e_d = np.gradient(e, rho, rhod)
        L = np.exp(-(rg["chi2"] - rg["chi2_min"]) / (2 * rg.get("chi2_scale", 1.0)))
    jac = np.abs(q_r * e_d - q_d * e_r).ravel()
    drho = np.repeat(np.gradient(rho), n_rhod)
    m = rg["ok"] & np.isfinite(jac) & (L > L_MIN)
    if not m.any():
        return None
    base = L[m] * jac[m] * drho[m]
    q, ee, i = rg["q"][m], rg["e"][m], rg["i"][m]
    ea, ec = float((base * ast(q, ee, i)).sum()), float((base * com(q, ee, i)).sum())
    if not (ea > 0 and ec > 0):
        return None
    return math.log10(ec / ea)


_PRIORS = None  # (asteroid, comet), set before the worker processes fork


def _score_visit(job):
    """[(cid, orbit_lbf, extendedness)] for the detections ``job`` asks for in one visit."""
    vdir, wanted = job
    try:
        doc = json.loads((Path(vdir) / "detections.json").read_text())
    except (OSError, ValueError):
        return []
    meta = doc.get("frames") or []
    out = []
    for cid, det in wanted:
        if det >= len(doc["detections"]):
            continue
        d = doc["detections"][det]
        lbf = None
        ast = d.get("astrometry") or []
        if len(ast) >= 4 and all(o["frame"] < len(meta) and "sun2sc" in meta[o["frame"]] for o in ast):
            try:
                rg = O.ranging([{**o, "obs": meta[o["frame"]]["sun2sc"]} for o in ast])
                lbf = orbit_log_odds(rg, *_PRIORS)
            except Exception:
                lbf = None
        out.append((cid, None if lbf is None else round(lbf, 3), d.get("extendedness")))
    return out


def _comet_dets(out) -> dict:
    """{(visit, det): comet name} of the detections on a catalogued comet's
    track (``plots_cache.json``: identified or possible)."""
    from . import plots as P
    p = Path(out) / P.CACHE_NAME
    if not p.exists():
        return {}
    res = {}
    for vd, v in json.loads(p.read_text()).get("visits", {}).items():
        for c in v.get("comets") or []:
            if c.get("det") is not None:
                res[(vd, c["det"])] = c["id"] if str(c["id"]).startswith(c["name"]) else f"{c['name']} ({c['id']})"
    return res


def score(out, workers: int = 8, n_cal: int = CALIBRATION_ASTEROIDS, log=print) -> dict:
    """``comet_lbf`` and ``extendedness`` for every detection not
    catalogued (and not rejected), the calibration on catalogued asteroids
    and the comets found, and the extended tracks (``extended``); in the
    candidates table and ``OUT/comet_scores.json``."""
    global _PRIORS
    import multiprocessing as mp
    out = Path(out).resolve()
    if not (out / COMET_PRIOR).exists():
        fetch_comets(out, log=log)
    _PRIORS = priors(out)
    db = C.connect(out)
    for col in ("comet_lbf REAL", "extendedness REAL"):
        if col.split()[0] not in {r[1] for r in db.execute("PRAGMA table_info(candidates)")}:
            with db:
                db.execute(f"ALTER TABLE candidates ADD COLUMN {col}")
    targets = [tuple(r) for r in db.execute(
        "SELECT id, visit_dir, det FROM candidates WHERE status != 'known' "
        "AND (verdict IS NULL OR verdict IN ('confirmed', 'likely'))")]
    comets = _comet_dets(out)
    by_key = {(r[1], r[2]): r[0] for r in db.execute("SELECT id, visit_dir, det FROM candidates")}
    comet_ids = {by_key[k]: n for k, n in comets.items() if k in by_key}
    known = [tuple(r) for r in db.execute("SELECT id, visit_dir, det FROM candidates WHERE status='known' "
                                          "AND orb_variant IS NOT NULL")]
    known = [r for r in known if r[0] not in comet_ids]
    random.Random(0).shuffle(known)
    cal = known[:n_cal]
    extra = [(by_key[k], k[0], k[1]) for k in comets if k in by_key]
    jobs = {}
    for cid, vd, det in targets + cal + extra:
        jobs.setdefault(vd, set()).add((cid, det))
    t0 = time.time()
    res = {}
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        for k, rows in enumerate(pool.imap_unordered(_score_visit, sorted((v, sorted(w)) for v, w in jobs.items()),
                                                     chunksize=4)):
            for cid, lbf, ext in rows:
                res[cid] = (lbf, ext)
            if k and k % 500 == 0:
                log(f"comets: {k}/{len(jobs)} visits ({time.time() - t0:.0f} s)")
    target_ids = {r[0] for r in targets}
    with db:
        db.executemany("UPDATE candidates SET comet_lbf=?, extendedness=? WHERE id=?",
                       [(lbf, ext, cid) for cid, (lbf, ext) in res.items() if cid in target_ids or cid in comet_ids])

    def q(xs):
        xs = sorted(x for x in xs if x is not None)
        if not xs:
            return None
        return {"n": len(xs), **{f"p{p}": round(float(np.percentile(xs, p)), 3) for p in (5, 16, 50, 84, 95, 99)},
                **{f"above_{t}": round(float(np.mean(np.array(xs) > t)), 4) for t in (0, 1, 2)}}
    cal_lbf = [res.get(r[0], (None,))[0] for r in cal]
    tgt_lbf = [res.get(r[0], (None,))[0] for r in targets]
    comet_rows = sorted(({"name": n, "cid": cid, "comet_lbf": res.get(cid, (None, None))[0],
                          "extendedness": res.get(cid, (None, None))[1]} for cid, n in comet_ids.items()),
                        key=lambda x: x["name"])
    doc = {"made": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0),
           "priors": {"asteroid_orbits": _PRIORS[0].n, "comet_orbits": _PRIORS[1].n},
           "catalogued_asteroids": q(cal_lbf), "comets": comet_rows,
           "comets_summary": q([c["comet_lbf"] for c in comet_rows]),
           "uncatalogued": q(tgt_lbf), "extended": extended(out, log=log)}
    (out / SCORES).write_text(json.dumps(doc, indent=1))
    log(f"comets: {sum(x is not None for x in tgt_lbf)} of {len(targets)} uncatalogued detections scored; "
        f"catalogued asteroids {doc['catalogued_asteroids']}; comets {doc['comets_summary']}")
    return doc


# ---------------------------------------------------------------- extended tracks

def _at(frames, mjd):
    """A catalogued object's predicted (ra, dec) at ``mjd`` from its per-frame positions."""
    pts = sorted((p["mjd"], p["ra_deg"], p["dec_deg"]) for p in frames
                 if p.get("ra_deg") is not None and p.get("mjd") is not None)
    if len(pts) < 2:
        return None
    t = np.array([p[0] for p in pts])
    ra = np.unwrap(np.radians([p[1] for p in pts]))
    de = np.array([p[2] for p in pts])
    return math.degrees(float(np.interp(mjd, t, ra))) % 360.0, float(np.interp(mjd, t, de))


def _sep(a, b):
    dra = ((a[0] - b[0] + 180.0) % 360.0 - 180.0) * math.cos(math.radians((a[1] + b[1]) / 2))
    return math.hypot(dra, a[1] - b[1]) * 3600.0


def extended(out, log=print) -> dict:
    """The tracks the extended-source cut dropped (visits searched since it
    keeps them), matched to what SkyBoT predicts on the visit: how many of
    the comets on those visits were found, dropped as extended, or neither,
    and the extended tracks that match nothing catalogued."""
    out = Path(out)
    visits = comets_on = n_ext = 0
    found, dropped, neither, unmatched = [], [], [], []
    for p in sorted((out / "data").glob("*_w3/*/detections.json")):
        try:
            doc = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if "extended" not in doc:
            continue
        visits += 1
        n_ext += len(doc["extended"])
        try:
            known = json.loads((p.parent / "known.json").read_text()).get("asteroids", [])
        except (OSError, ValueError):
            known = []
        used = set()
        for a in known:
            near = max(EXT_MATCH_ARCSEC, 3 * (a.get("err_arcsec") or 0))
            hit = None
            for k, x in enumerate(doc["extended"]):
                pos = _at(a.get("frames") or [], x["t_ref_mjd"])
                if pos is None:
                    continue
                s = _sep(pos, (x["ra_deg"], x["dec_deg"]))
                rate = a.get("rate_deg_day")
                if s <= near and (not rate or abs(x["rate_deg_day"] - rate) <= EXT_RATE_FRAC * rate):
                    if hit is None or s < hit[1]:
                        hit = (k, s)
            if hit:
                used.add(hit[0])
            if "comet" not in (a.get("class") or "").lower():
                continue
            if sum(1 for f in a.get("frames") or [] if f.get("in_frame")) < 2:
                continue
            comets_on += 1
            row = {"visit": str(p.parent), "comet": a.get("name"), "id": str(a.get("id"))}
            if hit:
                x = doc["extended"][hit[0]]
                dropped.append({**row, "sep": round(hit[1], 1), "extendedness": x["extendedness"], "score": x["score"]})
            elif any(str(d.get("known_id")) == str(a.get("id")) for d in doc["detections"] if d.get("detected")):
                found.append(row)
            else:
                neither.append(row)
        for k, x in enumerate(doc["extended"]):
            if k not in used:
                unmatched.append({"visit": str(p.parent), **x})
    unmatched.sort(key=lambda x: -x["score"])
    res = {"visits": visits, "extended_tracks": n_ext, "comets_on_visits": comets_on, "comets_found": len(found),
           "comets_dropped_as_extended": len(dropped), "comets_neither": len(neither), "dropped": dropped,
           "found": found, "unmatched_tracks": len(unmatched), "unmatched_top": unmatched[:200]}
    log(f"extended tracks: {visits} visits, {n_ext} tracks, {comets_on} comets on them: {len(found)} found, "
        f"{len(dropped)} dropped as extended, {len(neither)} neither; {len(unmatched)} extended tracks match nothing "
        "catalogued")
    return res
