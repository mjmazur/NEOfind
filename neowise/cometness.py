"""How comet-like the campaign's detections are.

Two kinds of evidence, kept apart so each can be judged on its own:

**The apparent orbit.** A detection's one-day arc allows a wide range of
orbits (``orbit.ranging``: a grid over distance and radial speed, each node
weighted by its fit). Weighted by the orbits of each class of object, the
grid gives each class's evidence: ``asteroid`` (the catalogued asteroids
this campaign detected, ``orbit_prior.json``: mostly the main belt),
``neo`` (JPL's near-Earth asteroids), ``distant`` (Centaurs and
trans-Neptunian objects) and ``comet`` (every comet), the last three from
JPL's Small-Body Database (``orbit_classes.json``, one query each; no
object named). All are densities in the same variables (log perihelion
distance, eccentricity, cos inclination: retrograde and near-parabolic
orbits included), so the grid's Jacobian cancels between them. Only bound
orbits are on the grid (e < 1). ``comet_lbf`` is the log10 Bayes factor of
a comet over the best of the other classes (no base rates: the uncatalogued
detections' mix of classes isn't the catalogued one); ``p_comet`` and
``orbit_class`` use the base rates themselves (``base_rates``: how often
each class is among the catalogued objects the campaign found). Unusual
motion that a near-Earth or distant orbit explains no longer counts as a
comet's. A faint detection with fewer than 4 measured positions uses its
stacked track's positions (``link._positions``), as the linker does.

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
CLASS_ORBITS = "orbit_classes.json"
SCORES = "comet_scores.json"
SBDB_QUERY = "https://ssd-api.jpl.nasa.gov/sbdb_query.api?fields=full_name,q,e,i&sb-kind=c"
SBDB_CLASSES = {"neo": "https://ssd-api.jpl.nasa.gov/sbdb_query.api?fields=q,e,i&sb-kind=a&sb-group=neo",
                "distant": "https://ssd-api.jpl.nasa.gov/sbdb_query.api?fields=q,e,i&sb-kind=a&sb-class=CEN,TNO"}
CLASSES = ("asteroid", "neo", "distant", "comet")
JPL_CLASS = {"APO": "neo", "AMO": "neo", "ATE": "neo", "IEO": "neo", "CEN": "distant", "TNO": "distant"}
RATE_FLOOR = 1e-3  # no class's base rate below this (the catalogued sample is small for the rare ones)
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


def fetch_classes(out, log=print) -> dict:
    """``OUT/orbit_classes.json``: q, e, i of JPL's near-Earth asteroids and
    of its Centaurs and trans-Neptunian objects (one query each)."""
    res = {}
    for k, url in SBDB_CLASSES.items():
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "NEOfind"}), timeout=180) as r:
            rows = json.loads(r.read().decode())["data"]
        res[k] = [[float(q), float(e), float(i)] for q, e, i in rows
                  if all(x not in (None, "") for x in (q, e, i))]
    p = Path(out) / CLASS_ORBITS
    p.write_text(json.dumps({"source": "JPL Small-Body Database query API: sb-group=neo; sb-class=CEN,TNO",
                             "made": time.strftime("%Y-%m-%d %H:%M"), **res}))
    log(f"orbit classes: {', '.join(f'{k} {len(v)}' for k, v in res.items())} -> {p}")
    return {k: len(v) for k, v in res.items()}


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


def priors(out) -> dict:
    """{class: QEIPrior} for campaign ``out`` (``CLASSES``)."""
    out = Path(out)
    a = np.array(json.loads((out / O.PRIOR_NAME).read_text())["orbits"], float)
    c = json.loads((out / COMET_PRIOR).read_text())["orbits"]
    oc = json.loads((out / CLASS_ORBITS).read_text())
    res = {"asteroid": QEIPrior(a[:, 0] * (1 - a[:, 1]), a[:, 1], a[:, 2]),
           "comet": QEIPrior([x[0] for x in c], [x[1] for x in c], [x[2] for x in c])}
    for k in ("neo", "distant"):
        x = np.array(oc[k], float)
        res[k] = QEIPrior(x[:, 0], x[:, 1], x[:, 2])
    return res


def _cat_id(known_name: str) -> str:
    """The catalogue id in a known_name ("2002 EH16 (244276)" -> "244276")."""
    n = (known_name or "").strip()
    return n[n.rfind("(") + 1:-1] if n.endswith(")") and "(" in n else n


def base_rates(out, n_comets: int) -> dict:
    """How often each class is among the catalogued objects the campaign
    detected (JPL's orbit class, ``orbit_elements_cache.json``; comets:
    ``n_comets`` found), each at least ``RATE_FLOOR``; summing to 1."""
    cache = json.loads((Path(out) / O.ELEMENTS_CACHE).read_text())
    n = {k: 0 for k in CLASSES}
    for v in cache.values():
        if v:
            n[JPL_CLASS.get(v.get("class"), "asteroid")] += 1
    n["comet"] = n_comets
    tot = sum(n.values())
    r = {k: max(v / tot, RATE_FLOOR) for k, v in n.items()}
    s = sum(r.values())
    return {k: v / s for k, v in r.items()}


# ---------------------------------------------------------------- orbit evidence

def class_evidence(rg: dict, pri: dict):
    """{class: log10 evidence} from a ranging grid (``orbit.ranging``), up to
    a constant shared by all; None if the grid has no usable orbit."""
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
    ev = {k: float((base * p(q, ee, i)).sum()) for k, p in pri.items()}
    if not all(v > 0 for v in ev.values()):
        return None
    return {k: math.log10(v) for k, v in ev.items()}


def orbit_log_odds(rg: dict, ast, com):
    """log10 Bayes factor of a comet orbit over an asteroid's (two classes)."""
    ev = class_evidence(rg, {"asteroid": ast, "comet": com})
    return None if ev is None else ev["comet"] - ev["asteroid"]


def classify(ev: dict, rates: dict) -> dict:
    """From class evidences (log10) and base rates: comet_lbf (comet over
    the best of the other classes: no base rate, as the uncatalogued mix of
    classes isn't the catalogued one), each class's probability (with the
    rates), the most probable class."""
    m = max(ev.values())
    lin = {k: 10 ** (v - m) for k, v in ev.items()}
    best = max(ev[k] for k in ev if k != "comet")
    post = {k: rates[k] * lin[k] for k in ev}
    s = sum(post.values())
    post = {k: v / s for k, v in post.items()}
    return {"comet_lbf": ev["comet"] - best, "p": post, "class": max(post, key=post.get)}


_PRIORS = None  # {class: prior}, set before the worker processes fork


def _score_visit(job):
    """[(cid, {class: log10 evidence} or None, extendedness, positions from the track)] for the
    detections ``job`` asks for in one visit."""
    from .link import _positions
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
        ev, pos = None, _positions(d, meta)
        if len(pos) >= 4:
            try:
                ev = class_evidence(O.ranging([{**o, "obs": meta[o["frame"]]["sun2sc"]} for o in pos]), _PRIORS)
            except Exception:
                ev = None
        out.append((cid, ev, d.get("extendedness"), sum(bool(o.get("track")) for o in pos)))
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
    """``comet_lbf``, ``p_comet``, ``orbit_class`` and ``extendedness`` for
    every detection not catalogued (and not rejected); the calibration on
    catalogued asteroids, the catalogued near-Earth and distant objects
    detected and the comets found; and the extended tracks (``extended``).
    In the candidates table and ``OUT/comet_scores.json``."""
    global _PRIORS
    import multiprocessing as mp
    out = Path(out).resolve()
    if not (out / COMET_PRIOR).exists():
        fetch_comets(out, log=log)
    if not (out / CLASS_ORBITS).exists():
        fetch_classes(out, log=log)
    _PRIORS = priors(out)
    db = C.connect(out)
    for col in ("comet_lbf REAL", "extendedness REAL", "p_comet REAL", "orbit_class TEXT"):
        if col.split()[0] not in {r[1] for r in db.execute("PRAGMA table_info(candidates)")}:
            with db:
                db.execute(f"ALTER TABLE candidates ADD COLUMN {col}")
    targets = [tuple(r) for r in db.execute(
        "SELECT id, visit_dir, det FROM candidates WHERE status != 'known' "
        "AND (verdict IS NULL OR verdict IN ('confirmed', 'likely'))")]
    comets = _comet_dets(out)
    rates = base_rates(out, len(set(comets.values())))
    by_key = {(r[1], r[2]): r[0] for r in db.execute("SELECT id, visit_dir, det FROM candidates")}
    comet_ids = {by_key[k]: n for k, n in comets.items() if k in by_key}
    cache = json.loads((out / O.ELEMENTS_CACHE).read_text())
    known = [tuple(r) for r in db.execute("SELECT id, visit_dir, det, known_name FROM candidates "
                                          "WHERE status='known' AND orb_variant IS NOT NULL")]
    known = [r for r in known if r[0] not in comet_ids]
    kclass = {r[0]: JPL_CLASS.get((cache.get(_cat_id(r[3])) or {}).get("class"), "asteroid") for r in known}
    rare = [r[:3] for r in known if kclass[r[0]] != "asteroid"]
    common = [r[:3] for r in known if kclass[r[0]] == "asteroid"]
    random.Random(0).shuffle(common)
    cal = common[:n_cal] + rare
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
            for cid, ev, ext, ntrack in rows:
                res[cid] = {"ev": ev, "ext": ext, "track": ntrack,
                            **(classify(ev, rates) if ev is not None else {"comet_lbf": None, "p": None, "class": None})}
            if k and k % 500 == 0:
                log(f"comets: {k}/{len(jobs)} visits ({time.time() - t0:.0f} s)")
    target_ids = {r[0] for r in targets}
    rnd = lambda x, n=3: None if x is None else round(x, n)  # noqa: E731
    with db:
        db.executemany("UPDATE candidates SET comet_lbf=?, p_comet=?, orbit_class=?, extendedness=? WHERE id=?",
                       [(rnd(r["comet_lbf"]), rnd(r["p"]["comet"], 5) if r["p"] else None, r["class"], r["ext"], cid)
                        for cid, r in res.items() if cid in target_ids or cid in comet_ids])

    def q(rows):
        xs = sorted(r["comet_lbf"] for r in rows if r and r["comet_lbf"] is not None)
        if not xs:
            return None
        cls = [r["class"] for r in rows if r and r["class"]]
        return {"n": len(xs), **{f"p{p}": round(float(np.percentile(xs, p)), 3) for p in (5, 16, 50, 84, 95, 99)},
                **{f"above_{t}": round(float(np.mean(np.array(xs) > t)), 4) for t in (0, 1, 2)},
                "class": {k: cls.count(k) for k in CLASSES}}
    groups = {"catalogued_asteroids": [res.get(r[0]) for r in common[:n_cal]],
              "catalogued_neo": [res.get(r[0]) for r in rare if kclass[r[0]] == "neo"],
              "catalogued_distant": [res.get(r[0]) for r in rare if kclass[r[0]] == "distant"],
              "comets": [res.get(c) for c in comet_ids],
              "uncatalogued": [res.get(r[0]) for r in targets]}
    comet_rows = sorted(({"name": n, "cid": cid, "comet_lbf": rnd((res.get(cid) or {}).get("comet_lbf")),
                          "class": (res.get(cid) or {}).get("class"), "extendedness": (res.get(cid) or {}).get("ext")}
                         for cid, n in comet_ids.items()), key=lambda x: x["name"])
    tg = [res.get(r[0]) for r in targets]
    doc = {"made": time.strftime("%Y-%m-%d %H:%M"), "seconds": round(time.time() - t0),
           "priors": {k: v.n for k, v in _PRIORS.items()}, "base_rates": {k: round(v, 5) for k, v in rates.items()},
           **{k: q(v) for k, v in groups.items()}, "comet_list": comet_rows,
           "uncatalogued_scored": sum(1 for r in tg if r and r["comet_lbf"] is not None),
           "uncatalogued_from_track": sum(1 for r in tg if r and r["comet_lbf"] is not None and r["track"]),
           "uncatalogued_total": len(targets), "extended": extended(out, log=log)}
    (out / SCORES).write_text(json.dumps(doc, indent=1))
    log(f"comets: {doc['uncatalogued_scored']} of {len(targets)} uncatalogued detections scored "
        f"({doc['uncatalogued_from_track']} with track positions); base rates {doc['base_rates']}")
    for k in groups:
        log(f"  {k}: {doc[k]}")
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
