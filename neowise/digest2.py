"""digest2 (Keys et al. 2019, PASP 131, 064501) on the campaign's tracklets:
a second, independent way to say whether a detection is an NEO, beside the
orbit step's P(NEO) (``orbit``: ranging fitted to every frame, a population
prior from the catalogued asteroids found here, and the W3/W4 colour).

digest2 is the MPC's short-arc classifier (D2 >= 65 puts a tracklet on the
NEO Confirmation Page). This is a port of its scoring (public domain, C
source at github.com/Smithsonian/mpc-public, ``digest2/d2math.c``), with
the same choices:

- two observations: for a space-based observer, the ones at the 17th and
  83rd percentile of the tracklet (``twoObs``);
- every orbit through them: distance from the observer at the first, 0.05
  to 100 AU, and for each the angle that places the object on the second
  line of sight; the velocity is the chord between the two over the time
  between them; only bound orbits with a < 100 AU and e < 0.99
  (``tagAngle``, ``solveAngleRange``), searched recursively until no new
  bin turns up. The trial orbits come from the official engine (the
  ``digest2`` package, ``collect_orbits``), run with V = 21 (its default
  without photometry; the search follows new bins, H among them); without
  the package, ``trial_orbits`` samples the same plane on a dense grid
  (it reaches ~25% fewer bins: NEO D2 within a few points, up to ~20);
- both observations shifted together by -0.5, 0, +0.5 sigma in RA and Dec
  (9 variants; ``offsetMotionVector``), sigma 0.73" for WISE (C51, its
  ``MPC.config``);
- the orbits' (q, e, i, H) bins (``d2model.c``), each counted once: for a
  class, S = 100 x (population of the class in the bins its orbits reach) /
  (that + the rest of the population in the bins the other orbits reach),
  on the population model (Pan-STARRS S3M, Grav et al. 2011, binned:
  ``digest2.model.csv``), "noid" = the part not yet catalogued.

The one change: digest2 takes H from a visible magnitude at each trial
distance. W3 is thermal, so here H comes from the W3 flux: the NEATM
diameter at that orbit's distances and phase angle (``value.diameter_km``),
then H at albedos ``ALBEDOS`` (an orbit tags the bin of each: the albedo is
unknown). ``optical`` scores with a visible magnitude instead (SkyBoT's
predicted V for catalogued asteroids), as digest2 does.
"""

import collections
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

MODEL_NAME = "digest2.model.csv"
CONFIG_NAME, OBSCODES_NAME = "digest2.config", "digest2.obscodes"  # the package's MPC.config, obscodes
V_SEARCH = 21.0  # the magnitude the official search runs with for the thermal scores
RESULTS_NAME = "digest2.json"
K = 0.01720209895  # Gaussian gravitational constant
EPS = math.radians(23.43927944)  # J2000 obliquity: equatorial -> ecliptic
SIGMA_ARCSEC = 0.73  # digest2's MPC.config, obserrC51 (WISE)
MIN_DISTANCE, MAX_DISTANCE = 0.05, 100.0  # AU
ALBEDOS = (0.06, 0.14, 0.30)  # visible geometric albedo: dark, typical, bright
THRESHOLD = 65.0  # D2 at or above: the MPC's NEOCP threshold since 2012

QPART = (.4, .7, .8, .9, 1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.67, 1.8, 2., 2.2, 2.4, 2.6, 2.8, 3., 3.2, 3.5,
         4., 4.5, 5., 5.5, 10., 20., 30., 40., 100.)
EPART = (.1, .2, .3, .4, .5, .7, .9, 1.1)
IPART = (2, 5, 10, 15, 20, 25, 30, 40, 60, 90, 180)
HPART = (6, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25.5)
SHAPE = (len(QPART), len(EPART), len(IPART), len(HPART))


def _a(q, e):
    return q / (1 - e)


CLASSES = {  # d2model.c
    "NEO": lambda q, e, i, h: q < 1.3,
    "N22": lambda q, e, i, h: (q < 1.3) & (h < 22.5),
    "N18": lambda q, e, i, h: (q < 1.3) & (h < 18.5),
    "Int": lambda q, e, i, h: (q < 1.3) | (e >= .5) | (i >= 40.) | (q * (1 + e) / (1 - e) > 10.),
    "MC": lambda q, e, i, h: (q < 1.67) & (q >= 1.3) & (q * (1 + e) / (1 - e) > 1.58),
    "Hun": lambda q, e, i, h: (e <= .18) & (i >= 16) & (i <= 34) & (_a(q, e) < 2) & (_a(q, e) > 1.78),
    "MB1": lambda q, e, i, h: (q >= 1.67) & (_a(q, e) < 2.5) & (_a(q, e) > 2.1) & (i < (_a(q, e) - 2.1) / .4 * 10 + 7),
    "MB2": lambda q, e, i, h: (e <= .45) & (i <= 20) & (_a(q, e) < 2.8) & (_a(q, e) > 2.5),
    "MB3": lambda q, e, i, h: (e <= .4) & (_a(q, e) > 2.8) & (_a(q, e) < 3.25) & (i < (_a(q, e) - 2.8) / .45 * 16 + 20),
    "Hil": lambda q, e, i, h: (i <= 18) & (e <= .4) & (_a(q, e) > 3.9) & (_a(q, e) < 4.02),
    "JTr": lambda q, e, i, h: (e <= .22) & (i <= 38) & (_a(q, e) > 5.05) & (_a(q, e) < 5.35),
}


class Model:
    """The binned population: per class, the whole model ("All") and the
    part not yet catalogued ("Unk"), with "SS" the whole solar system."""

    def __init__(self, path):
        import csv
        self.path = str(path)
        self.all, self.unk = {}, {}
        qi = {v: k for k, v in enumerate(QPART)}
        ei = {v: k for k, v in enumerate(EPART)}
        ii = {v: k for k, v in enumerate(IPART)}
        with open(path, newline="") as fh:
            rows = csv.reader(fh)
            next(rows)
            for r in rows:
                if len(r) < 5 + len(HPART):
                    continue
                tab = self.all if r[0] == "All" else self.unk
                m = tab.setdefault(r[1], np.zeros(SHAPE))
                q, e, i = qi[float(r[2])], ei[float(r[3])], ii[float(r[4])]
                m[q, e, i] = [float(x) if x else 0.0 for x in r[5:5 + len(HPART)]]

    def score(self, cls: str, inside: np.ndarray, outside: np.ndarray, noid: bool = True) -> float:
        """D2 for ``cls`` from the bins reached by orbits in it (``inside``,
        flat indexes) and by orbits not in it (``outside``)."""
        tab = self.unk if noid else self.all
        c, ss = tab[cls].ravel(), tab["SS"].ravel()
        s_in = c[inside].sum()
        s_out = (ss[outside] - c[outside]).sum()
        d = s_in + s_out
        return 100.0 * s_in / d if d > 0 else (100.0 if cls in ("Int", "NEO") else 0.0)


def _bins(q, e, i, h):
    """Flat bin indexes and a mask of the orbits inside the model's range."""
    iq = np.searchsorted(QPART, q, side="right")
    ie = np.searchsorted(EPART, e, side="right")
    ii = np.searchsorted(IPART, i, side="right")
    ih = np.minimum(np.searchsorted(HPART, h, side="right"), len(HPART) - 1)
    ok = (iq < len(QPART)) & (ie < len(EPART)) & (ii < len(IPART))
    flat = np.ravel_multi_index((np.minimum(iq, SHAPE[0] - 1), np.minimum(ie, SHAPE[1] - 1),
                                 np.minimum(ii, SHAPE[2] - 1), ih), SHAPE)
    return flat, ok


def _ecl(v):
    """Equatorial -> ecliptic (J2000), vectors along the last axis."""
    v = np.asarray(v, float)
    c, s = math.cos(EPS), math.sin(EPS)
    return np.stack([v[..., 0], c * v[..., 1] + s * v[..., 2], -s * v[..., 1] + c * v[..., 2]], -1)


def _unit(ra_rad, dec_rad):
    cd = math.cos(dec_rad)
    return np.array([math.cos(ra_rad) * cd, math.sin(ra_rad) * cd, math.sin(dec_rad)])


def two_obs(obs: list) -> tuple:
    """The 17th and 83rd percentile observations (digest2, space-based)."""
    n = len(obs)
    k = int((n - 1) // 6)
    return obs[k], obs[n - 1 - k]


def trial_orbits(obs: list, n_angle: int = 150, sigma_arcsec: float = SIGMA_ARCSEC) -> dict:
    """Every bound orbit through the tracklet's two observations, over the
    distance grid, the angle grid and the 9 offsets. ``obs``: dicts with
    mjd, ra, dec (deg) and sun_obs (heliocentric observer, equatorial AU),
    in time order. Returns arrays q, e, i (ecliptic, deg), d (distance from
    the observer at the first), r (from the Sun) and alpha (phase angle,
    deg) at the first."""
    o0, o1 = two_obs(obs)
    dt = o1["mjd"] - o0["mjd"]
    if dt <= 0:
        return {}
    S0, S1 = _ecl(o0["sun_obs"]), _ecl(o1["sun_obs"])
    err = math.radians(sigma_arcsec / 3600.0)
    dist = np.unique(np.concatenate([np.geomspace(MIN_DISTANCE, MAX_DISTANCE, 500),
                                     np.arange(MIN_DISTANCE, MAX_DISTANCE, 0.2)]))
    out = {k: [] for k in ("q", "e", "i", "d", "r", "alpha")}
    frac = (np.arange(n_angle) + 0.5) / n_angle
    for rx in (-1, 0, 1):
        for dx in (-1, 0, 1):
            u = []
            for o in (o0, o1):
                dec = math.radians(o["dec"]) + dx * err * 0.5
                ra = math.radians(o["ra"]) + rx * err * 0.5 * math.cos(dec)  # as offsetMotionVector
                u.append(_ecl(_unit(ra, dec)))
            u0, u1 = u
            r0 = S0[None] + dist[:, None] * u0[None]  # sun -> object at the first
            r0m = np.linalg.norm(r0, axis=1)
            p = r0 - S1[None]  # observer at the second -> object at the first
            pm = np.linalg.norm(p, axis=1)
            th = (p @ u1) / pm
            tz = np.arccos(np.clip(th, -1, 1))
            # angle limits: the bound orbits' range on the second line of sight
            aa = 1.0 / dt ** 2
            bb = -2.0 * pm * th * aa
            cc = pm ** 2 * aa - 2.0 * K * K / r0m
            dsc = bb * bb - 4 * aa * cc
            good = dsc > 0
            sd = np.sqrt(np.where(good, dsc, 0.0))
            ang = []
            for sgn in (-1, 1):
                d2 = (-bb + sgn * sd) / (2 * aa)
                nn = np.sqrt(np.maximum(d2 ** 2 + pm ** 2 - 2 * d2 * pm * th, 1e-30))
                ca = (nn ** 2 + pm ** 2 - d2 ** 2) / (2 * nn * pm)
                sa = d2 * np.sin(tz) / nn
                ang.append(2 * np.arctan2(sa, 1 + ca))
            a1, a2 = ang
            an = a1[:, None] + (a2 - a1)[:, None] * frac[None]  # (n_dist, n_angle)
            d2 = pm[:, None] * np.sin(an) / np.sin(math.pi - an - tz[:, None])
            v = (d2[..., None] * u1 - p[:, None, :]) / dt / K  # velocity / k
            r = np.broadcast_to(r0[:, None, :], v.shape)
            h = np.cross(r, v)
            hsq = (h * h).sum(-1)
            rm = r0m[:, None]
            temp = 2.0 - rm * (v * v).sum(-1)
            keep = good[:, None] & (rm < temp * 100.0) & np.isfinite(temp)
            with np.errstate(invalid="ignore", divide="ignore"):
                a = rm / temp
                e = np.sqrt(np.clip(1.0 - hsq * temp / rm, 0.0, None))
                inc = np.degrees(np.arccos(np.clip(h[..., 2] / np.sqrt(hsq), -1, 1)))
            keep &= (e <= 0.99) & np.isfinite(e) & np.isfinite(inc)
            dd = np.broadcast_to(dist[:, None], keep.shape)
            to_obs = -dist[:, None] * u0[None]  # object -> observer at the first
            cosa = (-(r0) * to_obs).sum(1) / (r0m * dist)
            alpha = np.degrees(np.arccos(np.clip(cosa, -1, 1)))
            out["q"].append((a * (1 - e))[keep])
            out["e"].append(e[keep])
            out["i"].append(inc[keep])
            out["d"].append(dd[keep])
            out["r"].append(np.broadcast_to(r0m[:, None], keep.shape)[keep])
            out["alpha"].append(np.broadcast_to(alpha[:, None], keep.shape)[keep])
    return {k: np.concatenate(v) for k, v in out.items()}


def official_orbits(engine, obs: list, v_mag: float = V_SEARCH) -> tuple:
    """(trial orbits, the official noid scores) from the ``digest2`` package
    for ``obs`` (as ``tracklet``), with r and alpha at the first of its two
    observations added for the thermal H."""
    from digest2.observation import Observation
    o = [Observation(mjd=x["mjd"], ra=x["ra"], dec=x["dec"], mag=v_mag, band="V", obscode="C51", spacebased=True,
                     earth_obs=list(np.asarray(x["sun_obs"]) - x["sun_earth"])) for x in obs]
    res = engine.classify_tracklet(o, collect_orbits=True)
    E = res.orbit_elements
    o0 = two_obs(obs)[0]
    u0 = _unit(math.radians(o0["ra"]), math.radians(o0["dec"]))
    d = np.asarray(E["d"], float)
    r0 = np.asarray(o0["sun_obs"])[None] + d[:, None] * u0[None]
    r = np.linalg.norm(r0, axis=1)
    cosa = (r0 * (d[:, None] * u0[None])).sum(1) / (r * d)  # sun->object . observer->object
    orb = {"q": np.asarray(E["q"]), "e": np.asarray(E["e"]), "i": np.asarray(E["i"]), "d": d, "r": r,
           "alpha": np.degrees(np.arccos(np.clip(cosa, -1, 1))), "H": np.asarray(E["H"])}
    return orb, {c: round(float(res.noid[c]), 1) for c in CLASSES}, {c: round(float(res.raw[c]), 1) for c in CLASSES}


def engine(out):
    """The official digest2 engine with the campaign's model files, or None
    without the package."""
    try:
        from digest2 import Digest2
    except ImportError:
        return None
    out = Path(out)
    return Digest2(model_path=str(out / MODEL_NAME), config_path=str(out / CONFIG_NAME),
                   obscodes_path=str(out / OBSCODES_NAME), repeatable=True)


def h_optical(V: float, orb: dict, G: float = 0.15) -> np.ndarray:
    """digest2's H at each orbit: from V at that distance and phase angle."""
    t = np.tan(np.radians(orb["alpha"]) / 2)
    phi = (1 - G) * np.exp(-3.33 * t ** 0.63) + G * np.exp(-1.87 * t ** 1.22)
    return V - 5 * np.log10(orb["d"] * orb["r"]) + 2.5 * np.log10(phi)


def h_thermal(w3_jy: float, orb: dict, albedo: float) -> np.ndarray:
    """H at each orbit from the W3 flux: the NEATM diameter at its distances
    and phase angle (beaming as the orbit step), at visible ``albedo``."""
    from . import orbit as O
    from . import value as V
    alpha = np.minimum(orb["alpha"], 150.0)
    eta = V.eta_default(alpha)
    T = O.T1AU * ((1 - O.BOND_A) / (eta * O.EMISSIVITY)) ** 0.25 / np.sqrt(orb["r"])
    f1 = np.exp(V._w3_table()(np.stack([np.log(T), np.radians(alpha)], -1))) / orb["d"] ** 2
    D = np.sqrt(w3_jy / np.maximum(f1, 1e-300))
    return 5 * np.log10(1329.0 / (np.maximum(D, 1e-6) * math.sqrt(albedo)))


def scores(model: Model, orb: dict, hs: list, classes=("NEO", "N22", "N18", "Int", "MC")) -> dict:
    """{class: {"noid": D2, "raw": D2}} from the trial orbits, each tagging
    its bin at every H in ``hs`` (one array per albedo, or one optical)."""
    out = {}
    q, e, inc = orb["q"], orb["e"], orb["i"]
    for c in classes:
        ins, outs = [], []
        for h in hs:
            flat, ok = _bins(q, e, inc, h)
            isc = CLASSES[c](q, e, inc, h)
            ins.append(flat[ok & isc])
            outs.append(flat[ok & ~isc])
        bi, bo = np.unique(np.concatenate(ins)), np.unique(np.concatenate(outs))
        out[c] = {"noid": round(model.score(c, bi, bo, True), 1), "raw": round(model.score(c, bi, bo, False), 1)}
    return out


def tracklet(doc: dict, det: int) -> list:
    """The detection's positions on the frames it used, with WISE's position."""
    fm = doc.get("frames") or []
    obs = []
    for k, f in enumerate(doc["detections"][det]["frames"]):
        if not f.get("used"):
            continue
        sc = fm[k].get("sun2sc") if k < len(fm) else None
        obs.append({"mjd": f["mjd"], "ra": f["ra_deg"], "dec": f["dec_deg"], "sun_obs": sc})
    if not obs:
        return obs
    for o, s in zip(obs, _sun_earth([o["mjd"] for o in obs])):
        o["sun_earth"] = s  # the official engine wants WISE from the Earth
        if o["sun_obs"] is None:  # searched before WISE's position was kept: the Earth's (< 1e-4 AU off)
            o["sun_obs"] = list(s)
    return sorted(obs, key=lambda o: o["mjd"])


def _sun_earth(mjds) -> np.ndarray:
    """Heliocentric Earth, equatorial AU, at UTC ``mjds``."""
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time
    t = Time(np.asarray(mjds, float), format="mjd", scale="utc")
    return (get_body_barycentric("earth", t).xyz.to_value("AU") - get_body_barycentric("sun", t).xyz.to_value("AU")).T


def classify(model: Model, doc: dict, det: int, v_mag: Optional[float] = None, eng=None) -> Optional[dict]:
    """digest2 scores of detection ``det``: thermal H (always) and optical
    (with ``v_mag``: the official engine's own scores when ``eng``);
    with the trial orbits' count and where they came from."""
    from . import orbit as O
    obs = tracklet(doc, det)
    x = doc["detections"][det]
    if len(obs) < 2 or not x.get("mag"):
        return None
    w3 = O.to_jy(x["mag"], "3")
    res = {"arc_h": round((obs[-1]["mjd"] - obs[0]["mjd"]) * 24, 2), "engine": "official" if eng else "port"}
    if eng is not None:
        orb, _, _ = official_orbits(eng, obs)
        if v_mag is not None:
            _, noid, raw = official_orbits(eng, obs, v_mag)
            res["optical"] = {c: {"noid": noid[c], "raw": raw[c]} for c in ("NEO", "N22", "N18", "Int", "MC")}
    else:
        orb = trial_orbits(obs)
        if v_mag is not None and orb:
            res["optical"] = scores(model, orb, [h_optical(v_mag, orb)])
    res["n_orbits"] = int(len(orb["q"])) if orb else 0
    if res["n_orbits"]:
        res["thermal"] = scores(model, orb, [h_thermal(w3, orb, p) for p in ALBEDOS])
    return res


def run(out, db=None, ids=None, log=print) -> dict:
    """Score the detections ``ids`` (default: every one detected) and keep
    the results in ``digest2.json`` (by candidate id; done ones are kept)."""
    from . import campaign as C
    out = Path(out)
    db = db or C.connect(out)
    model = Model(out / MODEL_NAME)
    eng = engine(out)
    path = out / RESULTS_NAME
    done = json.loads(path.read_text()) if path.exists() else {}
    q = "SELECT id, visit_dir, det, known_v FROM candidates"
    rows = db.execute(q + (f" WHERE id IN ({','.join('?' * len(ids))})" if ids else "") + " ORDER BY visit_dir",
                      tuple(ids or ())).fetchall()
    todo = [r for r in rows if str(r["id"]) not in done]
    doc, cur = None, None
    for n, r in enumerate(todo):
        if r["visit_dir"] != cur:
            cur = r["visit_dir"]
            try:
                doc = json.loads((Path(cur) / "detections.json").read_text())
            except (OSError, ValueError):
                doc = None
        if doc is None or r["det"] >= len(doc["detections"]):
            continue
        res = classify(model, doc, r["det"], r["known_v"], eng)
        if res is not None:
            done[str(r["id"])] = res
        if (n + 1) % 100 == 0:
            path.write_text(json.dumps(done))
            log(f"digest2: {n + 1} of {len(todo)}")
    path.write_text(json.dumps(done))
    if eng is not None:
        eng.close()
    return done


# ---- digest2 against the orbit step's P(NEO)

P_LOW, P_HIGH = 0.1, 0.5  # P(NEO) thresholds compared with D2 >= THRESHOLD
MB_GROUPS = ("MB inner", "MB middle", "MB outer", "Cybele", "Hilda")


def _stratum(cls: str) -> str:
    """The sampling stratum of an orbit class (``plots.orbit_class``): the
    main belt was sampled, the rest scored whole."""
    return "main belt" if cls in MB_GROUPS else cls


def _wauc(s, y, w) -> float:
    """Weighted area under the ROC curve (Mann-Whitney, ties half): the
    chance a random NEO outscores a random other asteroid."""
    s, y, w = np.asarray(s, float), np.asarray(y, bool), np.asarray(w, float)
    pos, neg, wn = s[y], s[~y], w[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    o = np.argsort(neg)
    neg, cw = neg[o], np.concatenate([[0.0], np.cumsum(wn[o])])
    lo, hi = np.searchsorted(neg, pos, "left"), np.searchsorted(neg, pos, "right")
    beat = cw[lo] + 0.5 * (cw[hi] - cw[lo])
    return float(np.sum(w[y] * beat) / (w[y].sum() * wn.sum()))


def _roc(s, y, w) -> list:
    """[[false-alarm rate, NEOs caught], ...] over every threshold, weighted."""
    s, y, w = np.asarray(s, float), np.asarray(y, bool), np.asarray(w, float)
    o = np.argsort(-s, kind="stable")
    s, y, w = s[o], y[o], w[o]
    tp, fp = np.cumsum(w * y) / max((w * y).sum(), 1e-12), np.cumsum(w * ~y) / max((w * ~y).sum(), 1e-12)
    last = np.r_[s[1:] != s[:-1], True]  # one point per distinct score
    return [[0.0, 0.0]] + [[round(float(a), 5), round(float(b), 5)] for a, b in zip(fp[last], tp[last])]


def _at(s, y, w, thr) -> dict:
    s, y, w = np.asarray(s, float), np.asarray(y, bool), np.asarray(w, float)
    f = s >= thr
    return {"neo": int((f & y).sum()), "n_neo": int(y.sum()), "neo_frac": float(f[y].mean()) if y.any() else None,
            "other": int((f & ~y).sum()), "n_other": int((~y).sum()),
            "other_frac": float((w * (f & ~y)).sum() / (w * ~y).sum()) if (~y).any() else None}


def compare(out, db=None, visits=None) -> dict:
    """digest2 (``digest2.json``, from ``run``) against the orbit step's
    P(NEO), without fetching anything.

    Catalogued: the confirmed catalogued detections scored, by SkyBoT's
    class (NEA or not), on how well each score picks out the NEAs: weighted
    ROC curves and their areas, and the share caught and falsely flagged at
    D2 >= 65 and P(NEO) >= 0.1, 0.5. The main belt was scored as a sample;
    each stratum is weighted by its confirmed detections over those scored,
    so the false-alarm rates are those of all the confirmed catalogued
    detections. Uncatalogued: per verdict, how often each flags one and how
    well they agree; and the confirmed and likely flagged by either, with
    both scores."""
    from . import campaign as C
    from . import plots as P
    out = Path(out)
    path = out / RESULTS_NAME
    if not path.exists():
        return {}
    res = {int(k): v for k, v in json.loads(path.read_text()).items() if v.get("n_orbits") and v.get("thermal")}
    if not res:
        return {}
    db = db or C.connect(out)
    visits = visits if visits is not None else P.load_visits(out, db)
    cls_at = {(d, c[6]): c[1] for d, v in visits.items() for c in v.get("crossed", []) if c[5] and c[6] >= 0}
    rows = {r["id"]: dict(r) for r in db.execute(
        "SELECT id, visit_dir, det, status, verdict, ra, dec, t_ref, rate, score, mag, p_neo, p_neo_flat, "
        "p_real, known_name FROM candidates")}
    for r in rows.values():
        r["cls"] = cls_at.get((r["visit_dir"], r["det"]))

    def d2(i, kind="thermal"):
        x = (res.get(i) or {}).get(kind)
        return None if x is None else float(x["NEO"]["noid"])

    # catalogued: the confirmed ones of a known class
    conf = [r for r in rows.values() if r["status"] == "known" and r["verdict"] == "confirmed" and r["cls"]]
    pop = collections.Counter(_stratum(r["cls"]) for r in conf)
    cat = [r for r in conf if r["id"] in res]
    got = collections.Counter(_stratum(r["cls"]) for r in cat)
    wt = {k: pop[k] / got[k] for k in got}
    out_d = {"scored": len(res), "engine": collections.Counter(v.get("engine") for v in res.values()).most_common(1)[0][0],
             "threshold": THRESHOLD, "p_low": P_LOW, "p_high": P_HIGH, "albedos": list(ALBEDOS),
             "population": dict(pop), "sampled": dict(got)}
    sets = {}
    for name, sel in (("all", cat), ("orbit", [r for r in cat if r["p_neo"] is not None])):
        y = np.array([r["cls"] == "NEA" for r in sel], bool)
        w = np.array([wt[_stratum(r["cls"])] for r in sel])
        s = {"thermal": np.array([d2(r["id"]) for r in sel], float),
             "optical": np.array([-1.0 if d2(r["id"], "optical") is None else d2(r["id"], "optical") for r in sel])}
        if name == "orbit":
            s["p_neo"] = np.array([r["p_neo"] for r in sel], float)
            s["p_neo_flat"] = np.array([-1.0 if r["p_neo_flat"] is None else r["p_neo_flat"] for r in sel])
        e = {"n": len(sel), "n_neo": int(y.sum()), "n_other_weighted": float(w[~y].sum()),
             "auc": {k: _wauc(v, y, w) for k, v in s.items()},
             "roc": {k: _roc(v, y, w) for k, v in s.items()},
             "d2": _at(s["thermal"], y, w, THRESHOLD), "d2_optical": _at(s["optical"], y, w, THRESHOLD)}
        if name == "orbit":
            e["p_low"], e["p_high"] = _at(s["p_neo"], y, w, P_LOW), _at(s["p_neo"], y, w, P_HIGH)
            for key, sc, thr in (("d2_by_class", s["thermal"], THRESHOLD), ("p_by_class", s["p_neo"], P_HIGH),
                                 ("p_low_by_class", s["p_neo"], P_LOW)):
                c = collections.Counter()
                for r, v, ww in zip(sel, sc, w):
                    if v >= thr and r["cls"] != "NEA":
                        c[r["cls"]] += ww
                e[key] = {k: round(v) for k, v in c.most_common()}
            e["neos"] = sorted(({"id": r["id"], "name": r["known_name"], "rate": r["rate"], "d2": d2(r["id"]),
                                 "p_neo": r["p_neo"]} for r in sel if r["cls"] == "NEA"),
                               key=lambda o: (o["name"] or "", o["id"]))
        sets[name] = e
    out_d["catalogued"] = sets

    # uncatalogued, per verdict
    unc = [r for r in rows.values() if (r["status"] or "") != "known"]
    out_d["uncatalogued_total"] = len(unc)
    out_d["uncatalogued_scored"] = sum(r["id"] in res for r in unc)
    by = {}
    for name, vs in (("real", ("confirmed", "likely")), ("discarded", ("rejected",)), ("unreviewed", (None,))):
        sel = [r for r in unc if r["verdict"] in vs and r["id"] in res]
        dd = np.array([d2(r["id"]) for r in sel], float)
        pn = np.array([np.nan if r["p_neo"] is None else r["p_neo"] for r in sel], float)
        has = ~np.isnan(pn)
        a, b = dd[has] >= THRESHOLD, pn[has] >= P_HIGH
        e = {"n": len(sel), "d2_flag": int((dd >= THRESHOLD).sum()), "with_p": int(has.sum()),
             "p_flag": int(b.sum()), "both": int((a & b).sum()), "d2_only": int((a & ~b).sum()),
             "p_only": int((~a & b).sum()), "neither": int((~a & ~b).sum()),
             "d2_flag_no_p": int((dd[~has] >= THRESHOLD).sum())}
        if has.sum() > 2:
            from scipy.stats import spearmanr
            e["spearman"] = float(spearmanr(dd[has], pn[has])[0])
        if name == "real":
            e["points"] = [[round(float(x), 2), round(float(p), 5)] for x, p in zip(dd[has], pn[has])]
            e["no_p"] = [round(float(x), 2) for x in dd[~has]]
        by[name] = e
    out_d["uncatalogued"] = by
    cat_pts = sets.get("orbit")
    if cat_pts:  # the catalogued as context in the scatter: NEAs, and the rest
        sel = [r for r in cat if r["p_neo"] is not None]
        out_d["catalogued_points"] = [[round(d2(r["id"]), 2), round(float(r["p_neo"]), 5), r["cls"] == "NEA"]
                                      for r in sel]

    flagged = []
    for r in unc:
        if r["verdict"] not in ("confirmed", "likely") or r["id"] not in res:
            continue
        a = d2(r["id"]) >= THRESHOLD
        b = r["p_neo"] is not None and r["p_neo"] >= P_HIGH
        if not (a or b):
            continue
        flagged.append({"id": r["id"], "verdict": r["verdict"], "t_ref": r["t_ref"], "ra": r["ra"], "dec": r["dec"],
                        "mag": r["mag"], "rate": r["rate"], "score": r["score"], "d2": d2(r["id"]),
                        "d2_mc": float(res[r["id"]]["thermal"]["MC"]["noid"]), "p_neo": r["p_neo"],
                        "p_neo_flat": r["p_neo_flat"], "p_real": r["p_real"],
                        "by": "both" if a and b else ("digest2" if a else ("P(NEO)" if b else "")),
                        "arc_h": res[r["id"]].get("arc_h")})
    order = {"both": 0, "P(NEO)": 1, "digest2": 2}
    flagged.sort(key=lambda o: (order[o["by"]] if o["p_neo"] is not None else 3, -(o["p_neo"] or 0), -o["d2"]))
    out_d["flagged"] = flagged
    return out_d


def compare_text(c: dict) -> str:
    """The comparison in a few sentences."""
    if not c or not c.get("catalogued", {}).get("orbit"):
        return ""
    o, a = c["catalogued"]["orbit"], c["catalogued"]["all"]
    r = c["uncatalogued"]["real"]
    dis = c["uncatalogued"]["discarded"]

    def pc(x):
        return "–" if x is None else f"{100 * x:.0f}%"

    def pc1(x):
        return "–" if x is None else f"{100 * x:.1f}%"
    t = (f"On the {o['n']:,} confirmed catalogued detections with both scores ({o['n_neo']} of near-Earth asteroids), "
         f"P(NEO) separates the NEAs from the rest with an area under the ROC curve of {o['auc']['p_neo']:.3f} "
         f"({o['auc']['p_neo_flat']:.3f} with a flat prior), digest2 with {o['auc']['thermal']:.3f} with H from the W3 "
         f"flux and {o['auc']['optical']:.3f} with H from the predicted V, as the MPC runs it "
         f"({a['auc']['thermal']:.3f} and {a['auc']['optical']:.3f} on all {a['n']:,} scored, {a['n_neo']} NEAs). "
         f"At the MPC's threshold, D2 ≥ {c['threshold']:g} catches {pc(o['d2']['neo_frac'])} of the NEAs and flags "
         f"{pc1(o['d2']['other_frac'])} of the other asteroids; P(NEO) ≥ {c['p_low']:g} catches "
         f"{pc(o['p_low']['neo_frac'])} and flags {pc1(o['p_low']['other_frac'])}, P(NEO) ≥ {c['p_high']:g} "
         f"{pc(o['p_high']['neo_frac'])} and {pc1(o['p_high']['other_frac'])}.")
    top = ", ".join(f"{k} {v:,}" for k, v in list(o["d2_by_class"].items())[:3])
    if top:
        t += f" digest2's false alarms are mostly {top} (weighted to all the confirmed catalogued detections)."
    if r.get("with_p"):
        t += (f" Of the {r['n']:,} uncatalogued detections confirmed or judged likely, {r['with_p']:,} have both "
              f"scores: both flag {r['both']}, only digest2 {r['d2_only']}, only P(NEO) {r['p_only']}; their rank "
              f"correlation is {r.get('spearman', float('nan')):.2f}. Of those without an orbit fit, digest2 flags "
              f"{r['d2_flag_no_p']:,}.")
    if dis.get("n"):
        t += (f" digest2 assumes a real object: {dis['d2_flag']:,} of the {dis['n']:,} discarded detections score "
              f"D2 ≥ {c['threshold']:g}, so it means something only once a detection is judged real.")
    return t
