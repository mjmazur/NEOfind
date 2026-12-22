"""Result plots of a campaign: ``neowise plots OUT`` (PNGs) and the review
page's Plots tab (``data``, drawn in the browser).

* Completeness: of the catalogued asteroids that crossed the searched
  fields (on at least ``MIN_FRAMES`` frames), the fraction found, against
  the signal the detector measures at the asteroid's predicted track, its
  rate, and its orbit class. This is the search's detection limit.
* Motion: each confirmed or likely detection's motion in ecliptic
  coordinates (degrees per day in longitude and latitude). Catalogued main-
  belt asteroids form a tight clump; a detection not catalogued far from
  it moves unlike a main-belt asteroid, the first sign of an NEO.
* Gallery: the confirmed and likely detections not catalogued, with their
  cutout sheets, most unusual motion first.
* Astrometry: the confirmed and likely catalogued detections' positions
  minus the catalogue's (SkyBoT, shifted to the spacecraft) on the frames
  they were measured on; what the MPC submission's positions are worth.
* Before discovery: for each catalogued asteroid confirmed (or likely),
  its discovery date minus the date of the earliest WISE image it was
  found on: those to the right were seen by WISE before anyone discovered
  them. Numbered asteroids use their credited discovery (JPL's Small-Body
  Database, kept in ``OUT/discovery_cache.json``); unnumbered ones, which
  have none, the date their provisional designation encodes.

and, to check the search itself:

* Scores: the track scores of the detections by verdict, and the fraction
  of those reviewed judged real (confirmed or likely) by score. The review
  goes in a random order, so this also estimates how many of the ones not
  yet reviewed are real.
* Brightness: the W3 magnitudes of the catalogued confirmed detections and
  of those not catalogued.
* Galactic latitude: detections per visit, catalogued or not, by the
  field's galactic latitude: crowded star fields make false tracks.
* Along the ecliptic: each visit's detections by ecliptic longitude, with
  the galactic plane's crossings marked.
* Solar system: where the catalogued asteroids found were, seen from
  above the ecliptic, by orbit class; grey, every catalogued asteroid on a
  searched field.
* Progress: visits searched and detections over time (from the campaign's
  log), with the times the campaign wasn't running shaded.

What each visit contributes is read once from its detections.json and
known.json (about 1.3 MB a visit) and kept in ``OUT/plots_cache.json``.
"""

import collections
import functools
import json
import math
import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import campaign as C


# ------------------------------------------------------------ sentence case

LOWER_OK = {"km", "mag", "deg", "arcsec", "au", "mjd", "ra", "dec", "vs", "e.g.", "i.e."}  # kept as they are


def sentence_case_text(t: str) -> str:
    """``t`` in sentence case, as the journals ask of axis labels, legends
    and titles: the first letter capitalised, except where the text starts
    with a symbol (x, z, Δ, dλ, |...|, %, a digit), mathtext or a unit; and
    "Galactic" (our Galaxy) capitalised anywhere."""
    if not t:
        return t
    t = re.sub(r"\bgalactic\b", "Galactic", t)
    m = re.match(r"(\s*)([^\W\d_]+)", t)
    if not m or "$" in t[:m.end()]:
        return t
    w = m.group(2)
    if (len(w) < 2 or not w.isascii() or not w.islower() or w in LOWER_OK
            or (m.end() < len(t) and t[m.end()] in "_^/'")):
        return t
    return t[:m.start(2)] + w[0].upper() + t[m.start(2) + 1:]


def sentence_case(fig) -> int:
    """Every axis label, title, legend entry and title, category tick label
    and text in ``fig`` in sentence case (``sentence_case_text``); how many
    were changed."""
    import matplotlib.ticker as mt
    n = 0

    def fix(txt):
        nonlocal n
        if txt is None:
            return
        old = txt.get_text()
        new = sentence_case_text(old)
        if new != old:
            txt.set_text(new)
            n += 1

    for t in fig.texts:
        fix(t)
    if getattr(fig, "_suptitle", None) is not None:
        fix(fig._suptitle)
    for ax in fig.axes:
        fix(ax.xaxis.label), fix(ax.yaxis.label)
        for t in (ax.title, ax._left_title, ax._right_title):
            fix(t)
        for t in ax.texts:
            fix(t)
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                fix(t)
            fix(leg.get_title())
        for axis in (ax.xaxis, ax.yaxis):  # category labels (fixed), not numbers
            f = axis.get_major_formatter()
            if isinstance(f, mt.FixedFormatter):
                new = [sentence_case_text(str(x)) for x in f.seq]
                n += sum(a != b for a, b in zip(new, f.seq))
                f.seq = new
            elif isinstance(f, mt.FuncFormatter) and not getattr(f.func, "_sentence", False):  # labels given as a list
                g = lambda x, pos=None, h=f.func: sentence_case_text(h(x, pos))
                g._sentence = True
                f.func = g
    for leg in fig.legends:
        for t in leg.get_texts():
            fix(t)
        fix(leg.get_title())
    return n

CACHE_NAME = "plots_cache.json"
CACHE_VERSION = 10
MIN_FRAMES = 3  # the detector's fewest frames for a track
OBLIQUITY = 23.4392911
WISE_PIXEL = 2.75  # arcsec
from neodetect.io import WISE_W3_CENTROID_OFFSET_PX as WISE_CENTROID_FIX  # corrected in the astrometry
SNR_EDGES = (2, 4, 6, 8, 10, 12, 15, 20, 30, 50, 100)
RATE_EDGES = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 2.0, 5.0)
CLASS_ORDER = ("Hungaria", "MB inner", "MB middle", "MB outer", "Cybele", "Hilda", "Trojan",
               "Mars-crosser", "NEA", "other")
# Categorical slots 1 and 2 of the reference palette, light surface (as the sky map)
COLORS = {"catalogued": "#2a78d6", "not catalogued": "#eb6834"}


def orbit_class(c: str) -> str:
    """SkyBoT's class, grouped: "MB>Inner" -> "MB inner", "NEA>Apollo" -> "NEA"."""
    c = c or ""
    if c.startswith("NEA"):
        return "NEA"
    if c.startswith("MB>"):
        sub = c[3:]
        return {"Inner": "MB inner", "Middle": "MB middle", "Outer": "MB outer"}.get(sub, sub)
    if c == "Mars-Crosser":
        return "Mars-crosser"
    return c if c in ("Hungaria", "Trojan") else "other"


# ---- reading the visits

def _frame_jacobians(known: list, n: int):
    """Per frame, the native px -> (east, north) arcsec matrix, fitted to
    the catalogued positions SkyBoT put on it (their x, y come from the
    frame's WCS); frames with too few: the visit's median (the frames of a
    visit share their orientation). None if no frame has enough."""
    J = [None] * n
    for k in range(n):
        pts = [(p["x"], p["y"], p["ra_deg"], p["dec_deg"]) for a in known
               for p in a.get("frames", [])[k:k + 1] if p.get("in_frame") and p.get("x") is not None]
        if len(pts) < 4:
            continue
        P = np.array(pts, float)
        A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
        if np.linalg.matrix_rank(A[:, :2] - A[:, :2].mean(0)) < 2:
            continue
        e = ((P[:, 2] - P[0, 2] + 180.0) % 360.0 - 180.0) * math.cos(math.radians(P[:, 3].mean())) * 3600.0
        m = np.array([np.linalg.lstsq(A, e, rcond=None)[0][:2],
                      np.linalg.lstsq(A, (P[:, 3] - P[0, 3]) * 3600.0, rcond=None)[0][:2]])
        if abs(abs(np.linalg.det(m)) / WISE_PIXEL ** 2 - 1.0) < 0.1:  # a plausible fit: about 2.75" px
            J[k] = m
    good = [m for m in J if m is not None]
    if not good:
        return None
    med = np.median(np.array(good), axis=0)
    return [m if m is not None else med for m in J]


def _centroid_fix(doc: dict, known: list):
    """Per frame, the (east, north) arcsec to subtract from a detection's
    position for the WISE centroid offset (``neodetect.io``) it was found
    without: its band's offset minus the one used (``centroid_offset_px``);
    None if nothing to correct or no frame's orientation is known."""
    from neodetect.io import wise_centroid_offset
    frames = doc.get("frames") or []
    used = (doc.get("stats") or {}).get("centroid_offset_px") or [[0.0, 0.0]] * len(frames)
    band = [re.search(r"-w(\d)-", f.get("path", "")) for f in frames]
    delta = [np.subtract(wise_centroid_offset(b and b.group(1)), u) for b, u in zip(band, used)]
    if not frames or not any(np.any(d) for d in delta):
        return None
    J = _frame_jacobians(known, len(frames))
    if J is None:
        return None
    return [tuple(m @ d) for m, d in zip(J, delta)]

def _visit_summary(d: Path) -> dict:
    """What the plots need from one visit: every catalogued asteroid that
    crossed it (found or not), and the catalogued detections' residuals."""
    doc = json.loads((d / "detections.json").read_text())
    try:
        known = json.loads((d / "known.json").read_text())["asteroids"]
    except (OSError, ValueError, KeyError):
        known = []
    by_id = {str(a["id"]): a for a in known}
    found = {str(x["known_id"]): i for i, x in enumerate(doc["detections"])
             if x["detected"] and x.get("known_id") is not None}
    crossed = []
    for k in doc.get("known_eval", []):
        a = by_id.get(str(k["id"]), {})
        on = [p for p in a.get("frames", []) if p["in_frame"]] or a.get("frames", [])
        mid = on[len(on) // 2] if on else None
        # [id, class, rate, frames covered, signal at the track, found, its detection, distance (AU),
        #  ra, dec, mjd, then heliocentric ecliptic x, y (AU)]
        crossed.append([str(k["id"]), orbit_class(a.get("class")), k["rate_deg_day"], k["n_frames_covered"],
                        k["measured_at_truth"], str(k["id"]) in found, found.get(str(k["id"]), -1),
                        a.get("dist_au"), mid and round(mid["ra_deg"], 5), mid and round(mid["dec_deg"], 5),
                        mid and round(mid["mjd"], 5)])
    where = [c for c in crossed if c[7] is not None and c[10] is not None]
    if where:
        x, y = heliocentric(*zip(*[(c[8], c[9], c[7], c[10]) for c in where]))
        for c, p, q in zip(where, x, y):
            c += [round(float(p), 3), round(float(q), 3)]
    astrom = {}
    fix = _centroid_fix(doc, known)
    for aid, i in found.items():
        a, x = by_id.get(aid), doc["detections"][i]
        if a is None:
            continue
        res, errs = [], []
        for k, (p, q) in enumerate(zip(a["frames"], x["frames"])):
            if not (p["in_frame"] and q["used"]):
                continue
            dra = ((q["ra_deg"] - p["ra_deg"] + 180.0) % 360.0 - 180.0) * math.cos(math.radians(p["dec_deg"]))
            e, n = dra * 3600.0, (q["dec_deg"] - p["dec_deg"]) * 3600.0
            if fix is not None:
                e, n = e - fix[k][0], n - fix[k][1]
            res.append([round(e, 3), round(n, 3)])
        errs = [e for e, p in zip(a.get("err") or [], a["frames"]) if p["in_frame"]]
        if res:
            astrom[str(i)] = {"class": orbit_class(a.get("class")), "res": res,
                              "eph_err": max(errs) if errs else a.get("err_arcsec"), "fixed": fix is not None}
    return {"crossed": crossed, "astrom": astrom, "orbits": _orbit_summaries(doc, by_id),
            "dets": _single_frame(doc), "kin": _geometry(doc, known), "stats": _stage_counts(doc),
            "comets": _comets(doc, known)}


COMET_NEAR_ARCSEC = 60.0  # a detection this close to a comet (or 3x its ephemeris error) along >= 2 frames: compared
COMET_MATCH_ARCSEC = 10.0  # within this (or 3x the ephemeris error) and ...
COMET_RATE_FRAC = 0.25  # ... at a rate this close: the comet itself; farther or faster/slower: possibly
COMET_BRIGHT = 8.0  # the stacked signal at a comet's predicted track (score scale) that a search should find


def _comets(doc: dict, known: list) -> list:
    """Every comet (SkyBoT class "Comet") on at least two of the visit's
    frames, with the stacked signal along its predicted track
    (``known_eval``) and the nearest detection to it frame by frame. A
    comet that is also numbered as an asteroid (107P = (4015), 362P =
    (457175)) may be matched under its asteroid name; the frame-by-frame
    distance finds it either way."""
    ev = {str(k["id"]): k for k in doc.get("known_eval", [])}
    out = []
    for a in known:
        if "comet" not in (a.get("class") or "").lower():
            continue
        on = [p for p in a["frames"] if p.get("in_frame")]
        if len(on) < 2:
            continue
        best = None
        for i, x in enumerate(doc["detections"]):
            if not x.get("detected"):
                continue
            ds = [math.hypot(((q["ra_deg"] - p["ra_deg"] + 180.0) % 360.0 - 180.0) * math.cos(math.radians(p["dec_deg"])),
                             q["dec_deg"] - p["dec_deg"]) * 3600.0
                  for p, q in zip(a["frames"], x["frames"])
                  if p.get("in_frame") and q.get("used") and q.get("ra_deg") is not None]
            if len(ds) >= 2:
                sep = float(np.median(ds))
                if best is None or sep < best[1]:
                    best = (i, sep, x["rate_deg_day"])
        err = a.get("err_arcsec")
        near = max(COMET_NEAR_ARCSEC, 3 * (err or 0))
        mid = on[len(on) // 2]
        k = ev.get(str(a["id"]), {})
        out.append({"name": a["name"], "id": str(a["id"]), "frames": len(on), "rate": round(a["rate_deg_day"], 4),
                    "dist_au": a.get("dist_au"), "v": a.get("v_mag") if math.isfinite(a.get("v_mag") or math.nan) else None,
                    "err": err, "at_track": k.get("measured_at_truth"), "mjd": round(mid["mjd"], 5),
                    "ra": round(mid["ra_deg"], 5), "dec": round(mid["dec_deg"], 5),
                    "stack_rate_max": (doc.get("stats") or {}).get("stack_rate_max"),
                    "det": best[0] if best and best[1] <= near else None,
                    "sep": round(best[1], 1) if best and best[1] <= near else None,
                    "det_rate": round(best[2], 4) if best and best[1] <= near else None})
    return out


Z_SINGLE = 5.0  # a confident detection on one frame alone


def _single_frame(doc: dict) -> dict:
    """Each detection's signal frame by frame (the detector's z on each frame
    used, on the score's scale: score ~ sqrt(sum z^2)): [best z, frames
    with z >= ``Z_SINGLE``, frames used]."""
    out = {}
    for i, x in enumerate(doc["detections"]):
        z = [f["z"] for f in x.get("frames") or [] if f.get("used") and f.get("z") is not None]
        if x.get("detected") and z:
            out[str(i)] = [round(max(z), 2), sum(v >= Z_SINGLE for v in z), len(z)]
    return out


def _geometry(doc: dict, known: list) -> dict:
    """Each catalogued asteroid on the visit: [name, predicted V, distance
    from WISE, from the Sun (AU), phase angle (deg)] at its middle frame."""
    from . import orbit as O
    fm = doc.get("frames") or []
    out = {}
    for a in known:
        on = [p for p in a.get("frames", []) if p.get("in_frame")] or a.get("frames", [])
        mid = on[len(on) // 2] if on else None
        delta = a.get("dist_au")
        sc = mid and (fm[mid["frame"]] if mid.get("frame") is not None and mid["frame"] < len(fm) else {}).get("sun2sc")
        r = alpha = None
        if sc and delta:
            S = np.array(sc)
            R = S + delta * O._unit(mid["ra_deg"], mid["dec_deg"])
            r = float(np.linalg.norm(R))
            alpha = math.degrees(math.acos(max(-1.0, min(1.0, float(R @ (R - S)) / (r * delta)))))
        v = a.get("v_mag")
        out[str(a["id"])] = [a.get("name"), None if v is None or v != v else v, delta,
                             None if r is None else round(r, 4), None if alpha is None else round(alpha, 2)]
    return out


def _stage_counts(doc: dict) -> dict:
    """How many candidates each stage of the detector had in the visit."""
    st = doc.get("stats") or {}
    return {"frames": len(doc.get("frames") or []), "tracklets": st.get("n_tracklets"),
            "stack": st.get("n_stack_candidates"), "seeds": st.get("n_seeds"), "refined": st.get("n_refined"),
            "detected": sum(1 for x in doc["detections"] if x.get("detected")),
            "timing": st.get("timing") or {}, "detect_s": st.get("detect_s")}


ORBIT_KEYS = ("a", "e", "i", "q", "r_helio", "rho")
QUANTS = ("p2.5", "p16", "p50", "p84", "p97.5")


def _orbit_summaries(doc: dict, by_id: dict) -> dict:
    """Each detected track's orbit fit (``neowise orbit``), compact: its
    quality, the variants' quantiles and P(NEO), sample orbits (tracks not
    catalogued only), and for catalogued ones with a W4 flux the measured
    W3/W4 ratio over the thermal model's at the catalogued distance."""
    from . import orbit as O
    out = {}
    for i, x in enumerate(doc["detections"]):
        o = x.get("orbit")
        if not (x.get("detected") and o):
            continue
        v = {}
        for name in C.ORBIT_VARIANTS:
            sm = o.get(name) or {}
            if "a" in sm:
                v[name] = {k: [sm[k][q] for q in QUANTS] for k in ORBIT_KEYS if k in sm}
                v[name]["p_neo"] = sm.get("p_neo")
        rec = {"n": o.get("n_obs"), "chi2": o.get("chi2_min"), "dof": o.get("dof"), "arc_h": o.get("arc_h"),
               "thermal": "thermal" in o, "v": v, "kid": None if x.get("known_id") is None else str(x["known_id"]),
               "gk": O.group_key(o), "n_det": len((o.get("group") or {}).get("members") or [None])}
        if rec["kid"] is None:
            rec["samples"] = o.get("samples") or {}
        th = o.get("thermal")
        a = by_id.get(rec["kid"]) if rec["kid"] else None
        ast = x.get("astrometry") or []
        fm = doc.get("frames") or []
        if th and a and a.get("dist_au") and ast and th["w4_jy"] > 3 * th["w4_err_jy"]:
            mid = ast[len(ast) // 2]
            sc = (fm[mid["frame"]] if mid["frame"] < len(fm) else {}).get("sun2sc")
            if sc:
                Ov = np.array(sc)
                r = Ov + a["dist_au"] * O._unit(mid["ra"], mid["dec"])
                rn = float(np.linalg.norm(r))
                alpha = math.acos(float(-r @ (Ov - r)) / (rn * float(np.linalg.norm(Ov - r))))
                model = O.RED_SOURCE * float(np.ravel(O.thermal_ratio(np.array([rn]), alpha,
                                                                      0.79 + 0.011 * math.degrees(alpha)))[0])
                rec["ratio_cal"] = round((th["w3_jy"] / th["w4_jy"]) / model, 4)
                rec["r_true"] = round(rn, 4)
        out[str(i)] = rec
    return out


def load_visits(out, db=None, cache_path=None) -> dict:
    """{visit dir: summary} for every searched visit, from the cache where
    the visit's detections.json hasn't changed since."""
    out = Path(out)
    cache_path = Path(cache_path) if cache_path else out / CACHE_NAME
    try:
        cache = json.loads(cache_path.read_text())
        if cache.get("version") != CACHE_VERSION:
            cache = {}
    except (OSError, ValueError):
        cache = {}
    old = cache.get("visits", {})
    db = db or C.connect(out)
    dirs = [r[0] for r in db.execute("SELECT dir FROM visits WHERE status='done' ORDER BY dir")]
    visits, changed = {}, False
    for d in dirs:
        p = Path(d) / "detections.json"
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        v = old.get(d)
        if v is None or v["mtime"] != mtime:
            try:
                v = dict(_visit_summary(Path(d)), mtime=mtime)
            except (OSError, ValueError, KeyError):
                continue
            changed = True
        visits[d] = v
    if changed or len(visits) != len(old):
        tmp = cache_path.with_name(cache_path.name + ".part")
        tmp.write_text(json.dumps({"version": CACHE_VERSION, "visits": visits}))
        tmp.replace(cache_path)
    return visits


# ---- the four plots' data

def _wilson(k: int, n: int, z: float = 1.0):
    """The fraction k/n and its 68% (z=1) Wilson interval."""
    if n == 0:
        return None, None, None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, min(p, max(0.0, mid - half)), max(p, min(1.0, mid + half))


def _binned(rows, value, edges, labels=None):
    out = []
    for i, (lo, hi) in enumerate(zip((-math.inf,) + tuple(edges), tuple(edges) + (math.inf,))):
        sel = [r for r in rows if r[value] is not None and lo <= r[value] < hi]
        if not sel:
            continue
        k = sum(r["found"] for r in sel)
        p, a, b = _wilson(k, len(sel))
        xs = sorted(r[value] for r in sel)
        out.append({"lo": None if lo == -math.inf else lo, "hi": None if hi == math.inf else hi,
                    "x": xs[len(xs) // 2], "n": len(sel), "found": k, "frac": p, "lo68": a, "hi68": b})
    return out


def completeness(visits: dict, snr_floor: float = 10.0) -> dict:
    """Fraction found of the catalogued asteroids on >= MIN_FRAMES frames,
    against the signal at their track ("snr", the detector's statistic on
    the predicted track: what a perfect search would score), their rate,
    and their class; rate and class only for those with ``snr`` above
    ``snr_floor``, so it's the search, not the signal, that is compared."""
    rows = [{"id": c[0], "class": c[1], "rate": c[2], "snr": c[4], "found": bool(c[5])}
            for v in visits.values() for c in v["crossed"] if c[3] >= MIN_FRAMES]
    for r in rows:
        if r["snr"] is not None and r["snr"] < SNR_EDGES[0]:
            r["snr"] = SNR_EDGES[0] * 0.75  # nothing there: plotted in the first bin
    bright = [r for r in rows if r["snr"] is not None and r["snr"] >= snr_floor]
    by_class = []
    for c in CLASS_ORDER:
        sel = [r for r in bright if r["class"] == c]
        if sel:
            k = sum(r["found"] for r in sel)
            p, a, b = _wilson(k, len(sel))
            by_class.append({"class": c, "n": len(sel), "found": k, "frac": p, "lo68": a, "hi68": b})
    k = sum(r["found"] for r in rows)
    return {"n": len(rows), "found": k, "snr_floor": snr_floor, "min_frames": MIN_FRAMES,
            "n_bright": len(bright), "found_bright": sum(r["found"] for r in bright),
            "by_snr": _binned(rows, "snr", SNR_EDGES), "by_rate": _binned(bright, "rate", RATE_EDGES),
            "by_class": by_class}


def ecliptic_motion(ra, dec, rate, pa):
    """(lambda, beta, d lambda cos beta / dt, d beta / dt) in degrees and
    degrees per day, for a motion of ``rate`` deg/day at position angle
    ``pa`` (east of north)."""
    h = 1e-3  # day
    e = math.radians(OBLIQUITY)

    def ecl(r, d):
        r, d = math.radians(r), math.radians(d)
        x, y, z = math.cos(d) * math.cos(r), math.cos(d) * math.sin(r), math.sin(d)
        y, z = y * math.cos(e) + z * math.sin(e), -y * math.sin(e) + z * math.cos(e)
        return math.degrees(math.atan2(y, x)) % 360.0, math.degrees(math.asin(max(-1.0, min(1.0, z))))

    s = rate * h
    ra2 = ra + s * math.sin(math.radians(pa)) / max(math.cos(math.radians(dec)), 1e-9)
    dec2 = dec + s * math.cos(math.radians(pa))
    l1, b1 = ecl(ra, dec)
    l2, b2 = ecl(ra2, dec2)
    dl = (l2 - l1 + 180.0) % 360.0 - 180.0
    return l1, b1, dl * math.cos(math.radians(b1)) / h, (b2 - b1) / h


ALL = "all"  # ``include_likely`` = ALL: every detection but the discarded, the not reviewed too
CATALOGUED = "catalogued"  # ``include_likely`` = CATALOGUED: confirmed and likely, and every catalogued one not reviewed


def chosen(include_likely, alias: str = ""):
    """(SQL condition, its parameters, the verdict columns to select) for
    the detections a plot shows: confirmed, and likely with
    ``include_likely``; with ``ALL`` every one not discarded, those not
    reviewed shown as what they most likely are (catalogued: as confirmed;
    not catalogued: as likely) and marked ``unreviewed``."""
    a = alias
    if include_likely == ALL:
        return (f"COALESCE({a}verdict, '') != 'rejected'", (),
                f"COALESCE({a}verdict, CASE WHEN {a}status='known' THEN 'confirmed' ELSE 'likely' END) AS verdict, "
                f"({a}verdict IS NULL) AS unreviewed")
    if include_likely == CATALOGUED:  # the catalogue says these are real, reviewed or not
        return (f"({a}verdict IN ('confirmed','likely') OR ({a}status='known' AND {a}verdict IS NULL))", (),
                f"COALESCE({a}verdict, 'confirmed') AS verdict, ({a}verdict IS NULL) AS unreviewed")
    verdicts = ("confirmed", "likely") if include_likely else ("confirmed",)
    return f"{a}verdict IN ({','.join('?' * len(verdicts))})", verdicts, f"{a}verdict, 0 AS unreviewed"


def which(include_likely) -> str:
    """The detections shown, in words."""
    return ("confirmed, likely and not reviewed" if include_likely == ALL else
            "confirmed, likely or catalogued" if include_likely == CATALOGUED else
            "confirmed and likely" if include_likely else "confirmed")


def motion(db, visits: dict, include_likely: bool = True) -> dict:
    """Every confirmed (and likely) detection's ecliptic motion, its
    catalogue and orbit class; for those not catalogued, how far the motion
    is from the catalogued main-belt asteroids' ("sigma": the distance in
    units of their robust spread, the larger axis of it)."""
    cond, verdicts, vcols = chosen(include_likely)
    q = (f"SELECT id, visit_dir, det, ra, dec, rate, pa, mag, score, t_ref, {vcols}, status, known_name, near, "
         f"n_frames, NULLIF(arc_arcsec, -1) arc_arcsec, NULLIF(span_hours, -1) span_hours "
         f"FROM candidates WHERE {cond} ORDER BY id")
    objs = []
    for r in db.execute(q, verdicts).fetchall():
        o = dict(r)
        o["lam"], o["beta"], o["vl"], o["vb"] = (round(v, 5) for v in
                                                 ecliptic_motion(o["ra"], o["dec"], o["rate"], o["pa"]))
        o["catalogue"] = "catalogued" if o["status"] == "known" else "not catalogued"
        a = visits.get(o["visit_dir"], {}).get("astrom", {}).get(str(o["det"]))
        o["class"] = a["class"] if a else None
        objs.append(o)
    mb = np.array([[o["vl"], o["vb"]] for o in objs if (o["class"] or "").startswith("MB")])
    ref = None
    if len(mb) >= 10:
        med = np.median(mb, axis=0)
        mad = 1.4826 * np.median(np.abs(mb - med), axis=0)
        ref = {"vl": float(med[0]), "vb": float(med[1]), "sl": float(max(mad[0], 1e-3)),
               "sb": float(max(mad[1], 1e-3)), "n": len(mb)}
        for o in objs:
            o["sigma"] = round(math.hypot((o["vl"] - med[0]) / ref["sl"], (o["vb"] - med[1]) / ref["sb"]), 1)
    return {"objects": objs, "main_belt": ref}


def gallery(mot: dict) -> list:
    """The detections not catalogued, the most unusual motion first."""
    sel = [o for o in mot["objects"] if o["catalogue"] == "not catalogued"]
    return sorted(sel, key=lambda o: (-(o.get("sigma") or 0.0), -o["rate"]))


def astrometry(db, visits: dict, include_likely: bool = True, max_eph_err: float = 2.0) -> dict:
    """The confirmed (and likely) catalogued detections' offsets from the
    catalogue, in arcsec: each one's median over its frames, and every
    frame's; only where the ephemeris is good to ``max_eph_err``."""
    cond, verdicts, vcols = chosen(include_likely)
    q = (f"SELECT id, visit_dir, det, mag, score, n_frames, rate, t_ref, {vcols}, known_name FROM candidates "
         f"WHERE status='known' AND {cond} ORDER BY id")
    objs, frames, loose, unfixed = [], [], 0, 0
    for r in db.execute(q, verdicts).fetchall():
        a = visits.get(r["visit_dir"], {}).get("astrom", {}).get(str(r["det"]))
        if not a:
            continue
        if a["eph_err"] is not None and a["eph_err"] > max_eph_err:
            loose += 1
            continue
        res = np.array(a["res"])
        o = dict(r)
        o["dra"], o["ddec"] = (round(float(v), 3) for v in np.median(res, axis=0))
        o["sep"] = round(math.hypot(o["dra"], o["ddec"]), 3)
        o["eph_err"], o["n_obs"], o["class"] = a["eph_err"], len(res), a["class"]
        unfixed += not a.get("fixed", True)
        objs.append(o)
        frames += a["res"]
    f = np.array(frames) if frames else np.zeros((0, 2))
    stats = None
    if len(f):
        med = np.median(f, axis=0)
        stats = {"n_obs": len(f), "median_dra": round(float(med[0]), 3), "median_ddec": round(float(med[1]), 3),
                 "rms_dra": round(float(np.sqrt(np.mean(f[:, 0] ** 2))), 3),
                 "rms_ddec": round(float(np.sqrt(np.mean(f[:, 1] ** 2))), 3),
                 "p68": round(float(np.percentile(np.hypot(f[:, 0], f[:, 1]), 68)), 3),
                 "p95": round(float(np.percentile(np.hypot(f[:, 0], f[:, 1]), 95)), 3)}
    return {"objects": objs, "frames": [[round(a, 2), round(b, 2)] for a, b in frames], "stats": stats,
            "max_eph_err": max_eph_err, "loose_ephemeris": loose, "pixel": WISE_PIXEL,
            "centroid_offset_px": list(WISE_CENTROID_FIX), "not_corrected": unfixed}


MIN_REVIEWED = 5  # fewer reviewed in a score bin: its fraction isn't drawn
SCORE_EDGES = (8, 9, 10, 11, 12, 14, 17, 20, 25, 35, 50, 100)
VERDICT_ROWS = (("confirmed", "verdict='confirmed'"), ("likely", "verdict='likely'"),
                ("discarded", "verdict='rejected'"), ("not reviewed", "verdict IS NULL"))


def scores(db) -> dict:
    """Detections per score bin by verdict, and per bin the fraction of the
    reviewed judged real; with it, the real ones expected among those not
    reviewed (the review order is random, so the reviewed are a fair sample)."""
    edges = (-math.inf,) + SCORE_EDGES + (math.inf,)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = {"lo": None if lo == -math.inf else lo, "hi": None if hi == math.inf else hi}
        for name, where in VERDICT_ROWS:
            b[name] = db.execute(f"SELECT COUNT(*) FROM candidates WHERE {where} AND score >= ? AND score < ?",
                                 (lo, hi)).fetchone()[0]
        real, reviewed = b["confirmed"] + b["likely"], b["confirmed"] + b["likely"] + b["discarded"]
        b["reviewed"] = reviewed
        b["frac"], b["lo68"], b["hi68"] = _wilson(real, reviewed)
        xs = [r[0] for r in db.execute("SELECT score FROM candidates WHERE score >= ? AND score < ? ORDER BY score",
                                       (lo, hi))]
        if xs:
            b["x"] = xs[len(xs) // 2]
            bins.append(b)
    expected = sum(b["not reviewed"] * b["frac"] for b in bins if b["frac"] is not None)
    unjudged = sum(b["not reviewed"] for b in bins if b["frac"] is None)
    return {"bins": bins, "rows": [n for n, _ in VERDICT_ROWS], "expected_real": round(expected),
            "not_reviewed": sum(b["not reviewed"] for b in bins), "unjudged": unjudged}


def brightness(db, include_likely: bool = True) -> dict:
    """W3 magnitudes: a histogram of the catalogued, and each one not catalogued."""
    cond, verdicts, vcols = chosen(include_likely)
    rows = db.execute(f"SELECT id, mag, {vcols}, status, rate, score, near FROM candidates WHERE mag IS NOT NULL "
                      f"AND {cond} ORDER BY id", verdicts).fetchall()
    cat = [r["mag"] for r in rows if r["status"] == "known"]
    new = [dict(r, catalogue="not catalogued") for r in rows if r["status"] != "known"]
    step = 0.25
    lo = math.floor(min([r["mag"] for r in rows] + [8.0]) / step) * step
    hi = math.ceil(max([r["mag"] for r in rows] + [11.0]) / step) * step
    edges = np.arange(lo, hi + step / 2, step)
    n, _ = np.histogram(cat, edges)
    return {"edges": [round(float(e), 2) for e in edges], "catalogued": [int(k) for k in n], "objects": new,
            "median_catalogued": float(np.median(cat)) if cat else None,
            "median_new": float(np.median([o["mag"] for o in new])) if new else None}


V_STEP = 0.5  # mag: SkyBoT gives V to 0.1, so 5 of its values per bin
W3_STEP = 0.25


def vmag(db, include_likely: bool = True) -> dict:
    """The catalogued detections' predicted V (SkyBoT, at the time of the
    images: ``known_v``): a histogram, and against their measured W3."""
    cond, verdicts, vcols = chosen(include_likely)
    rows = db.execute(f"SELECT known_v, mag, {vcols} FROM candidates WHERE status='known' AND known_v IS NOT NULL "
                      f"AND {cond}", verdicts).fetchall()
    v = np.array([r["known_v"] for r in rows], float)
    m = np.array([r["mag"] if r["mag"] is not None else np.nan for r in rows], float)
    if not len(v):
        return {"n": 0}
    edges = np.arange(math.floor(v.min() / V_STEP) * V_STEP, math.ceil(v.max() / V_STEP) * V_STEP + V_STEP / 2, V_STEP)
    conf = np.array([r["verdict"] == "confirmed" for r in rows])
    ok = np.isfinite(m)
    w_edges = np.arange(math.floor(np.nanmin(m) / W3_STEP) * W3_STEP,
                        math.ceil(np.nanmax(m) / W3_STEP) * W3_STEP + W3_STEP / 2, W3_STEP) if ok.any() else np.array([])
    H = np.histogram2d(m[ok], v[ok], [w_edges, edges])[0] if ok.any() else np.zeros((0, 0))
    med = []
    for a, b in zip(w_edges[:-1], w_edges[1:]):
        sel = ok & (m >= a) & (m < b)
        if sel.sum() >= 10:
            med.append([round(float((a + b) / 2), 3), float(np.median(v[sel])), float(np.percentile(v[sel], 16)),
                        float(np.percentile(v[sel], 84))])
    return {"n": int(len(v)), "edges": [round(float(e), 2) for e in edges],
            "confirmed": [int(k) for k in np.histogram(v[conf], edges)[0]],
            "likely": [int(k) for k in np.histogram(v[~conf], edges)[0]],
            "median": float(np.median(v)), "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)),
            "faintest": float(v.max()), "w3_edges": [round(float(e), 3) for e in w_edges],
            "v_by_w3": H.astype(int).tolist(), "median_by_w3": med,
            "v_minus_w3": float(np.nanmedian(v[ok] - m[ok])) if ok.any() else None}


EYE_Z = Z_SINGLE  # about where a point source becomes visible by eye on one frame
EYE_Z_STRICT = 7.0  # among stars and noise, by eye rather than by matched filter
Z_BINS_PER_DEX = 12


def single_frame(db, visits: dict, include_likely: bool = True) -> dict:
    """The catalogued detections by their best single-frame signal-to-noise
    (the matched filter's z, ``_single_frame``): those under ``EYE_Z`` on
    every frame are seen only by stacking. Also that share per predicted V."""
    cond, verdicts, vcols = chosen(include_likely)
    rows = db.execute(f"SELECT visit_dir, det, known_v, score, {vcols} FROM candidates WHERE status='known' "
                      f"AND {cond}", verdicts).fetchall()
    rows = [(r, visits.get(r["visit_dir"], {}).get("dets", {}).get(str(r["det"]))) for r in rows]
    rows = [(r, s[0]) for r, s in rows if s]
    z = np.array([b for _, b in rows], float)
    if not len(z):
        return {"n": 0}
    v = np.array([r["known_v"] if r["known_v"] is not None else np.nan for r, _ in rows], float)
    sc = np.array([r["score"] for r, _ in rows], float)
    conf = np.array([r["verdict"] == "confirmed" for r, _ in rows])
    lo, hi = (math.floor(np.log10(z.min() / EYE_Z) * Z_BINS_PER_DEX),
              math.ceil(np.log10(z.max() / EYE_Z) * Z_BINS_PER_DEX))
    edges = EYE_Z * 10 ** (np.arange(lo, hi + 1) / Z_BINS_PER_DEX)  # EYE_Z an edge
    under = z < EYE_Z
    by_v = []
    ok = np.isfinite(v)
    if ok.any():
        for a in np.arange(math.floor(v[ok].min() / V_STEP) * V_STEP, v[ok].max() + V_STEP / 2, V_STEP):
            sel = ok & (v >= a) & (v < a + V_STEP)
            if sel.sum() >= 20:
                by_v.append([round(float(a + V_STEP / 2), 2), int(sel.sum()), float((z[sel] < EYE_Z).mean()),
                             float((z[sel] < EYE_Z_STRICT).mean())])
    return {"n": int(len(z)), "edges": [round(float(e), 3) for e in edges],
            "confirmed": [int(k) for k in np.histogram(z[conf], edges)[0]],
            "likely": [int(k) for k in np.histogram(z[~conf], edges)[0]],
            "eye_z": EYE_Z, "eye_z_strict": EYE_Z_STRICT, "median": float(np.median(z)),
            "under4": int((z < 4).sum()), "under": int(under.sum()), "under_strict": int((z < EYE_Z_STRICT).sum()),
            "median_v_under": float(np.nanmedian(v[under])) if (under & ok).any() else None,
            "score_under": [float(x) for x in np.percentile(sc[under], [5, 50, 95])] if under.any() else None,
            "by_v": by_v}


def single_frame_text(sf: dict) -> str:
    """What the single-frame figure finds, in a few sentences."""
    if not sf.get("n"):
        return ""
    pc = lambda k: f"{100 * k / sf['n']:.0f}%"  # noqa: E731
    who = sf.get("which", "confirmed and likely")
    who = "catalogued asteroids found (reviewed or not)" if who.endswith("or catalogued") else f"{who} catalogued asteroids"
    txt = (f"Of the {sf['n']:,} {who}, {sf['under']:,} "
           f"({pc(sf['under'])}) never reach z = {sf['eye_z']:g} on any single frame: they can't be seen on one image "
           f"and are found only by stacking (median predicted V {sf['median_v_under']:.1f}, track scores "
           f"{sf['score_under'][0]:.1f}-{sf['score_under'][2]:.1f} for 90% of them). ")
    txt += (f"The median detection's best frame is z = {sf['median']:.1f}. z is the matched filter's, the best any "
            f"single-frame search could do; by eye among stars and noise a source needs more, and "
            f"{sf['under_strict']:,} ({pc(sf['under_strict'])}) never reach z = {sf['eye_z_strict']:g}. ")
    faint = [b for b in sf["by_v"] if b[2] >= 0.5]
    if faint:
        txt += (f"From V {faint[0][0] - V_STEP / 2:.1f} on, at least half of those found are seen only by "
                f"stacking.")
    return txt.strip()


def _visit_rows(db) -> list:
    """Every searched visit: its field's position, and its detections (any
    verdict or none: counts only) catalogued, not catalogued and discarded."""
    return [dict(r) for r in db.execute(
        "SELECT v.dir, v.mjd, f.ra, f.dec, f.elon, f.elat, "
        "(SELECT COUNT(*) FROM candidates c WHERE c.visit_dir=v.dir AND c.status='known') AS cat, "
        "(SELECT COUNT(*) FROM candidates c WHERE c.visit_dir=v.dir AND COALESCE(c.status,'')!='known') AS new, "
        "(SELECT COUNT(*) FROM candidates c WHERE c.visit_dir=v.dir AND c.verdict='rejected') AS discarded "
        "FROM visits v JOIN fields f ON f.id=v.field_id WHERE v.status='done' ORDER BY v.dir")]


def _galactic_b(ra, dec):
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    return SkyCoord(np.asarray(ra, float) * u.deg, np.asarray(dec, float) * u.deg).galactic.b.deg


GLAT_EDGES = (0, 5, 10, 15, 20, 30, 45, 60, 90)


def galactic(rows: list) -> dict:
    """Mean detections per visit (catalogued, not catalogued, discarded) by
    the field's |galactic latitude|."""
    if not rows:
        return {"bins": []}
    b = np.abs(_galactic_b([r["ra"] for r in rows], [r["dec"] for r in rows]))
    for r, x in zip(rows, b):
        r["glat"] = round(float(x), 2)
    bins = []
    for lo, hi in zip(GLAT_EDGES[:-1], GLAT_EDGES[1:]):
        sel = [r for r in rows if lo <= r["glat"] < hi]
        if sel:
            bins.append({"lo": lo, "hi": hi, "x": (lo + hi) / 2, "visits": len(sel),
                         **{k: round(sum(r[k] for r in sel) / len(sel), 2) for k in ("cat", "new", "discarded")},
                         **{f"n_{k}": sum(r[k] for r in sel) for k in ("cat", "new", "discarded")}})
    return {"bins": bins}


@functools.lru_cache(maxsize=4)
def ecliptic_plane_crossings(half_width: float = 10.0) -> list:
    """[[lambda from, lambda to], ...] where the ecliptic is within
    ``half_width`` deg of the galactic plane."""
    from .skymap import ecliptic_line
    ra, dec = ecliptic_line(0.0, 3601)
    near = np.abs(_galactic_b(ra, dec)) < half_width
    lam = np.linspace(0, 360, 3601)
    out, start = [], None
    for x, n in zip(lam, near):
        if n and start is None:
            start = x
        if not n and start is not None:
            out.append([round(float(start), 1), round(float(x), 1)])
            start = None
    if start is not None:
        out.append([round(float(start), 1), 360.0])
    return out


def ecliptic(rows: list, visits: dict) -> dict:
    """Each visit by its field's ecliptic longitude: its detections, and
    the catalogued asteroids on it (on >= MIN_FRAMES frames)."""
    out = []
    for r in rows:
        v = visits.get(r["dir"], {})
        out.append({"elon": round(r["elon"], 3), "elat": round(r["elat"], 3), "mjd": r["mjd"], "cat": r["cat"],
                    "new": r["new"], "crossing": sum(c[3] >= MIN_FRAMES for c in v.get("crossed", [])),
                    "glat": r.get("glat"), "field": f"{r['ra']:.3f} {r['dec']:+.3f}"})
    return {"visits": out, "galactic_plane": ecliptic_plane_crossings()}


SOLAR_GROUPS = {"main belt": ("Hungaria", "MB inner", "MB middle", "MB outer"),
                "Cybele, Hilda": ("Cybele", "Hilda"),
                "Jupiter Trojans": ("Trojan",),  # black, as in the other figures
                "NEA, Mars-crosser": ("NEA", "Mars-crosser")}
PLANETS = {"Earth": 1.0, "Mars": 1.524, "Jupiter": 5.203}


def heliocentric(ra, dec, dist, mjd):
    """Heliocentric ecliptic (x, y) in AU of objects at (ra, dec) and
    ``dist`` AU from the Earth (WISE: within 1e-4 AU of it) at ``mjd``."""
    from astropy.coordinates import get_body_barycentric
    from astropy.time import Time
    t = Time(np.asarray(mjd, float), format="mjd", scale="utc")
    e = get_body_barycentric("earth", t).xyz.to_value("AU") - get_body_barycentric("sun", t).xyz.to_value("AU")
    r, d, dist = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float)), np.asarray(dist, float)
    p = e + dist * np.array([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)])
    ob = math.radians(OBLIQUITY)
    return p[0], p[1] * math.cos(ob) + p[2] * math.sin(ob)


def solar_system(db, visits: dict, include_likely: bool = True) -> dict:
    """The catalogued confirmed (and likely) detections' asteroids where they
    were, from above the ecliptic, by group; every catalogued asteroid on a
    searched field (found or not) as context; the Earth's path."""
    cond, verdicts, vcols = chosen(include_likely)
    judged = {(r["visit_dir"], r["det"]): dict(r) for r in db.execute(
        f"SELECT id, visit_dir, det, {vcols}, known_name, rate FROM candidates WHERE status='known' "
        f"AND {cond}", verdicts)}
    ctx, objs, times = [], [], []
    for d, v in visits.items():
        for c in v.get("crossed", []):
            if len(c) < 13 or c[3] < MIN_FRAMES:
                continue
            ctx.append([c[11], c[12]])
            times.append(c[10])
            o = judged.get((d, c[6]))
            if o:
                group = next((g for g, cls in SOLAR_GROUPS.items() if c[1] in cls), "other")
                objs.append(dict(o, x=c[11], y=c[12], r=round(math.hypot(c[11], c[12]), 3), dist=c[7], mjd=c[10],
                                 orbit=c[1], group=group, catalogue="catalogued"))
    out = {"context": ctx, "objects": objs, "earth": [], "planets": PLANETS,
           "groups": list(SOLAR_GROUPS) + ["other"]}
    if not ctx:
        return out
    t = np.arange(min(times), max(times) + 2, 2.0)
    x, y = heliocentric(np.zeros_like(t), np.zeros_like(t), np.zeros_like(t), t)
    out["earth"] = [[round(float(p), 4), round(float(q), 4)] for p, q in zip(x, y)]
    return out


# ---- orbits of the detections not catalogued

def orbit_xyz(a, e, i, node, peri, nu):
    """Heliocentric ecliptic x, y, z (AU) on an orbit at true anomalies
    ``nu`` (deg; arrays broadcast)."""
    i, node, peri, nu = (np.radians(np.asarray(v, float)) for v in (i, node, peri, nu))
    r = a * (1 - e * e) / (1 + e * np.cos(nu))
    u = peri + nu
    cn, sn, ci, si = np.cos(node), np.sin(node), np.cos(i), np.sin(i)
    return (r * (cn * np.cos(u) - sn * np.sin(u) * ci), r * (sn * np.cos(u) + cn * np.sin(u) * ci),
            r * np.sin(u) * si)


def orbit_quality(rec: dict) -> str:
    """"good": the fit matches the positions' errors (chi2/dof <= 3) on 5 or
    more frames; "fair": chi2/dof <= 10 (some positions off: a blend, a
    cosmic ray); "poor" otherwise."""
    red = rec["chi2"] / max(rec["dof"] or 1, 1)
    if red <= 3 and (rec["n"] or 0) >= 5:
        return "good"
    return "fair" if red <= 10 else "poor"


def _pick_variant(v: dict):
    """(the variant to show, why): the best informed, unless the population
    prior can't place the orbit (median e > 0.6: nothing like it in the
    catalogue near that distance), then the flat-prior fit."""
    best = next((k for k in C.ORBIT_VARIANTS if k in v), None)
    if best and best.startswith("population") and v[best]["e"][2] > 0.6:
        flat = next((k for k in ("flat+thermal", "flat") if k in v), None)
        if flat:
            return flat, "unlike the catalogue: flat prior shown"
    return best, ""


def _q(x, k):
    return x[k] if x else None


def orbits(db, visits: dict, out, include_likely: bool = True) -> dict:
    """The orbit fits of the confirmed (and likely) detections not
    catalogued -- per object its quality, the variant shown, a, e, i, q,
    heliocentric distance (median and 68% range), P(NEO) with the prior and
    the flat one, its orbit and sample positions from ecliptic north --
    and how such fits do on the catalogued asteroids (their catalogued
    orbits from ``OUT/orbit_elements_cache.json``)."""
    from . import orbit as O
    cond, verdicts, vcols = chosen(include_likely)
    rows = db.execute(f"SELECT id, visit_dir, det, {vcols}, rate, mag, score, t_ref, grp FROM candidates "
                      f"WHERE status!='known' AND {cond} ORDER BY id", verdicts).fetchall()
    objs, unfitted = [], 0
    nus = np.linspace(0, 360, 181)
    seen = set()  # an object found more than once (``repeats``) shows once
    keep = []
    for r in rows:
        if r["grp"] is not None:
            if r["grp"] in seen:
                continue
            seen.add(r["grp"])
        keep.append(r)
    rows = keep
    for r in rows:
        rec = visits.get(r["visit_dir"], {}).get("orbits", {}).get(str(r["det"]))
        if not rec or not rec["v"]:
            unfitted += 1
            continue
        use, why = _pick_variant(rec["v"])
        sm = rec["v"][use]
        flat = rec["v"].get("flat+thermal") or rec["v"].get("flat")
        pop = rec["v"].get("population+thermal") or rec["v"].get("population")
        o = {"id": r["id"], "verdict": r["verdict"], "rate": r["rate"], "mag": r["mag"], "score": r["score"],
             "t_ref": r["t_ref"], "n": rec["n"], "n_det": rec.get("n_det", 1), "arc_h": rec.get("arc_h"), "chi2": rec["chi2"], "dof": rec["dof"],
             "quality": orbit_quality(rec), "thermal": rec["thermal"], "variant": use, "note": why,
             **{k: sm.get(k) for k in O_KEYS}, "p_neo": sm.get("p_neo"), "p_neo_flat": _q(flat, "p_neo"), "p_neo_pop": _q(pop, "p_neo")}
        # an NEO by both priors (the flat one alone without a population prior)
        o["likely_neo"] = (o["p_neo_flat"] or 0) > 0.5 and (o["p_neo_pop"] is None or o["p_neo_pop"] > 0.5)
        smp = (rec.get("samples") or {}).get(use) or []
        if smp:
            a, e, i, node, peri, nu = smp[0]
            x, y, _ = orbit_xyz(a, e, i, node, peri, nus) if e < 1 and a < 60 else ([], [], None)
            o["path"] = [[round(float(p), 3), round(float(q), 3)] for p, q in zip(x, y)]
            S = np.array(smp)
            px, py, _ = orbit_xyz(S[:, 0], S[:, 1], S[:, 2], S[:, 3], S[:, 4], S[:, 5])
            o["cloud"] = [[round(float(p), 3), round(float(q), 3)] for p, q in zip(px, py)]
        objs.append(o)
    objs.sort(key=lambda o: (not o["likely_neo"], -(o["p_neo_pop"] if o["p_neo_pop"] is not None
                                                    else o["p_neo_flat"] or 0), o["id"]))
    # the catalogued asteroids: how the fits do
    cpath = Path(out) / O.ELEMENTS_CACHE
    truth = json.loads(cpath.read_text()) if cpath.exists() else {}
    known, kseen = [], set()
    for v in visits.values():
        for rec in (v.get("orbits") or {}).values():
            if not rec.get("kid") or (rec.get("gk") and rec["gk"] in kseen):  # one fit of repeats: once
                continue
            kseen.add(rec.get("gk"))
            known.append((truth.get(rec["kid"]), rec))
    val = []
    for name in C.ORBIT_VARIANTS[::-1]:
        R = [(t, rec["v"][name]) for t, rec in known if t and name in rec["v"]]
        if not R:
            continue
        row = {"variant": name, "n": len(R)}
        for k in ("a", "e", "i"):
            row[k + "_err"] = float(np.median([abs(sm[k][2] - t[k]) for t, sm in R]))
            row[k + "_in68"] = float(np.mean([sm[k][1] <= t[k] <= sm[k][3] for t, sm in R]))
            row[k + "_in95"] = float(np.mean([sm[k][0] <= t[k] <= sm[k][4] for t, sm in R]))
        non = [sm["p_neo"] for t, sm in R if t["q"] >= 1.3]
        row["false_neo"] = float(np.mean([p > 0.5 for p in non])) if non else None
        row["neos"] = [[t["name"], round(sm["p_neo"], 2)] for t, sm in R if t["q"] < 1.3]
        val.append(row)
    # heliocentric distance against the catalogued one: what the thermal colour adds
    rh = []
    for name in ("flat", "flat+thermal"):
        R = [(rec["r_true"], rec["v"][name]["r_helio"]) for _, rec in known
             if rec.get("r_true") and name in rec["v"] and "r_helio" in rec["v"][name]]
        if R:
            rh.append({"variant": name, "n": len(R),
                       "in68": float(np.mean([q[1] <= t <= q[3] for t, q in R])),
                       "in95": float(np.mean([q[0] <= t <= q[4] for t, q in R])),
                       "width68": float(np.median([(q[3] - q[1]) / t for t, q in R])),
                       "err": float(np.median([abs(q[2] - t) / t for t, q in R]))})
    cal = [rec["ratio_cal"] for _, rec in known if rec.get("ratio_cal")]
    qual = {}
    shown = [visits[r["visit_dir"]]["orbits"][str(r["det"])] for r in rows
             if str(r["det"]) in (visits.get(r["visit_dir"], {}).get("orbits") or {})]
    for label, recs in (("catalogued", [rec for _, rec in known]), ("not catalogued", shown)):
        if recs:
            red = [rec["chi2"] / max(rec["dof"] or 1, 1) for rec in recs]
            qs = [orbit_quality(rec) for rec in recs]
            qual[label] = {"n": len(recs), "red_chi2_median": float(np.median(red)),
                           "good": qs.count("good"), "fair": qs.count("fair"), "poor": qs.count("poor"),
                           "thermal": sum(rec["thermal"] for rec in recs),
                           "n_obs_median": float(np.median([rec["n"] or 0 for rec in recs]))}
    ppath = Path(out) / O.PRIOR_NAME
    bg = []
    if ppath.exists():
        orbs = json.loads(ppath.read_text())["orbits"]
        step = max(1, len(orbs) // 2500)
        bg = [[round(a, 3), round(e, 3), round(i, 2)] for a, e, i in orbs[::step] if 0 < a < 6]
    return {"objects": objs, "unfitted": unfitted, "validation": val, "r_helio": rh, "quality": qual,
            "thermal_cal": ({"n": len(cal), "median": float(np.median(cal)), "p16": float(np.percentile(cal, 16)),
                             "p84": float(np.percentile(cal, 84))} if cal else None),
            "background": bg, "planets": PLANETS, "neo_q": 1.3}


O_KEYS = ("a", "e", "i", "q", "r_helio")


_DONE = re.compile(r"^(\S+) (/\S+): done in [\d.]+ min, (\d+) detected \((\d+) known\)")
_STATE = re.compile(r"^(\S+) (?:state: (.+)|(campaign stopped).*|campaign (/\S+): .*)$")


IDLE_KINDS = ("outside the hours", "detection run", "paused", "waiting", "not running")


def _idle_kind(why: str) -> str:
    w = why.lower()
    if "active hours" in w:
        return "outside the hours"
    if "slavemsg" in w or "detection run" in w:
        return "detection run"
    if w.startswith("paused"):
        return "paused"
    if w.startswith(("stopped", "done")):
        return "not running"
    return "waiting"


def progress(out) -> dict:
    """From the campaign's log: when each visit was first searched (its
    detections, catalogued or not), and the intervals the campaign wasn't
    running (outside the hours, paused, waiting for a detection run, not
    started), as [start, end, why]; times are the log's, local."""
    try:
        lines = (Path(out) / "campaign.log").read_text().splitlines()
    except OSError:
        return {"visits": [], "idle": []}
    seen, visits, idle, cur = set(), [], [], None  # cur: (since, why) while not running
    t = None
    for ln in lines:
        m = _DONE.match(ln)
        if m:
            t = m[1]
            if m[2] not in seen:
                seen.add(m[2])
                visits.append([t, int(m[3]), int(m[4])])
            continue
        m = _STATE.match(ln)
        if not m:
            continue
        t = m[1]
        why = m[2] if m[2] is not None else ("stopped" if m[3] else "running")
        running = why.startswith("running")
        why = _idle_kind(why)
        if running and cur:
            idle.append([cur[0], t, cur[1]])
            cur = None
        elif not running and cur is None:
            cur = (t, why)
        elif not running and cur and why != cur[1]:
            idle.append([cur[0], t, cur[1]])
            cur = (t, why)
    if cur:
        idle.append([cur[0], None, cur[1]])  # still
    def iso(t):  # the log's local time, with its offset
        return datetime.fromisoformat(t).astimezone().isoformat(timespec="seconds") if t else None

    visits = [[iso(r[0]), r[1], r[2]] for r in visits]
    idle = [[iso(a), iso(b), k] for a, b, k in idle]
    merged = []
    for iv in idle:
        if merged and merged[-1][2] == iv[2] and merged[-1][1] == iv[0]:
            merged[-1][1] = iv[1]
        elif iv[1] is None or iv[1] > iv[0]:
            merged.append(list(iv))
    return {"visits": visits, "idle": merged, "kinds": IDLE_KINDS}


# ---- discovery dates

DISCOVERY_CACHE = "discovery_cache.json"
LAG_MIN = -30  # years; earlier discoveries go in one bin
# Half-month letters of a provisional designation (no I): A = Jan 1-15, B = Jan 16-31, ...
HALF_MONTHS = "ABCDEFGHJKLMNOPQRSTUVWXY"
# The survey designations' observing dates (Palomar-Leiden and the Trojan surveys)
SURVEYS = {"P-L": "1960-09-24", "T-1": "1971-03-25", "T-2": "1973-09-19", "T-3": "1977-10-16"}
_PROV = re.compile(r"\b(1[89]\d\d|20\d\d) ([A-HJ-Y])[A-HJ-Z]\d*\b")
_SURVEY = re.compile(r"\b\d{4} (P-L|T-[123])\b")


def _known(name: str):
    """(number or None, designation or None) of a catalogued name such as
    '2002 EH16 (244276)', '(244276) 2002 EH16' or '2015 DM182'."""
    num = re.search(r"\((\d+)\)", name or "")
    if num:
        rest = (name[:num.start()] + name[num.end():]).strip()
    else:
        m = re.fullmatch(r"\s*(\d+)\s+(.*)", name or "")
        num, rest = (m, m.group(2)) if m and not _PROV.search(name) else (None, (name or "").strip())
    return (num.group(1) if num else None), (rest or None)


def full_name(info) -> str:
    return (info or {}).get("fullname") or ""


def designation_date(desig: str):
    """The date a provisional designation encodes (the middle of its half
    month), or a survey designation's observing date, as a datetime; None
    for anything else."""
    m = _SURVEY.search(desig or "")
    if m:
        return datetime.fromisoformat(SURVEYS[m.group(1)])
    m = _PROV.search(desig or "")
    if not m:
        return None
    k = HALF_MONTHS.index(m.group(2))
    return datetime(int(m.group(1)), k // 2 + 1, 8 if k % 2 == 0 else 23)


def _parse_date(s):
    for f in ("%Y-%b-%d", "%Y-%m-%d", "%Y-%b", "%Y"):
        try:
            return datetime.strptime(str(s).strip(), f)
        except (TypeError, ValueError):
            pass
    return None


def _confirmed_known(db, include_likely: bool) -> list:
    """The catalogued objects confirmed (or likely), each with the earliest
    image (t_ref) it was found on."""
    cond, verdicts, vcols = chosen(include_likely)
    rows = db.execute(f"SELECT id, known_name, t_ref, {vcols}, mag, score FROM candidates WHERE status='known' "
                      f"AND known_name IS NOT NULL AND t_ref IS NOT NULL AND {cond} "
                      f"ORDER BY t_ref", verdicts).fetchall()
    first = {}
    for r in rows:
        first.setdefault(r["known_name"], r)
    return list(first.values())


def class_label(c) -> str:
    """SkyBoT's class in words: "MB>Inner" -> "main belt, inner",
    "NEA>Apollo" -> "NEA, Apollo", "KBO>Resonant>3:2" -> "KBO, resonant 3:2"."""
    if not c:
        return ""
    head, *rest = str(c).split(">")
    head = {"MB": "main belt", "Mars-Crosser": "Mars-crosser"}.get(head, head)
    rest = [r if r[:1].isdigit() or r in ("Apollo", "Aten", "Amor", "Atira", "Cybele", "Hilda", "SDO") else r.lower()
            for r in rest]
    return ", ".join([head] + ([" ".join(rest)] if rest else []))


def skybot_classes(db, ids) -> dict:
    """candidate id -> SkyBoT's class of the catalogued asteroid it is, or
    for one not catalogued, of the catalogued asteroid near it (from its
    visit's detections.json and known.json); "" if neither."""
    ids = list(ids)
    if not ids:
        return {}
    rows = db.execute(f"SELECT id, visit_dir, det FROM candidates WHERE id IN ({','.join('?' * len(ids))}) "
                      f"ORDER BY visit_dir", ids).fetchall()
    out, visit, dets, known = {}, None, [], {}
    for r in rows:
        if r["visit_dir"] != visit:
            visit, dets, known = r["visit_dir"], [], {}
            try:
                dets = json.loads((Path(visit) / "detections.json").read_text())["detections"]
                known = {str(a["id"]): a.get("class") for a in
                         json.loads((Path(visit) / "known.json").read_text()).get("asteroids", [])}
            except (OSError, ValueError, KeyError):
                pass
        det = dets[r["det"]] if r["det"] < len(dets) else {}
        kid = det.get("known_id") or (det.get("near_known") or {}).get("id")
        out[r["id"]] = known.get(str(kid), "") or ""
    return out


def discovery_cache(out) -> dict:
    """number -> SBDB discovery info, from ``OUT/discovery_cache.json`` and
    the review sheets' caches (``review/discovery.json`` in each visit)."""
    out = Path(out)
    try:
        cache = json.loads((out / DISCOVERY_CACHE).read_text())
    except (OSError, ValueError):
        cache = {}
    for f in (out / "data").glob("*/*/review/discovery.json"):
        try:
            for k, v in json.loads(f.read_text()).items():
                cache.setdefault(k, v)
        except (OSError, ValueError):
            pass
    return cache


def fetch_discoveries(out, db=None, include_likely: bool = True, pause: float = 0.5, log=None, stop=None) -> int:
    """Look up in JPL's Small-Body Database the discovery of every numbered
    confirmed (or likely) catalogued object not in the cache yet (only its
    number is sent), one at a time (JPL refuses parallel queries for a
    while), saving every 50; returns how many were added. Stops early after
    5 failures in a row (no network, or JPL refusing) or when ``stop`` is set."""
    from neodetect.review import discovery
    db = db or C.connect(out)
    cache = discovery_cache(out)
    include_likely = bool(include_likely) if include_likely != ALL else True  # not the thousands not reviewed
    todo = sorted({n for n, _ in (_known(r["known_name"]) for r in _confirmed_known(db, include_likely))
                   if n and n not in cache}, key=int)
    if not todo:
        return 0
    if log:
        log(f"looking up {len(todo)} discovery dates in JPL's Small-Body Database")
    found, fails = {}, 0

    def save():
        cache = {**discovery_cache(out), **found}
        tmp = Path(out) / (DISCOVERY_CACHE + ".part")
        tmp.write_text(json.dumps(cache))
        tmp.replace(Path(out) / DISCOVERY_CACHE)

    for n in todo:
        if stop is not None and stop.is_set():
            break
        info = discovery(n)
        if info is None:  # no network or refused: asked again next time
            fails += 1
            if fails >= 5:
                if log:
                    log("JPL's Small-Body Database isn't answering; the rest are looked up next time")
                break
        else:
            found[n], fails = info, 0
            if len(found) % 50 == 0:
                save()
        time.sleep(pause)
    if found:
        save()
    return len(found)


WISE_END = "2011-02-02"  # the end of WISE's survey (NEOWISE post-cryo); later "NEOWISE" credits are the reactivation's


def wise_discovery(info) -> bool:
    """Whether SBDB credits the discovery to WISE's own 2010-11 survey."""
    when = _parse_date((info or {}).get("date"))
    return "WISE" in ((info or {}).get("who") or "").upper() and when is not None and when < datetime.fromisoformat(WISE_END)


def wise_share(db, cache: dict, include_likely: bool = True) -> dict:
    """Of the catalogued objects confirmed (or likely): how many WISE itself
    discovered, out of those with a credited discovery (the numbered ones
    looked up so far); ``pending``: numbered ones not looked up yet."""
    n = wise = pending = 0
    for r in _confirmed_known(db, include_likely):
        num, _ = _known(r["known_name"])
        if not num:
            continue
        if num not in cache:
            pending += 1
            continue
        n += 1
        wise += wise_discovery(cache[num])
    return {"wise": wise, "of": n, "pending": pending}


def discovery_lag(db, cache: dict, include_likely: bool = True) -> dict:
    """For each catalogued object confirmed (or likely): its discovery date
    minus the date of the earliest WISE image it was found on, in years
    (positive: WISE saw it before it was discovered). Numbered objects use
    their credited discovery (SBDB); those without one (the unnumbered, and
    a few numbered ones SBDB has no date for) the date their provisional
    designation encodes (to within a half month)."""
    objs, pending, undated = [], 0, 0
    for r in _confirmed_known(db, include_likely):
        num, desig = _known(r["known_name"])
        info = cache.get(num) if num else None
        if num and num not in cache:
            pending += 1
            continue
        when, source = _parse_date((info or {}).get("date")), "discovery"
        if when is None:
            full = full_name(info)
            when, source = designation_date(desig) or designation_date(full), "designation"
        if when is None:
            undated += 1
            continue
        image = datetime(1858, 11, 17) + timedelta(days=float(r["t_ref"]))
        lag = (when - image).total_seconds() / 86400 / 365.25
        # a designation's date is only good to its half month (+-8 days)
        slack = 8 / 365.25 if source == "designation" and _PROV.search(desig or full_name(info)) else 0.0
        objs.append({"id": r["id"], "known_name": r["known_name"], "verdict": r["verdict"], "source": source,
                     "image": image.strftime("%Y-%m-%d"), "discovered": when.strftime("%Y-%m-%d"),
                     "who": (info or {}).get("who") if source == "discovery" else None,
                     "site": (info or {}).get("location") if source == "discovery" else None,
                     "lag": round(lag, 3), "unsure": bool(abs(lag) <= slack)})
    lags = [o["lag"] for o in objs]
    hi = max(1, math.ceil(max(lags + [0]) + 1e-9))
    edges = list(range(LAG_MIN, hi + 1))
    counts = {s: np.histogram(np.clip([o["lag"] for o in objs if o["source"] == s], LAG_MIN, hi - 1e-6), edges)[0]
              for s in ("discovery", "designation")}
    before = [o for o in objs if o["lag"] > 0 and not o["unsure"]]
    unsure = [o for o in objs if o["unsure"]]
    wise = [o for o in objs if o["source"] == "discovery" and wise_discovery(cache.get(_known(o["known_name"])[0]))]
    return {"edges": edges, "discovery": [int(k) for k in counts["discovery"]],
            "designation": [int(k) for k in counts["designation"]],
            "n": len(objs), "before": len(before), "before_designation": sum(o["source"] == "designation" for o in before),
            "by_wise": len(wise), "unsure": len(unsure), "pending": pending, "undated": undated, "lag_min": LAG_MIN,
            "earliest": min(lags) if lags else None, "median": float(np.median(lags)) if lags else None,
            "objects": sorted(before, key=lambda o: -o["lag"])}


def comets(db, visits: dict) -> dict:
    """The comets that crossed the searched visits: those found (a detection
    on the comet's predicted track: "identified" within
    ``COMET_MATCH_ARCSEC`` or 3x the ephemeris error at a rate within
    ``COMET_RATE_FRAC``; "possible" if only near it), and those bright
    enough along their track (``COMET_BRIGHT``) that were not found."""
    found, missed, names, n = [], [], set(), 0
    for vd, v in sorted(visits.items()):
        one = {}  # SkyBoT may list a comet twice (two orbit solutions): the one found, else the brightest track
        for c in v.get("comets") or []:
            k = one.get(c["name"])
            if k is None or ((c["det"] is not None, c["at_track"] or 0) > (k["det"] is not None, k["at_track"] or 0)):
                one[c["name"]] = c
        for c in one.values():
            n += 1
            names.add(c["name"])
            if c["det"] is not None:
                r = db.execute("SELECT id, verdict, status, score, known_name, near FROM candidates "
                               "WHERE visit_dir=? AND det=?", (vd, c["det"])).fetchone()
                ok = (c["sep"] <= max(COMET_MATCH_ARCSEC, 3 * (c["err"] or 0))
                      and abs(c["det_rate"] - c["rate"]) <= COMET_RATE_FRAC * c["rate"])
                found.append(dict(c, visit=vd, full=_comet_name(c), match="identified" if ok else "possible",
                                  cid=r["id"] if r else None, verdict=r["verdict"] if r else None,
                                  status=r["status"] if r else None, score=r["score"] if r else None,
                                  known_name=(r["known_name"] or "") if r else ""))
            elif (c["at_track"] or 0) >= COMET_BRIGHT:
                fast = c["stack_rate_max"] is not None and c["rate"] > c["stack_rate_max"]
                missed.append(dict(c, visit=vd, full=_comet_name(c), why="faster than the stacked rates" if fast else
                                   "extended-source cut (most likely)"))
    found.sort(key=lambda c: (c["match"] != "identified", c["mjd"]))
    missed.sort(key=lambda c: -(c["at_track"] or 0))
    return {"crossings": n, "comets": len(names), "found": found, "missed": missed,
            "identified": len({c["name"] for c in found if c["match"] == "identified"}), "bright": COMET_BRIGHT}


def _comet_name(c: dict) -> str:
    """"107P/Wilson-Harrington", "C/2008 Q1 (Maticic)": SkyBoT's name and its id together."""
    return c["id"] if c["id"].startswith(c["name"]) else f"{c['name']} ({c['id']})"


def comets_text(c: dict) -> str:
    """A sentence or two on the comets, for captions and the paper."""
    if not c.get("crossings"):
        return "No catalogued comet crossed the searched frames."
    ids = sorted({x["name"] for x in c["found"] if x["match"] == "identified"})
    poss = sorted({x["name"] for x in c["found"] if x["match"] == "possible"} - set(ids))
    t = (f"{c['comets']} catalogued comets crossed the searched frames ({c['crossings']} visits); "
         f"{len(ids)} {'was' if len(ids) == 1 else 'were'} found" + (f" ({', '.join(ids)})" if ids else "") + ".")
    if poss:
        t += f" A detection near {', '.join(poss)} may be {'it' if len(poss) == 1 else 'them'}, but is off its predicted track or rate."
    if c["missed"]:
        nm = len({x["name"] for x in c["missed"]})
        t += (f" {nm} more {'was' if nm == 1 else 'were'} bright along {'its' if nm == 1 else 'their'} predicted track "
              f"(stacked signal at least {c['bright']:g}) but not found: an active comet is extended, and the search "
              "drops extended tracks, or it moved faster than the stacked rates.")
    return t


# ---- what the search cost

DETECTOR_STAGES = (("register_s", "register the frames"), ("preprocess_s", "noise model and masks"),
                   ("stack_s", "shift-and-stack (GPU)"), ("refine_s", "track refinement (CPU)"),
                   ("link_s", "link single-frame peaks"), ("triage_s", "triage the seeds"),
                   ("null_s", "null calibration (scrambled copy), loading"))
REVIEW_GAP_S = 300  # verdicts further apart than this: a break, not review time


def _hardware() -> dict:
    """This machine's CPU and GPU (the campaign runs here), for the record."""
    import subprocess
    cpu = None
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
        cpu = re.sub(r"\s+(\d+-Core\s+)?Processor\s*$", "", cpu)  # "AMD Ryzen 9 3950X 16-Core Processor" -> "AMD Ryzen 9 3950X"
    except (OSError, StopIteration):
        pass
    gpu = None
    try:
        name, mib = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0].split(",")
        gpu = f"{name.strip()} ({float(mib) / 1024:.0f} GB)"
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        pass
    import os
    return {"cpu": cpu, "threads": os.cpu_count(), "gpu": gpu}


def _fetch_log(out) -> dict:
    """From ``campaign.log``: the visits fetched, the seconds each took, and
    IRSA's requests and refusals (its counters restart with the campaign)."""
    n, secs, req, ref, last = 0, [], 0, 0, (0, 0)
    first = None
    try:
        fh = open(Path(out) / "campaign.log", errors="replace")
    except OSError:
        return {}
    with fh:
        for line in fh:
            if first is None and line[:4].isdigit():
                first = line[:10]
            m = re.search(r"fetched in (\d+) s; IRSA so far: (\d+) requests, (\d+) refused", line)
            if not m:
                continue
            secs.append(int(m.group(1)))
            r, f = int(m.group(2)), int(m.group(3))
            if r < last[0]:  # restarted: bank the last run's
                req, ref = req + last[0], ref + last[1]
            last = (r, f)
    req, ref = req + last[0], ref + last[1]
    return {"fetched": len(secs), "fetch_h": sum(secs) / 3600, "median_fetch_s": float(np.median(secs)) if secs else None,
            "irsa_requests": req, "irsa_refused": ref, "log_start": first}


def _detect_seconds(d, stats: dict, start) -> "float | None":
    """The detect step's wall time for visit ``d``: recorded (``detect_s``),
    or for visits searched before it was, from the timestamps -- the step
    began when the search did (``start``) and ended when its log was last
    written. None where they don't add up (e.g. detect was rerun by hand)."""
    if stats.get("detect_s") is not None:
        return float(stats["detect_s"])
    if start is None:
        return None
    try:
        s = (Path(d) / "detect.log").stat().st_mtime - start
    except OSError:
        return None
    real = sum(((stats.get("timing") or {}).values()))
    return s if real <= s < 6 * 3600 else None


def compute(out, db, visits: dict) -> dict:
    """What the search took: the campaign's running time, the worker time per
    visit and per detector stage, fetching, the hardware, and the human
    review (its verdicts' timestamps, breaks over ``REVIEW_GAP_S`` left out)."""
    s = json.loads((db.execute("SELECT value FROM meta WHERE key='settings'").fetchone() or ["{}"])[0])
    act = float((db.execute("SELECT value FROM meta WHERE key='active_seconds'").fetchone() or [0])[0])
    rows = db.execute("SELECT seconds, n_frames, searched_at FROM visits WHERE status='done' AND seconds IS NOT NULL").fetchall()
    secs = np.array([r[0] for r in rows], float)
    when = [r[2] for r in rows if r[2]]
    stages = {}
    timed = from_logs = 0
    start = {r[0]: r[1] - r[2] for r in db.execute(
        "SELECT dir, searched_at, seconds FROM visits WHERE status='done' AND seconds IS NOT NULL "
        "AND searched_at IS NOT NULL")}
    for d, v in visits.items():
        st = v.get("stats") or {}
        t = st.get("timing") or {}
        timed += bool(t)
        for k, x in t.items():
            stages[k] = stages.get(k, 0.0) + x
        whole = _detect_seconds(d, st, start.get(d))
        if whole is not None and t:
            from_logs += st.get("detect_s") is None
            stages["null_s"] = stages.get("null_s", 0.0) + max(whole - sum(t.values()), 0.0)
    revs = db.execute("SELECT reviewer, at FROM reviews WHERE reviewer != '' ORDER BY reviewer, at").fetchall()
    by = {}
    for r in revs:
        by.setdefault(r[0], []).append(datetime.fromisoformat(r[1]).timestamp())
    review_s = sum(float(np.diff(ts)[np.diff(ts) < REVIEW_GAP_S].sum()) for ts in by.values() if len(ts) > 1)
    n_auto = db.execute("SELECT COUNT(DISTINCT cid) FROM reviews WHERE reviewer = '' AND (note LIKE 'auto:%' OR note LIKE 'bulk:%')").fetchone()[0]
    fetch = _fetch_log(out)
    days = None
    if when:
        start = fetch.get("log_start")
        t0 = datetime.fromisoformat(start).timestamp() if start else min(when)
        days = (max(when) - min(t0, min(when))) / 86400
    return {"visits": len(rows), "frames": int(sum(r[1] or 0 for r in rows)), "worker_h": float(secs.sum()) / 3600,
            "active_h": act / 3600, "days": days, "jobs": s.get("jobs"), "hours": s.get("hours"),
            "median_visit_s": float(np.median(secs)) if len(secs) else None,
            "per_frame_s": float(secs.sum() / max(sum(r[1] or 0 for r in rows), 1)),
            "stages": [{"key": k, "label": lab, "h": stages.get(k, 0.0) / 3600} for k, lab in DETECTOR_STAGES
                       if k in stages], "detector_h": sum(stages.values()) / 3600, "timed_visits": timed,
            "detect_from_logs": from_logs,
            "fetch": fetch, "hardware": _hardware(), "reviewers": len(by), "human_verdicts": len(revs),
            "review_h": review_s / 3600, "auto_confirmed": n_auto, "review_gap_s": REVIEW_GAP_S}


def compute_text(c: dict) -> str:
    """One paragraph on what the search took."""
    hw = c["hardware"]
    t = (f"{c['visits']:,} visits ({c['frames']:,} W3 frames) were searched over {c['days']:.0f} days"
         if c.get("days") else f"{c['visits']:,} visits ({c['frames']:,} W3 frames) were searched")
    t += (f", the campaign running {c['active_h']:,.0f} h of them with {c['jobs']} searches at a time: "
          f"{c['worker_h']:,.0f} worker-hours, a median of {c['median_visit_s'] / 60:.1f} min per visit "
          f"({c['per_frame_s']:.0f} s per frame) for the whole pipeline (detection, W4 gate, orbits, cutout sheets).")
    if c["stages"]:
        by = {s["key"]: s["h"] for s in c["stages"]}
        null = by.get("null_s", 0.0)
        real = c["detector_h"] - null
        t += f" The detector itself took {c['detector_h']:,.0f} h"
        if null:
            t += (f": {real:,.0f} h for the search, and {null:,.0f} h for its null calibration -- a time-scrambled "
                  "copy of each visit, searched the same way to set the visit's detection threshold -- and loading "
                  "the frames")
        if by.get("stack_s"):
            t += f". The shift-and-stack on the GPU was {100 * by['stack_s'] / max(real, 1e-9):.0f}% of the search"
        t += "."
    f = c.get("fetch") or {}
    if f.get("fetched"):
        t += (f" Fetching the frames from IRSA, alongside the searches, took a median of {f['median_fetch_s'] / 60:.1f} min "
              f"per visit ({f['irsa_requests']:,} requests, {100 * f['irsa_refused'] / max(f['irsa_requests'], 1):.0f}% "
              "refused and retried).")
    if hw.get("cpu") or hw.get("gpu"):
        t += f" One workstation: {hw.get('cpu') or 'CPU'} ({hw.get('threads')} threads), {hw.get('gpu') or 'no GPU'}."
    if c["human_verdicts"]:
        t += (f" Review: {c['human_verdicts']:,} verdicts by {c['reviewers']} reviewer{'s' if c['reviewers'] != 1 else ''} "
              f"in about {c['review_h']:,.0f} h of reviewing")
        t += (f"; {c['auto_confirmed']:,} strong catalogued detections were confirmed without review." if c["auto_confirmed"]
              else ".")
    return t


def data(out, db=None, include_likely: bool = True, cache_path=None) -> dict:
    db = db or C.connect(out)
    visits = load_visits(out, db, cache_path)
    mot = dict(motion(db, visits, include_likely), which=which(include_likely))
    rows = _visit_rows(db)
    d = {"visits": len(visits), "completeness": completeness(visits), "motion": mot,
            "gallery": gallery(mot), "astrometry": astrometry(db, visits, include_likely),
            "scores": scores(db), "brightness": dict(brightness(db, include_likely), which=which(include_likely)),
            "vmag": dict(vmag(db, include_likely), which=which(include_likely)),
            "single_frame": dict(single_frame(db, visits, include_likely), which=which(include_likely)),
            "comets": comets(db, visits), "galactic": galactic(rows), "which": which(include_likely),
            "ecliptic": ecliptic(rows, visits), "solar_system": solar_system(db, visits, include_likely),
            "progress": progress(out), "discovery": discovery_lag(db, discovery_cache(out), include_likely),
            "orbits": orbits(db, visits, out, include_likely), "compute": compute(out, db, visits),
            "neo_methods": _neo_methods(out, db, visits), "variable": _variable(out, db, include_likely),
            "diameters": _diameters(out, db, visits, include_likely), "links": _links(out),
            **_value(out, db, visits, include_likely)}
    by_id = (d["diameters"] or {}).pop("by_id", None)  # large: used here, not kept
    r_by_id = (d["diameters"] or {}).pop("r_by_id", None)
    d["inertia"] = _inertia(out, db, visits, include_likely, by_id)
    if d["variable"] and by_id:
        from . import variable
        d["variable"]["by_size"] = variable.by_size(db, by_id, r_by_id)
    return d


def _inertia(out, db, visits, include_likely, sizes) -> dict:
    """The thermal inertia pilot, east against west of the Sun (``inertia``)."""
    from . import inertia
    try:
        return inertia.data(out, db, visits, include_likely, sizes)
    except Exception as e:  # doesn't lose the plots
        print(f"inertia: {type(e).__name__}: {e}")
        return {}


def _links(out) -> dict:
    """Linking tracklets months apart (``link``): the validation and the search, as saved."""
    from . import link
    try:
        return link.data(out)
    except Exception as e:  # doesn't lose the plots
        print(f"links: {type(e).__name__}: {e}")
        return {}


def _diameters(out, db, visits, include_likely) -> dict:
    """Diameters and albedos calibrated on NEOWISE (``diameters``); writes ``OUT/diameters.csv``."""
    from . import diameters
    try:
        return diameters.data(out, db, visits, include_likely)
    except Exception as e:  # doesn't lose the plots
        print(f"diameters: {type(e).__name__}: {e}")
        return {}


def _variable(out, db, include_likely) -> dict:
    """The detections whose brightness changes a lot within the visit (``variable``)."""
    from . import variable
    try:
        return variable.data(out, db, include_likely)
    except Exception as e:  # doesn't lose the plots
        print(f"variable: {type(e).__name__}: {e}")
        return {}


def _neo_methods(out, db, visits) -> dict:
    """digest2 against P(NEO) (``digest2.compare``); {} without digest2's scores."""
    from . import digest2
    try:
        return digest2.compare(out, db, visits)
    except Exception as e:  # a comparison failing doesn't lose the plots
        print(f"digest2 comparison: {type(e).__name__}: {e}")
        return {}


def _value(out, db, visits, include_likely) -> dict:
    """The eight figures on what the search is worth (``value``), and a sentence on each."""
    from . import value
    v = value.data(out, db, visits, include_likely)
    return dict(v, value_headlines=value.headlines(v))


# ---- PNGs

INK, MUTE, GRID, CAT_LIGHT = "#0b0b0b", "#52514e", "#e1e0d9", "#9fc0ea"


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTE)
    ax.tick_params(colors=MUTE, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_completeness(c: dict, path) -> Path:
    plt = _plt()
    from matplotlib.ticker import FuncFormatter, NullFormatter
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150, gridspec_kw={"width_ratios": [1.3, 1, 1]})
    color = COLORS["catalogued"]
    for ax, key, xlabel in ((axs[0], "by_snr", "signal at the predicted track (detector score)"),
                            (axs[1], "by_rate", "rate (deg/day)")):
        b = c[key]
        x = [r["x"] for r in b]
        y = [100 * r["frac"] for r in b]
        err = [[100 * (r["frac"] - r["lo68"]) for r in b], [100 * (r["hi68"] - r["frac"]) for r in b]]
        ax.errorbar(x, y, yerr=err, color=color, lw=2, marker="o", ms=5, capsize=0, elinewidth=1)
        if key == "by_snr":
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set_xlim(0, None)
        ax.set_ylim(-3, 103)
        ax.set_xlabel(xlabel, fontsize=9)
        _style(ax)
        for r, xi, yi in zip(b, x, y):
            ax.annotate(f"{r['n']}", (xi, yi), textcoords="offset points", xytext=(0, -13 if yi > 50 else 7),
                        ha="center", fontsize=6.5, color=MUTE)
    axs[0].set_ylabel("found (%)", fontsize=9)
    axs[0].set_title(f"All {c['n']} catalogued asteroids on ≥{c['min_frames']} frames: {c['found']} found",
                     fontsize=10, color=INK, loc="left")
    axs[1].set_title(f"Signal ≥ {c['snr_floor']:g} ({c['n_bright']}): by rate", fontsize=10, color=INK, loc="left")
    ax = axs[2]
    b = c["by_class"]
    ys = np.arange(len(b))[::-1]
    ax.errorbar([100 * r["frac"] for r in b], ys,
                xerr=[[100 * (r["frac"] - r["lo68"]) for r in b], [100 * (r["hi68"] - r["frac"]) for r in b]],
                fmt="o", color=color, ms=5, elinewidth=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r['class']} ({r['n']})" for r in b], fontsize=8)
    ax.set_xlim(-3, 103)
    ax.set_xlabel("found (%)", fontsize=9)
    ax.set_title(f"Signal ≥ {c['snr_floor']:g}: by orbit class", fontsize=10, color=INK, loc="left")
    _style(ax)
    fig.text(0.01, 0.01, "Numbers: asteroids in the bin. Bars: 68% interval.", fontsize=7.5, color=MUTE)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


MOTION_LABELS = 25  # #id labels per motion panel; more overlap into an unreadable mass


def _motion_ax(ax, m, zoom):
    from .heat import crowded, halo, heat, VIRIDIS
    objs = m["objects"]
    ref = m["main_belt"]
    cc = [o for o in objs if o["catalogue"] == "catalogued" and o["verdict"] == "confirmed"]
    if crowded(len(cc)):  # a heatmap; the rest on top as points
        if zoom and ref:
            xe = np.linspace(ref["vl"] - 8 * ref["sl"], ref["vl"] + 8 * ref["sl"], 61)
            ye = np.linspace(ref["vb"] - 8 * ref["sb"], ref["vb"] + 8 * ref["sb"], 61)
        else:
            vl, vb = [o["vl"] for o in objs], [o["vb"] for o in objs]
            xe = np.linspace(min(vl), max(vl), 101)
            ye = np.linspace(min(vb), max(vb), 101)
        heat(ax, [o["vl"] for o in cc], [o["vb"] for o in cc], VIRIDIS, xe, ye, zorder=2,
             label=f"{'catalogued, confirmed or not reviewed' if any(o.get('unreviewed') for o in cc) else 'confirmed, catalogued'} ({len(cc)})")
    for cat in ("catalogued", "not catalogued"):
        for verdict, filled in (("confirmed", True), ("likely", False)):
            sel = [o for o in objs if o["catalogue"] == cat and o["verdict"] == verdict]
            if not sel or (crowded(len(cc)) and cat == "catalogued" and verdict == "confirmed"):
                continue
            new = cat == "not catalogued"
            ax.scatter([o["vl"] for o in sel], [o["vb"] for o in sel], s=(8 if new else 12) * (1.2 if not filled else 1),
                       facecolors=COLORS[cat] if filled else "none", edgecolors="white" if filled else COLORS[cat],
                       linewidths=(0.3 if new else 0.6) if filled else (0.7 if new else 1.3), alpha=1 if new else 0.75,
                       zorder=4 if new else 3, path_effects=None if filled else halo(1.3 if new else 2.6), label=f"{verdict}, {cat} ({len(sel)})")
    if ref:
        t = np.linspace(0, 2 * np.pi, 200)
        ax.plot(ref["vl"] + 5 * ref["sl"] * np.cos(t), ref["vb"] + 5 * ref["sb"] * np.sin(t), "--", color=MUTE,
                lw=0.9, zorder=2, label="5σ of the main belt")
    lab = [o for o in objs if o["catalogue"] == "not catalogued" and (o.get("sigma") or 0) > (1.4 if zoom else 5)]
    if zoom and ref:  # only those inside the close-up
        lab = [o for o in lab if abs(o["vl"] - ref["vl"]) < 8 * ref["sl"] and abs(o["vb"] - ref["vb"]) < 8 * ref["sb"]]
    for o in sorted(lab, key=lambda o: -(o.get("sigma") or 0))[:MOTION_LABELS]:  # the most unusual only
        ax.annotate(f"#{o['id']}", (o["vl"], o["vb"]), textcoords="offset points", xytext=(5, 4),
                    fontsize=7, color=INK)
    ax.axhline(0, color=MUTE, lw=0.6, zorder=1)
    ax.axvline(0, color=MUTE, lw=0.6, zorder=1)
    if zoom and ref:
        ax.set_xlim(ref["vl"] - 8 * ref["sl"], ref["vl"] + 8 * ref["sl"])
        ax.set_ylim(ref["vb"] - 8 * ref["sb"], ref["vb"] + 8 * ref["sb"])
    else:
        ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("motion in ecliptic longitude, dλ cos β / dt (deg/day)", fontsize=9)
    ax.set_ylabel("motion in ecliptic latitude, dβ / dt (deg/day)", fontsize=9)
    _style(ax)


def plot_motion(m: dict, path) -> Path:
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.2), dpi=150)
    _motion_ax(axs[0], m, zoom=False)
    _motion_ax(axs[1], m, zoom=True)
    axs[0].set_title(f"Motion of the {m.get('which', 'confirmed and likely')} detections", fontsize=10, color=INK, loc="left")
    axs[1].set_title("Close up of the main belt", fontsize=10, color=INK, loc="left")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_astrometry(a: dict, path) -> Path:
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(13, 6), dpi=150)
    ax = axs[0]
    from .heat import crowded, halo, heat, VIRIDIS
    f = np.array(a["frames"]) if a["frames"] else np.zeros((0, 2))
    lim = 2.2 * a["pixel"]
    if crowded(len(f)):
        e = np.linspace(-lim, lim, 71)
        heat(ax, f[:, 0], f[:, 1], VIRIDIS, e, e, label="observations")
    else:
        ax.scatter(f[:, 0], f[:, 1], s=4, color=COLORS["catalogued"], alpha=0.35, lw=0)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(a["pixel"] * np.cos(t), a["pixel"] * np.sin(t), "--", color=MUTE, lw=0.9, label=f"1 pixel ({a['pixel']}\")")
    s = a["stats"]
    if s:
        ax.plot([s["median_dra"]], [s["median_ddec"]], "+", color=INK, ms=12, mew=1.5, label="median")
    ax.set_xlim(lim, -lim)  # east to the left, as on the sky
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("ΔRA cos Dec (arcsec, measured − catalogue)", fontsize=9)
    ax.set_ylabel("ΔDec (arcsec)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    out_of = int(np.sum((np.abs(f[:, 0]) > lim) | (np.abs(f[:, 1]) > lim))) if len(f) else 0
    ax.set_title(f"Every observation ({len(f)}" + (f", {out_of} off the plot" if out_of else "") + ")",
                 fontsize=10, color=INK, loc="left")
    _style(ax)
    ax = axs[1]
    o = a["objects"]
    cc = [x for x in o if x.get("verdict", "confirmed") == "confirmed"]
    if crowded(len(cc)):
        sc = [x["score"] for x in o]
        top = max([x["sep"] for x in o] + [a["pixel"] * 1.3])
        heat(ax, [x["score"] for x in cc], [x["sep"] for x in cc], VIRIDIS,
             np.geomspace(min(sc), max(sc) * 1.0001, 61), np.linspace(0, top, 51), label=f"confirmed ({len(cc)})")
        rest = [x for x in o if x not in cc]
    else:
        rest = o
    for verdict, filled in (("confirmed", True), ("likely", False)):
        sel = [x for x in rest if x.get("verdict", "confirmed") == verdict]
        if sel:
            ax.scatter([x["score"] for x in sel], [x["sep"] for x in sel], s=12 if filled else 16,
                       facecolors=COLORS["catalogued"] if filled else "none", edgecolors="none" if filled else COLORS["catalogued"],
                       linewidths=1.1, alpha=0.7 if filled else 0.9, zorder=3, label=f"{verdict} ({len(sel)})",
                       path_effects=None if filled else halo())
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_xscale("log")
    ax.axhline(a["pixel"], ls="--", color=MUTE, lw=0.9)
    ax.set_xlabel("track score", fontsize=9)
    ax.set_ylabel("offset of the detection's median position (arcsec)", fontsize=9)
    ax.set_ylim(0, max([x["sep"] for x in o] + [a["pixel"] * 1.3]))
    ax.set_title(f"Each detection ({len(o)})", fontsize=10, color=INK, loc="left")
    _style(ax)
    if s:
        fig.text(0.01, 0.01, f"Median offset ΔRA {s['median_dra']:+.2f}\", ΔDec {s['median_ddec']:+.2f}\"; "
                             f"RMS {s['rms_dra']:.2f}\" and {s['rms_ddec']:.2f}\"; 68% within {s['p68']:.2f}\", "
                             f"95% within {s['p95']:.2f}\". Catalogue: SkyBoT, shifted to the spacecraft; "
                             f"{a['loose_ephemeris']} detections left out (ephemeris worse than {a['max_eph_err']:g}\").",
                 fontsize=7.5, color=MUTE)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def _caption(o) -> str:
    when = (np.datetime64("1858-11-17") + np.timedelta64(int(round(o["t_ref"] * 86400)), "s")).astype(str)[:16]
    s = (f"#{o['id']} {o['verdict']}   RA {o['ra']:.4f}  Dec {o['dec']:+.4f}   {when.replace('T', ' ')} UTC   "
         f"{o['rate']:.3f} deg/day at PA {o['pa']:.0f}   score {o['score']:.1f}")
    if o.get("sigma") is not None:
        s += f"   motion {o['sigma']:.0f}σ from the main belt"
    if o.get("near"):
        s += f"\nnear {o['near']}"
    return s


def plot_gallery(g: list, sheets: dict, path) -> Path:
    """``sheets``: {id: PNG path}, the blind cutout sheets."""
    plt = _plt()
    import matplotlib.image as mpimg
    imgs = []
    for o in g:
        p = sheets.get(o["id"])
        try:
            imgs.append(mpimg.imread(p) if p else None)
        except (OSError, ValueError, SyntaxError):
            imgs.append(None)
    width = max([i.shape[1] for i in imgs if i is not None] + [900])
    heights = [(i.shape[0] if i is not None else 60) + 40 + 14 * bool(o.get("near")) for o, i in zip(g, imgs)] or [60]
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, sum(heights) / dpi + 0.5), dpi=dpi)
    fig.text(0.01, 1 - 0.25 / (sum(heights) / dpi + 0.5), f"Detections not catalogued ({len(g)}), "
             "most unusual motion first", fontsize=12, color=INK, va="center")
    top = sum(heights) + 50
    y = top - 50
    for o, im, h in zip(g, imgs, heights):
        cap = 40 + 14 * bool(o.get("near"))
        ax = fig.add_axes((0, (y - h) / top, (im.shape[1] if im is not None else width) / width,
                           (h - cap) / top))
        ax.axis("off")
        if im is not None:
            ax.imshow(im, interpolation="nearest", aspect="auto")
        fig.text(0.005, (y - cap / 2) / top, _caption(o), fontsize=9, color=INK, va="center", linespacing=1.3)
        y -= h
    if not g:
        fig.text(0.5, 0.5, "None yet", ha="center", color=MUTE)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return Path(path)


def sheets(db, ids) -> dict:
    ids = list(ids)
    if not ids:
        return {}
    from .campaign import w4_sheet
    out = {}
    for cid, sheet, verdict in db.execute(f"SELECT id, sheet, verdict FROM candidates "
                                          f"WHERE id IN ({','.join('?' * len(ids))})", ids):
        # with a verdict, the sheet with the W4 stacks where there is one
        out[cid] = str(w4_sheet(sheet)) if sheet and verdict and w4_sheet(sheet).exists() else sheet
    return out


AQUA = "#1baf7a"  # categorical slot 3
IDLE_SHADE = {"outside the hours": "#efeee9", "detection run": "#e1e0d9", "paused": "#e1e0d9",
              "waiting": "#efeee9", "not running": "#f4f3ef"}


def _bin_label(b, unit=""):
    if b.get("lo") is None:
        return f"<{b['hi']:g}{unit}"
    if b.get("hi") is None:
        return f"≥{b['lo']:g}{unit}"
    return f"{b['lo']:g}–{b['hi']:g}{unit}"


def plot_scores(sc: dict, path) -> Path:
    plt = _plt()
    from matplotlib.ticker import FuncFormatter, NullFormatter
    rows = sc["rows"]
    fig = plt.figure(figsize=(14, 6.4), dpi=150)
    gs = fig.add_gridspec(len(rows), 2, width_ratios=[1.2, 1], hspace=0.35, wspace=0.18)
    bins = sc["bins"]
    labels = [_bin_label(b) for b in bins]
    xs = np.arange(len(bins))
    for k, r in enumerate(rows):
        top = max(b[r] for b in bins) or 1
        ax = fig.add_subplot(gs[k, 0])
        ax.bar(xs, [b[r] for b in bins], width=0.8, color=COLORS["catalogued"] if r != "not reviewed" else "#9a9890")
        for x, b in zip(xs, bins):
            if b[r]:
                ax.annotate(str(b[r]), (x, b[r]), textcoords="offset points", xytext=(0, 2), ha="center",
                            fontsize=6.5, color=MUTE)
        ax.set_ylim(0, top * 1.25)
        ax.set_ylabel(f"{r}\n({sum(b[r] for b in bins)})", fontsize=8, rotation=0, ha="right", va="center")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels if k == len(rows) - 1 else [], fontsize=7.5)
        _style(ax)
        if k == 0:
            ax.set_title("Detections by track score and verdict", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("track score", fontsize=9)
    ax = fig.add_subplot(gs[:, 1])
    j = [b for b in bins if b["frac"] is not None and b["reviewed"] >= MIN_REVIEWED]
    ax.errorbar([b["x"] for b in j], [100 * b["frac"] for b in j],
                yerr=[[100 * (b["frac"] - b["lo68"]) for b in j], [100 * (b["hi68"] - b["frac"]) for b in j]],
                color=COLORS["catalogued"], lw=2, marker="o", ms=5, elinewidth=1)
    for b in j:
        ax.annotate(str(b["reviewed"]), (b["x"], 100 * b["frac"]), textcoords="offset points", xytext=(0, -13),
                    ha="center", fontsize=6.5, color=MUTE)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(min([60] + [100 * b["lo68"] - 5 for b in j]), 103)
    ax.set_xlabel("track score", fontsize=9)
    ax.set_ylabel("judged real, of those reviewed (%)", fontsize=9)
    ax.set_title(f"Expected real among the {sc['not_reviewed']} not reviewed: about {sc['expected_real']}",
                 fontsize=10, color=INK, loc="left")
    _style(ax)
    fig.text(0.01, 0.01, "Real: confirmed or likely. Numbers on the right: detections reviewed in the bin "
             f"(bins with fewer than {MIN_REVIEWED} not drawn); bars: 68% interval. "
             "The review order is random, so the reviewed are a fair sample.",
             fontsize=7.5, color=MUTE)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.93, bottom=0.12)
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


BRIGHT_LABELS = 5  # the brightest detections not catalogued, labelled


def plot_brightness(br: dict, path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
    e = np.array(br["edges"])
    n = np.array(br["catalogued"])
    ax.bar(e[:-1], n, width=np.diff(e) * 0.9, align="edge", color=COLORS["catalogued"],
           label=f"catalogued ({int(n.sum())})")
    objs = br["objects"]
    if objs:  # same bins, as an outline; a log scale, as there are ~20x fewer
        m = np.histogram([o["mag"] for o in objs], bins=e)[0]
        ax.stairs(m, e, color=COLORS["not catalogued"], lw=1.8, zorder=3, label=f"not catalogued ({len(objs)})")
        ax.set_yscale("log")
        ax.set_ylim(0.7, max(n.max() if n.size else 1, m.max()) * 3)
        stack = collections.Counter()  # labels in the same bin stack up
        for o in sorted(objs, key=lambda o: o["mag"])[:BRIGHT_LABELS]:  # the brightest few
            b = int(min(max(np.searchsorted(e, o["mag"], side="right") - 1, 0), len(m) - 1))
            ax.annotate(f"#{o['id']}", (o["mag"], max(m[b], n[b] if n.size else 0)), textcoords="offset points",
                        xytext=(0, 4 + 9 * stack[b]), ha="center", fontsize=6.5, color=INK)
            stack[b] += 1
    for m, c, lab in ((br["median_catalogued"], COLORS["catalogued"], "median, catalogued"),
                      (br["median_new"], COLORS["not catalogued"], "median, not catalogued")):
        if m is not None:
            ax.axvline(m, color=c, ls="--", lw=1, label=f"{lab} {m:.2f}")
    ax.set_xlabel("W3 magnitude (fainter →)", fontsize=9)
    ax.set_ylabel("detections (log scale)" if objs else "detections", fontsize=9)
    ax.set_title(f"Brightness of the {br.get('which', 'confirmed and likely')} detections", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_vmag(vm: dict, path) -> Path:
    """Left: the predicted V of the catalogued detections; right: V against
    the W3 the search measured (the spread across is albedo and distance)."""
    from matplotlib.colors import LogNorm
    from .heat import cmap
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    if not vm.get("n"):
        ax.text(0.5, 0.5, "no catalogued detections with a predicted V yet", ha="center", transform=ax.transAxes)
    else:
        e = np.array(vm["edges"])
        c, lk = np.array(vm["confirmed"]), np.array(vm["likely"])
        wd = np.diff(e) * 0.9
        ax.bar(e[:-1], c, width=wd, align="edge", color=COLORS["catalogued"], label=f"confirmed ({int(c.sum()):,})")
        if lk.sum():
            ax.bar(e[:-1], lk, bottom=c, width=wd, align="edge", color=CAT_LIGHT, label=f"likely ({int(lk.sum()):,})")
        ax.axvline(vm["median"], color=INK, ls="--", lw=1, label=f"median V {vm['median']:.1f}")
        ax.axvspan(vm["p5"], vm["p95"], color=GRID, alpha=0.5, zorder=0,
                   label=f"90% between V {vm['p5']:.1f} and {vm['p95']:.1f}")
        ax.set_xlabel("predicted V magnitude at the time of the images (fainter →)", fontsize=9)
        ax.set_ylabel("catalogued detections", fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        ax2 = axs[1]
        we = np.array(vm["w3_edges"])
        H = np.array(vm["v_by_w3"], float)
        if H.size and H.max() > 0:
            qm = ax2.pcolormesh(e, we, np.ma.masked_less(H, 1), cmap=cmap(COLORS["catalogued"]),
                                norm=LogNorm(1, max(H.max(), 2)), shading="flat", rasterized=True)
            cb = fig.colorbar(qm, ax=ax2, pad=0.02, fraction=0.05)
            cb.set_label("detections per cell", fontsize=8)
            cb.ax.tick_params(labelsize=7)
        if vm["median_by_w3"]:
            mm = np.array(vm["median_by_w3"])
            ax2.plot(mm[:, 1], mm[:, 0], color=COLORS["not catalogued"], lw=1.6, label="median V per W3 bin")
            ax2.plot(mm[:, 2], mm[:, 0], color=COLORS["not catalogued"], lw=0.9, ls="--", label="16% and 84%")
            ax2.plot(mm[:, 3], mm[:, 0], color=COLORS["not catalogued"], lw=0.9, ls="--")
            ax2.legend(fontsize=8, frameon=False, loc="upper right")
        ax2.invert_yaxis()
        ax2.set_xlabel("predicted V magnitude", fontsize=9)
        ax2.set_ylabel("measured W3 magnitude (brighter ↑)", fontsize=9)
        _style(ax2)
    _style(ax)
    ax.set_title(f"Predicted V of the {vm.get('which', 'confirmed and likely')} catalogued detections",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_single_frame(sf: dict, path) -> Path:
    """Left: the catalogued detections by their best single-frame z (left of
    the line: not visible on any one frame, found only by stacking); right:
    the share found only by stacking, per predicted V."""
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.15, 1]})
    ax, ax2 = axs
    if not sf.get("n"):
        ax.text(0.5, 0.5, "no catalogued detections with per-frame z yet", ha="center", transform=ax.transAxes)
    else:
        e = np.array(sf["edges"])
        c, lk = np.array(sf["confirmed"]), np.array(sf["likely"])
        ax.bar(e[:-1], c, width=np.diff(e) * 0.9, align="edge", color=COLORS["catalogued"],
               label=f"confirmed ({int(c.sum()):,})")
        if lk.sum():
            ax.bar(e[:-1], lk, bottom=c, width=np.diff(e) * 0.9, align="edge", color=CAT_LIGHT,
                   label=f"likely ({int(lk.sum()):,})")
        ax.set_xscale("log")
        ax.axvspan(e[0], sf["eye_z"], color=GRID, alpha=0.6, zorder=0,
                   label=f"z < {sf['eye_z']:g} on every frame: {sf['under']:,} ({100 * sf['under'] / sf['n']:.0f}%), "
                         "found only by stacking")
        ax.axvline(sf["eye_z"], color=INK, lw=1)
        ax.axvline(sf["eye_z_strict"], color=INK, lw=1, ls=":",
                   label=f"z < {sf['eye_z_strict']:g}: {sf['under_strict']:,} ({100 * sf['under_strict'] / sf['n']:.0f}%)")
        from matplotlib.ticker import FixedLocator, NullFormatter
        ticks = [t for t in (2, 3, 5, 7, 10, 20, 50, 100, 200, 500, 1000) if e[0] <= t <= e[-1]]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("signal-to-noise z in the best single frame (log scale)", fontsize=9)
        ax.set_ylabel("catalogued detections", fontsize=9)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        if sf["by_v"]:
            b = np.array(sf["by_v"])
            ax2.plot(b[:, 0], 100 * b[:, 2], color=COLORS["catalogued"], lw=2, marker="o", ms=4,
                     label=f"z < {sf['eye_z']:g} on every frame")
            ax2.plot(b[:, 0], 100 * b[:, 3], color=COLORS["catalogued"], lw=1.2, ls=":", marker="o", ms=3,
                     label=f"z < {sf['eye_z_strict']:g}")
            ax2.set_ylim(0, 100)
            ax2.legend(fontsize=8, frameon=False, loc="upper left")
        ax2.set_xlabel("predicted V magnitude (fainter →)", fontsize=9)
        ax2.set_ylabel("found only by stacking (%)", fontsize=9)
        ax2.set_title("Share found only by stacking, per 0.5 mag of V", fontsize=10, color=INK, loc="left")
    _style(ax)
    _style(ax2)
    ax.set_title(f"Best single frame of the {sf.get('which', 'confirmed and likely')} catalogued detections",
                 fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_galactic(g: dict, path) -> Path:
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)
    b = g["bins"]
    x = [f"{x['lo']}–{x['hi']}°\n{x['visits']} visits" for x in b]
    for ax, key, color, title in ((axs[0], "cat", COLORS["catalogued"], "Catalogued asteroids found per visit"),
                                  (axs[1], "new", COLORS["not catalogued"],
                                   "Detections not catalogued per visit (any verdict)")):
        ax.bar(range(len(b)), [r[key] for r in b], color=color, width=0.75)
        for i, r in enumerate(b):
            ax.annotate(f"{r[key]:.2f}", (i, r[key]), textcoords="offset points", xytext=(0, 2), ha="center",
                        fontsize=7, color=MUTE)
        ax.set_xticks(range(len(b)))
        ax.set_xticklabels(x, fontsize=7.5)
        ax.set_xlabel("|galactic latitude| of the field", fontsize=9)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_ecliptic(e: dict, path) -> Path:
    plt = _plt()
    fig, axs = plt.subplots(3, 1, figsize=(13, 7.5), dpi=150, sharex=True)
    v = e["visits"]
    lam = [r["elon"] for r in v]
    for ax, key, color, label in ((axs[0], "crossing", "#9a9890", "catalogued asteroids on the field (≥3 frames)"),
                                  (axs[1], "cat", COLORS["catalogued"], "catalogued asteroids found"),
                                  (axs[2], "new", COLORS["not catalogued"], "detections not catalogued")):
        for lo, hi in e["galactic_plane"]:
            ax.axvspan(lo, hi, color="#efeee9", lw=0, zorder=0)
        ax.scatter(lam, [r[key] for r in v], s=10, color=color, lw=0, zorder=3)
        ax.set_ylabel("per visit", fontsize=8)
        ax.set_title(label, fontsize=9, color=INK, loc="left")
        _style(ax)
    axs[0].annotate("galactic plane (|b| < 10°)", (e["galactic_plane"][0][0], 1), xycoords=("data", "axes fraction"),
                    xytext=(3, -10), textcoords="offset points", fontsize=7, color=MUTE) if e["galactic_plane"] else None
    axs[-1].set_xlim(0, 360)
    axs[-1].set_xticks(range(0, 361, 30))
    axs[-1].set_xlabel("ecliptic longitude of the field (deg)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_solar_system(ss: dict, path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9.5, 9.5), dpi=150)
    t = np.linspace(0, 2 * np.pi, 360)
    for name, r in ss["planets"].items():
        ax.plot(r * np.cos(t), r * np.sin(t), color=GRID if name != "Earth" else MUTE, lw=0.8, zorder=1)
        ax.annotate(name, (r * np.cos(np.radians(100)), r * np.sin(np.radians(100))), fontsize=7, color=MUTE)
    from .heat import GREY, crowded, halo, heat, VIRIDIS
    lim = 5.8
    edges = np.linspace(-lim, lim, 121)
    c = np.array(ss["context"]) if ss["context"] else np.zeros((0, 2))
    if crowded(len(c)):
        heat(ax, c[:, 0], c[:, 1], GREY, edges, edges, zorder=2, label=f"catalogued asteroids on searched fields ({len(c)})")
    else:
        ax.scatter(c[:, 0], c[:, 1], s=2, color="#c3c2b7", lw=0, zorder=2,
                   label=f"catalogued asteroids on searched fields ({len(c)})")
    if ss["earth"]:
        e = np.array(ss["earth"])
        ax.plot(e[:, 0], e[:, 1], color=INK, lw=2.2, zorder=4, label="the Earth (WISE) during the visits")
    colors = {"main belt": COLORS["catalogued"], "Cybele, Hilda": AQUA, "Jupiter Trojans": INK,
              "NEA, Mars-crosser": COLORS["not catalogued"]}
    colors.update({g: MUTE for g in ss["groups"] if g not in colors})
    mb = [o for o in ss["objects"] if o["group"] == "main belt" and o["verdict"] == "confirmed"]
    if crowded(len(mb)):
        heat(ax, [o["x"] for o in mb], [o["y"] for o in mb], VIRIDIS, edges, edges, zorder=3,
             label=f"found: main belt, confirmed ({len(mb)})")
    for g in ss["groups"]:
        for verdict, filled in (("confirmed", True), ("likely", False)):
            sel = [o for o in ss["objects"] if o["group"] == g and o["verdict"] == verdict]
            if not sel or (g == "main belt" and filled and crowded(len(mb))):
                continue
            big = g != "main belt"
            ax.scatter([o["x"] for o in sel], [o["y"] for o in sel], s=(30 if big else 9) * (1 if filled else 1.4),
                       facecolors=colors[g] if filled else "none", edgecolors="white" if filled else colors[g],
                       lw=(0.6 if big else 0.3) if filled else 1.1, zorder=5 if big else 4,
                       path_effects=None if filled else halo(),
                       label=f"found: {g}{'' if filled else ', likely'} ({len(sel)})")
    for o in ss["objects"]:
        if o["group"] == "NEA, Mars-crosser":
            ax.annotate(o["known_name"] or "", (o["x"], o["y"]), textcoords="offset points", xytext=(5, 4),
                        fontsize=7, color=INK)
    ax.plot([0], [0], "o", color="#eda100", ms=9, zorder=6)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("x (AU, toward the vernal equinox)", fontsize=9)
    ax.set_ylabel("y (AU)", fontsize=9)
    ax.set_title("Where the asteroids were, seen from ecliptic north", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_progress(pr: dict, path) -> Path:
    plt = _plt()
    import matplotlib.dates as mdates

    def local(t):
        return datetime.fromisoformat(t).astimezone().replace(tzinfo=None)

    fig, axs = plt.subplots(3, 1, figsize=(13, 7.5), dpi=150, sharex=True)
    v = pr["visits"]
    if not v:
        fig.text(0.5, 0.5, "No visits searched yet", ha="center", color=MUTE)
    else:
        t = [local(r[0]) for r in v]
        det = np.cumsum([r[1] for r in v])
        known = np.cumsum([r[2] for r in v])
        series = ((np.arange(1, len(v) + 1), "#52514e", "visits searched"),
                  (known, COLORS["catalogued"], "catalogued asteroids found"),
                  (det - known, COLORS["not catalogued"], "detections not catalogued"))
        end = max(t[-1], datetime.now())
        for ax, (y, color, label) in zip(axs, series):
            seen = set()
            for a, b, kind in pr["idle"]:
                ax.axvspan(local(a), local(b) if b else end,
                           color=IDLE_SHADE.get(kind, "#efeee9"), lw=0, zorder=0,
                           label=None if kind in seen or ax is not axs[0] else kind)
                seen.add(kind)
            ax.step(t, y, where="post", color=color, lw=2, zorder=3)
            ax.set_title(f"{label}: {int(y[-1])}", fontsize=9, color=INK, loc="left")
            _style(ax)
        if pr["idle"]:
            axs[0].legend(fontsize=7.5, frameon=False, loc="upper left", title="not searching:", title_fontsize=7.5)
        axs[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        axs[-1].set_xlim(t[0], end)
    axs[-1].set_xlabel(f"date ({time.strftime('%Z')})", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_discovery(dl: dict, path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(11, 5), dpi=150)
    e = np.array(dl["edges"], float)
    a, b = np.array(dl["discovery"]), np.array(dl["designation"])
    top = max(1, int((a + b).max()) if a.size else 1) * 1.25
    ax.axvspan(0, e[-1], color=AQUA, alpha=0.07, lw=0, zorder=0)
    ax.bar(e[:-1], a, width=0.86, align="edge", color=COLORS["catalogued"],
           label=f"credited discovery date ({int(a.sum())})")
    ax.bar(e[:-1], b, width=0.86, align="edge", bottom=a, color=AQUA, edgecolor="white", lw=0.8,
           label=f"no credited discovery (unnumbered): provisional designation date ({int(b.sum())})")
    ax.axvline(0, color=INK, lw=1)
    n, k = dl["n"], dl["before"]
    if n:
        ax.text(0.4, top * 0.93, f"seen by WISE before discovery: {k} of {n} ({100 * k / n:.0f}%) →"
                + (f"\n({dl['unsure']} more too close to tell)" if dl["unsure"] else ""),
                fontsize=9, color=INK, va="top")
        ax.text(-0.4, top * 0.93, "← discovered before the WISE image", fontsize=9, color=MUTE, va="top", ha="right")
    ax.set_ylim(0, top)
    ax.set_xlim(e[0] - 0.3, e[-1] + 0.3)
    ticks = [t for t in range(int(e[0]), int(e[-1]) + 1) if t % 5 == 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"≤{t}" if t == dl["lag_min"] else (f"+{t}" if t > 0 else str(t)) for t in ticks])
    ax.set_xlabel("discovery date − date of the WISE image it was found on (years)", fontsize=9)
    ax.set_ylabel("catalogued asteroids", fontsize=9)
    ax.set_title("When the catalogued asteroids found were discovered, relative to the WISE images",
                 fontsize=10, color=INK, loc="left")
    notes = []
    if dl["pending"]:
        notes.append(f"{dl['pending']} discovery dates not looked up yet")
    if dl["earliest"] is not None and dl["earliest"] < dl["lag_min"]:
        notes.append(f"leftmost bar: discovered {-dl['lag_min']} or more years before (earliest {-dl['earliest']:.0f})")
    if notes:
        ax.set_title("\n".join(notes), fontsize=7.5, color=MUTE, loc="right")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


QUALITY_STYLE = {"good": dict(fill=True), "fair": dict(fill=False), "poor": dict(fill=False)}


ORBIT_LABELS = 20
NEO_COLOR = "#7b3fc4"  # likely NEOs on the orbit plot: purple, apart from the orange of the rest


def plot_orbits(ob: dict, path) -> Path:
    """Three panels: the orbits from ecliptic north (each object's most
    probable orbit, and where its sample orbits put it at the time), then
    a-e and a-i with 68% ranges over the catalogued asteroids' orbits."""
    plt = _plt()
    fig = plt.figure(figsize=(15, 6.4), dpi=150)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], hspace=0.32, wspace=0.18)
    ax0 = fig.add_subplot(gs[:, 0])
    ax1, ax2 = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    new = COLORS["not catalogued"]
    t = np.linspace(0, 2 * np.pi, 360)
    for name, r in ob["planets"].items():
        ax0.plot(r * np.cos(t), r * np.sin(t), color=GRID if name != "Earth" else MUTE, lw=0.9, zorder=1)
        ax0.annotate(name, (r * np.cos(np.radians(100)), r * np.sin(np.radians(100))), fontsize=7, color=MUTE)
    ax0.plot([0], [0], "o", color="#eda100", ms=8, zorder=6)
    from .heat import halo
    labelled = 0  # objects come most likely NEO first
    for o in ob["objects"]:
        likely_neo = o["likely_neo"]
        good = o["quality"] == "good"
        col = NEO_COLOR if likely_neo else new
        if o.get("cloud"):
            c = np.array(o["cloud"])
            ax0.scatter(c[:, 0], c[:, 1], s=3 if likely_neo else 1, color=col, alpha=0.35 if likely_neo else 0.15,
                        lw=0, zorder=3)
        if o.get("path"):  # hundreds of orbits: the main-belt-like ones thin and faint, the likely NEOs bold
            pth = np.array(o["path"])
            ax0.plot(pth[:, 0], pth[:, 1], color=col, lw=1.4 if likely_neo else 0.35,
                     alpha=(0.95 if good else 0.6) if likely_neo else (0.3 if good else 0.15),
                     ls="-" if good else "--", zorder=5 if likely_neo else 4)
            if likely_neo and o.get("cloud") and labelled < ORBIT_LABELS:
                labelled += 1
                ax0.annotate(f"#{o['id']}", o["cloud"][0], textcoords="offset points", xytext=(5, 4), fontsize=8,
                             color=INK, zorder=7, path_effects=halo(2.2))
    lim = 5.8
    ax0.set_xlim(-lim, lim)
    ax0.set_ylim(-lim, lim)
    ax0.set_aspect("equal")
    ax0.set_xlabel("x (AU, toward the vernal equinox)", fontsize=9)
    ax0.set_ylabel("y (AU)", fontsize=9)
    ax0.set_title(f"Fitted orbits of the detections not catalogued ({len(ob['objects'])}), from ecliptic north",
                  fontsize=10, color=INK, loc="left")
    from matplotlib.lines import Line2D
    ax0.legend(handles=[Line2D([], [], color=new, lw=1.2, label="most probable orbit (good fit)"),
                        Line2D([], [], color=new, lw=0.9, ls="--", alpha=0.6, label="most probable orbit (fair/poor fit)"),
                        Line2D([], [], color=new, marker="o", ls="", ms=3, alpha=0.5, label="sample orbits: position then"),
                        Line2D([], [], color=NEO_COLOR, lw=2, label=f"likely NEO (both priors); the {ORBIT_LABELS} likeliest labelled")],
               fontsize=7.5, loc="lower left", frameon=True, facecolor="white", edgecolor="none",
               framealpha=0.85)  # over the orbits: a white backing keeps it readable
    _style(ax0)
    bg = np.array(ob["background"]) if ob["background"] else np.zeros((0, 3))
    aa = np.linspace(1.0, 6.0, 200)
    from .heat import GREY, crowded, halo, heat, VIRIDIS
    for ax, k, ylab, ylim in ((ax1, "e", "eccentricity e", (0, 1)), (ax2, "i", "inclination i (deg)", None)):
        col = bg[:, 1 if k == "e" else 2]
        if crowded(len(bg)):
            heat(ax, bg[:, 0], col, GREY, np.linspace(1.0, 6.0, 101),
                 np.linspace(0, 1, 41) if k == "e" else np.linspace(0, I_MAX, 61),
                 label=f"catalogued asteroids found ({len(bg)})")
        else:
            ax.scatter(bg[:, 0], col, s=2, color="#c3c2b7", lw=0, zorder=1,
                       label=f"catalogued asteroids found ({len(bg)})")
        if k == "e":
            ax.plot(aa, np.clip(1 - ob["neo_q"] / aa, 0, 1), color=MUTE, lw=1, ls=":", zorder=2,
                    label=f"perihelion q = {ob['neo_q']} AU (NEO left of it)")
        top = ylim[1] if ylim else I_MAX
        if k == "i":  # prograde below 90°, retrograde above
            ax.axhline(90.0, color=MUTE, lw=0.9, ls="--", zorder=2)
            ax.set_yticks(range(0, int(I_MAX) + 1, 30))
            for va, dy, txt in (("top", -3.0, "prograde ↓"), ("bottom", 3.0, "retrograde ↑")):
                ax.text(5.85, 90.0 + dy, txt, ha="right", va=va, fontsize=8, color=MUTE, zorder=2)
        for o in ob["objects"]:
            a, y = o["a"], o[k]
            if not a or not y:
                continue
            fill = o["quality"] == "good"
            neo = o["likely_neo"]
            col = NEO_COLOR if neo else new
            for xs, ys in (([a[1], a[3]], [y[2], y[2]]), ([a[2], a[2]], [y[1], y[3]])):
                ax.plot(xs, ys, color=col, lw=0.6 if neo else 0.4, alpha=0.4 if neo else 0.18, zorder=5 if neo else 3,
                        solid_capstyle="butt")
            xm, ym = min(a[2], 5.95), min(y[2], top * 0.99)
            mk = ">" if a[2] > 5.95 else ("^" if y[2] > top else "o")
            ax.plot([xm], [ym], mk, ms=4.2 if neo else 3.6, color=col, mfc=col if fill else "white", mew=0.8,
                    zorder=6 if neo else 4)
        ax.set_xlim(1.0, 6.0)
        ax.set_ylim(0, top)
        ax.set_ylabel(ylab, fontsize=9)
        _style(ax)
    ax2.set_xlabel("semi-major axis a (AU). Medians with 68% ranges; filled: good fit; arrows: beyond the axis",
                   fontsize=9)
    h, _ = ax1.get_legend_handles_labels()
    ax1.legend(handles=h + [Line2D([], [], color=new, marker="o", ls="", ms=4, label="not catalogued"),
                            Line2D([], [], color=NEO_COLOR, marker="o", ls="", ms=4, label="likely NEO")],
               fontsize=7.5, frameon=False, loc="upper right")
    ax1.set_title("Orbital elements against the catalogued asteroids", fontsize=10, color=INK, loc="left")
    fig.subplots_adjust(left=0.05, right=0.98, top=0.94, bottom=0.09)
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


I_MAX = 180.0  # inclination axes: prograde orbits 0-90°, retrograde 90-180°


def plot_neo_methods(c: dict, path) -> Path:
    """digest2 against P(NEO): ROC curves on the catalogued, and the two
    scores of each uncatalogued detection judged real."""
    plt = _plt()
    from matplotlib.ticker import FuncFormatter
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9), dpi=250, gridspec_kw={"width_ratios": [1, 1.15]})
    blue, orange = COLORS["catalogued"], COLORS["not catalogued"]
    o = (c.get("catalogued") or {}).get("orbit")
    ax = axs[0]
    if o:
        floor = 1e-3
        for key, col, ls, lab in (("p_neo", blue, "-", "P(NEO), population prior"),
                                  ("p_neo_flat", blue, ":", "P(NEO), flat prior"),
                                  ("thermal", orange, "-", "digest2, H from W3"),
                                  ("optical", orange, ":", "digest2, H from predicted V")):
            r = np.array(o["roc"][key])
            ax.plot(np.maximum(r[:, 0], floor), 100 * r[:, 1], color=col, ls=ls, lw=1.4, drawstyle="steps-post",
                    label=f"{lab} (AUC {o['auc'][key]:.3f})")
        for key, col, mk, lab in (("d2", orange, "D", f"D2 ≥ {c['threshold']:g}"),
                                  ("p_low", blue, "o", f"P ≥ {c['p_low']:g}"),
                                  ("p_high", blue, "s", f"P ≥ {c['p_high']:g}")):
            p = o[key]
            x, y = max(p["other_frac"], floor), 100 * p["neo_frac"]
            ax.scatter([x], [y], s=30, marker=mk, color=col, edgecolors="white", lw=1, zorder=4)
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(4, -9), fontsize=6, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(floor * 0.9, 1.05)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:g}%"))
        ax.set_ylim(-2, 102)
        ax.legend(fontsize=5.6, frameon=False, loc="lower right", handlelength=2.2)
        ax.set_title(f"Catalogued: {o['n_neo']} NEAs among {o['n']:,}", fontsize=8, color=INK, loc="left")
    ax.set_xlabel("other asteroids flagged (weighted)", fontsize=7.5)
    ax.set_ylabel("NEAs flagged (%)", fontsize=7.5)
    _style(ax)
    ax.tick_params(labelsize=6.5)

    ax = axs[1]
    lo = 1e-4
    rng = np.random.default_rng(0)

    def jit(x):  # digest2 piles up at 0 and 100: spread the points a little to show how many
        x = np.asarray(x, float)
        return x + rng.uniform(-1.2, 1.2, len(x))
    cp = c.get("catalogued_points") or []
    if cp:
        a = np.array([[x, max(p, lo)] for x, p, neo in cp if not neo])
        if len(a):
            ax.scatter(jit(a[:, 0]), a[:, 1], s=2.5, color=GRID, lw=0, label="catalogued, not NEA", zorder=1)
        a = np.array([[x, max(p, lo)] for x, p, neo in cp if neo])
        if len(a):
            ax.scatter(jit(a[:, 0]), a[:, 1], s=14, facecolors="none", edgecolors=blue, lw=0.9,
                       label="catalogued NEA", zorder=3)
    r = (c.get("uncatalogued") or {}).get("real") or {}
    pts = np.array(r.get("points") or [], float).reshape(-1, 2)
    if len(pts):
        ax.scatter(jit(pts[:, 0]), np.maximum(pts[:, 1], lo), s=6, color=orange, edgecolors="white", lw=0.25,
                   label="not catalogued, confirmed or likely", zorder=2)
    ax.axvline(c.get("threshold", 65), color=MUTE, ls="--", lw=1)
    ax.axhline(c.get("p_high", 0.5), color=MUTE, ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_ylim(lo * 0.7, 1.6)
    ax.set_xlim(-4, 104)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    if r.get("with_p"):
        for (x, y, k) in ((84, 1.25, "both"), (30, 1.25, "p_only"), (84, lo * 0.85, "d2_only"),
                          (30, lo * 0.85, "neither")):
            ax.text(x, y, f"{r[k]}", fontsize=7, color=orange, weight="bold", ha="center", va="center")
    ax.set_xlabel("digest2 NEO score (H from W3)", fontsize=7.5)
    ax.set_ylabel("P(NEO) from the orbit fit", fontsize=7.5)
    ax.set_title(f"Not catalogued, real: {r.get('with_p', 0)} with both (rank corr. "
                 f"{r.get('spearman', float('nan')):.2f})", fontsize=8, color=INK, loc="left")
    _style(ax)
    ax.tick_params(labelsize=6.5)
    fig.legend(*ax.get_legend_handles_labels(), fontsize=6, frameon=False, loc="lower center",
               bbox_to_anchor=(0.5, 0.06), ncol=3, markerscale=1.6)
    fig.text(0.01, 0.008, f"Left: rates below 0.1% drawn at 0.1%. Right: P(NEO) below {lo:g} drawn at {lo:g};\n"
             "digest2 scores spread ±1.2 to show the piles at 0 and 100; dashed: D2 = 65 (the MPC's threshold), "
             "P(NEO) = 0.5; orange numbers: the uncatalogued in each quadrant.", fontsize=5.4, color=MUTE)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.5)
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


PLOTS = ("completeness", "motion", "gallery", "orbits", "astrometry", "discovery",
         "scores", "brightness", "vmag", "single_frame", "galactic", "ecliptic", "solar_system", "progress",
         "stacking", "recovery", "wise_catalog", "orbit_gain", "sizes", "funnel", "yield", "review", "neo_methods", "variable", "variable_size", "variable_epochs", "diameters", "diameters_checks", "inertia", "links")


def render(name: str, d: dict, db, path) -> Path:
    if name == "completeness":
        return plot_completeness(d["completeness"], path)
    if name == "motion":
        return plot_motion(d["motion"], path)
    if name == "astrometry":
        return plot_astrometry(d["astrometry"], path)
    if name == "gallery":
        return plot_gallery(d["gallery"], sheets(db, [o["id"] for o in d["gallery"]]), path)
    if name == "variable":
        from . import variable
        return variable.plot(d["variable"], path)
    if name == "variable_size":
        from . import variable
        return variable.plot_size(d["variable"].get("by_size") or {}, path)
    if name == "variable_epochs":
        from . import variable
        return variable.plot_epochs(d["variable"].get("epochs") or {}, path)
    if name == "diameters":
        from . import diameters
        return diameters.plot(d["diameters"], path)
    if name == "inertia":
        from . import inertia
        return inertia.plot(d.get("inertia") or {}, path)
    if name == "links":
        from . import link
        return link.plot(d.get("links") or {}, path)
    if name == "diameters_checks":
        from . import diameters
        return diameters.plot_checks(d["diameters"], path)
    from . import value
    if name in value.NAMES:
        return value.render(name, d, path)
    fn = {"scores": plot_scores, "brightness": plot_brightness, "vmag": plot_vmag, "single_frame": plot_single_frame,
          "galactic": plot_galactic,
          "ecliptic": plot_ecliptic, "solar_system": plot_solar_system, "progress": plot_progress,
          "discovery": plot_discovery, "orbits": plot_orbits, "neo_methods": plot_neo_methods}.get(name)
    if fn is None:
        raise ValueError(name)
    return fn(d[name], path)


def write_plots(out, directory=None, include_likely: bool = True, names=PLOTS) -> list:
    """The plots as PNGs in ``directory`` (default ``OUT/plots``)."""
    db = C.connect(out)
    if "discovery" in names:
        fetch_discoveries(out, db, include_likely, log=print)
    d = data(out, db, include_likely)
    directory = Path(directory) if directory else Path(out) / "plots"
    directory.mkdir(parents=True, exist_ok=True)
    return [render(n, d, db, directory / f"{n}.png") for n in names]
