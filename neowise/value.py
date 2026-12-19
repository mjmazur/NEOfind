"""What the campaign is worth: eight figures on what the search finds that
nothing else did, and what that adds (``neowise plots``, the review page's
Plots tab, the PDF report and the paper).

* Stacking: each detection's stacked signal against its best single
  frame. Below 5 sigma on every frame, nothing that looks at one frame at a
  time could have found it.
* Recovery: of the catalogued asteroids that crossed a searched field, the
  fraction found by predicted V magnitude and by absolute magnitude H.
* WISE's catalogue: the same asteroids against WISE's own Known Solar
  System Object Possible Association List (IRSA ``*_p1ba_mch``): which ones
  WISE's single-exposure catalogue detected on enough frames
  (``WISE_MIN_FRAMES``) for its moving-object pipeline, and which ones only
  this search found. ``neowise wise-lists OUT`` fetches it.
* Orbit gain: the JPL condition codes of the catalogued asteroids found, and
  for those first observed after WISE saw them, how much longer their arc
  gets (JPL's record, ``precovery_jpl.json``; Horizons' 3 sigma at the
  detection from ``precovery.json``).
* Sizes: diameters from the W3 flux (NEATM), against NEOWISE's (IRSA
  ``neowisesbpropv2``, also fetched by ``wise-lists``), and by distance from
  the Sun, the detections not catalogued from their orbit fits' distances.
* Funnel: frames to candidates to reviewed detections, precoveries and
  repeat sightings.
* Yield: cumulative detections against visits searched, and per field by
  ecliptic latitude, projected over every field of the 2010 sky.
* Review: how the blind review does on its test cards (catalogued asteroids
  and decoys) by track score, from the game's record (``OUT/game``).
"""
from __future__ import annotations

import functools
import json
import math
import sqlite3
import threading
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

from . import plots as P

NAMES = ("stacking", "recovery", "wise_catalog", "orbit_gain", "sizes", "funnel", "yield", "review", "purity")
TITLES = {"stacking": "Stacking against single frames", "recovery": "Recovery of the catalogued asteroids",
          "wise_catalog": "Against WISE's own catalogue", "orbit_gain": "What the detections add to orbits",
          "sizes": "Sizes from the thermal flux", "funnel": "From frames to findings",
          "yield": "Yield and the whole 2010 sky", "review": "How reliable the blind review is",
          "purity": "How many of the uncatalogued are real"}
SHORT = {"stacking": "Stacking", "recovery": "Recovery", "wise_catalog": "WISE's catalogue", "orbit_gain": "Orbit gain",
         "sizes": "Sizes", "funnel": "Funnel", "yield": "Yield", "review": "Review reliability", "purity": "Real share"}
DESCRIPTIONS = {  # what each figure shows: the page's hint, the report's and the paper's caption
    "stacking": "Each detection's stacked signal (its track score) against its strongest single frame (a), and the number "
                "of frames on which it reaches 5σ (b). Below the dashed line no single frame shows it at 5σ; a search that "
                "links single-frame detections needs it on several frames (WISE's moving-object pipeline needed 5).",
    "recovery": "Of the catalogued asteroids that crossed a searched field on at least 3 frames, the fraction found by "
                "predicted V magnitude (a) and by absolute magnitude H (b; top axis: the diameter at albedo 0.1), by orbit "
                "group. Jupiter Trojans (dashed) apart from Cybeles and Hildas: ~1.5 AU farther from the Sun, so colder "
                "and fainter at 12 µm at the same H. Bars: 68% intervals.",
    "wise_catalog": "The catalogued asteroids on at least 5 frames of a visit: found by this search (solid), and detected on "
                    "5 or more of the frames by WISE's single-exposure source catalogue (dashed; WISE's Known Solar System "
                    "Object Possible Association List; 5 was the minimum for WISE's moving-object pipeline), by the signal "
                    "on the asteroid's predicted track (a) and its predicted V magnitude (b). Only asteroids known when "
                    "WISE's list was made can be compared. Bars: 68% intervals.",
    "orbit_gain": "(a) JPL orbit condition codes (0 best, 9 worst) of the catalogued asteroids found; grey: first observed "
                  "before WISE and well determined (code 0-2). (b) For those found before their first observation on "
                  "record: the arc on record, and how much longer this detection makes it. Colour: condition code as in "
                  "(a); rings: identification verified with JPL Horizons; stars: also improving the orbit (Horizons' "
                  "3σ at the detection at least 1.5\").",
    "sizes": "Diameters from the W3 flux (NEATM, beaming parameter 0.79 + 0.011 per degree of phase angle), this search's "
             "magnitudes first put on WISE's catalogue scale. (a) Against NEOWISE's published diameters of the same "
             "asteroids. (b) Against distance from the Sun; the detections not catalogued at their orbit fits' distances "
             "(bars: 68% ranges).",
    "funnel": "From the frames searched to the findings: trial tracks (detections linked across frames and peaks of the "
              "shift-and-stack), tracks refined, detections; catalogued or not, reviewed, judged real; and precoveries.",
    "yield": "(a) Cumulative detections against visits searched. (b) Per band of ecliptic latitude, per field searched "
             "times every field of the sky in that band: the uncatalogued asteroids (filled; within 10° the detections "
             "judged real, those not reviewed yet counted at the fraction of the reviewed judged real; beyond 10° the "
             "catalogued times the ratio found within 10°), every detection judged real (outline: an upper limit, as off "
             "the ecliptic most are likely false positives) and the precoveries. Bars: Poisson 68%.",
    "review": "The blind review's answers by track score: catalogued asteroids (test cards) called real, decoys (a "
              "catalogued asteroid's track with its motion reversed) discarded, and detections not catalogued called "
              "real. Score bins with fewer than 8 cards are not drawn. Bars: 68% intervals.",
    "purity": "The share of the uncatalogued detections that are real, by track score (a) and number of frames (b): of "
              "those confirmed, of those judged likely, and of all of them before review. From the blind review: the "
              "catalogued test cards show how a real object of that score (frames) is answered, the uncatalogued cards "
              "are fitted as a mixture of such real objects and false ones answered alike in every bin. Dashed: chance "
              "alignments passing the thresholds in time-scrambled copies of past visits, per uncatalogued detection of "
              "the same visits. Bands: 95% intervals (bootstrap, and how often a false one is confirmed drawn from its "
              "likelihood). Grey numbers: uncatalogued cards per bin.",
}
ASSOC_NAME = "wise_assoc.json"
DIAM_NAME = "neowise_diameters.json"
WISE_MIN_FRAMES = 5  # WISE's moving-object pipeline linked tracklets of at least 5 detections (Mainzer et al. 2011)
MCH = {"allsky": "allsky_4band_p1ba_mch", "cryo_3band": "allsky_3band_p1ba_mch", "postcryo": "allsky_2band_p1ba_mch"}
TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
VISITS_PER_QUERY = 10
GREY, AQUA = "#9a9890", P.AQUA
CAT, NEW = P.COLORS["catalogued"], P.COLORS["not catalogued"]
AU_M = 1.495978707e11


# ---------------------------------------------------------------- IRSA lists

def _unpack_number(s: str) -> Optional[str]:
    """MPC packed number ("P6729" -> "256729", "80443" -> "80443")."""
    s = s.strip()
    if s.isdigit():
        return str(int(s))
    if len(s) == 5 and s[0].isalpha() and s[1:].isdigit():
        c = s[0]
        k = ord(c) - 55 if c.isupper() else ord(c) - 61
        return str(k * 10000 + int(s[1:]))
    return None


def mch_key(objid: str) -> tuple:
    """(number or None, designation) of an association list's objid,
    "(P6729)                  2008 AW113" or "2003 QR43"."""
    objid = objid.strip()
    num = None
    if objid.startswith("("):
        end = objid.index(")")
        num = _unpack_number(objid[1:end])
        objid = objid[end + 1:].strip()
    return num, objid


def _tap_csv(query: str, timeout: float = 900.0, tries: int = 4) -> list:
    """An IRSA TAP query (POSTed: a long one doesn't fit in a URL), through the
    shared IRSA limiter, retried with a growing pause."""
    import csv
    import io
    import urllib.request
    from .query import IRSA, USER_AGENT
    body = urllib.parse.urlencode({"QUERY": query, "FORMAT": "csv", "LANG": "ADQL"}).encode()
    for k in range(tries):
        try:
            with IRSA.slot():
                req = urllib.request.Request(TAP, data=body, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    text = r.read().decode()
            return list(csv.DictReader(io.StringIO(text)))
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(10 * 2 ** k)


def _visit_frames(d: str) -> list:
    try:
        return json.loads((Path(d) / "visit.json").read_text())["frames"]
    except (OSError, ValueError, KeyError):
        return []


def fetch_assoc(out, db=None, per_query: int = VISITS_PER_QUERY, log=print, stop=None) -> int:
    """WISE's association list for every searched visit not yet in
    ``OUT/wise_assoc.json``: {visit: {"objs": {key: [frames predicted,
    frames with a WISE source matched, of them measured in W3, designation,
    median W3 profile-fit magnitude of those]}}}, keys the number (as text)
    or the designation. One connection, ``per_query``
    visits a query; saved after each. Returns the visits added."""
    from . import campaign as C
    out = Path(out)
    db = db or C.connect(out)
    p = out / ASSOC_NAME
    cache = json.loads(p.read_text()) if p.exists() else {"visits": {}}
    todo = [r[0] for r in db.execute("SELECT dir FROM visits WHERE status='done' ORDER BY dir")
            if r[0] not in cache["visits"]]
    log(f"wise-lists: {len(cache['visits'])} visits have WISE's association list, {len(todo)} to fetch")
    added = 0
    for k in range(0, len(todo), per_query):
        if stop is not None and stop():
            break
        batch = todo[k:k + per_query]
        frames = {d: _visit_frames(d) for d in batch}
        by_table = {}
        for d, fr in frames.items():
            for f in fr:
                if f.get("table") in MCH:
                    by_table.setdefault(MCH[f["table"]], set()).add((f["scan_id"], int(f["frame_num"])))
        owner = {(f["scan_id"], int(f["frame_num"])): d for d, fr in frames.items() for f in fr}
        res = {d: {"objs": {}} for d in batch}
        try:
            for table, fs in by_table.items():
                where = " or ".join(f"(scan_id='{s}' and frame_num={n})" for s, n in sorted(fs))
                for row in _tap_csv(f"select objid, scan_id, frame_num, n, w3mpro, w3sgmp from {table} where {where}"):
                    d = owner.get((row["scan_id"], int(row["frame_num"])))
                    if d is None:
                        continue
                    num, des = mch_key(row["objid"])
                    o = res[d]["objs"].setdefault(num or des, [0, 0, 0, des, []])
                    o[0] += 1
                    if (row["n"] or "0").strip() not in ("", "0"):
                        o[1] += 1
                        if (row["w3sgmp"] or "").strip():
                            o[2] += 1
                            o[4].append(float(row["w3mpro"]))
            for r in res.values():
                for o in r["objs"].values():
                    o[4] = round(float(np.median(o[4])), 3) if o[4] else None
        except Exception as e:  # one batch's failure costs only its visits: asked again next time
            log(f"wise-lists: visits {k}..{k + len(batch)}: {e!r}")
            continue
        cache["visits"].update(res)
        added += len(batch)
        tmp = p.with_name(p.name + ".part")
        tmp.write_text(json.dumps(cache))
        tmp.replace(p)
        if added % (per_query * 20) == 0:
            log(f"wise-lists: {added} of {len(todo)} visits")
    log(f"wise-lists: added {added} visits; {len(cache['visits'])} in all")
    return added


def fetch_diameters(out, refresh: bool = False, log=print) -> int:
    """NEOWISE's diameters and albedos (IRSA ``neowisesbpropv2``), one query,
    in ``OUT/neowise_diameters.json``: {key: [median diameter km, median
    visible albedo, fits]}."""
    p = Path(out) / DIAM_NAME
    if p.exists() and not refresh:
        return len(json.loads(p.read_text())["objects"])
    rows = _tap_csv("select asteroid_number, prov_desig, diameter, v_albedo from neowisesbpropv2 "
                    "where diameter is not null")
    acc = {}
    for r in rows:
        num = (r["asteroid_number"] or "").strip()
        key = str(int(float(num))) if num else (r["prov_desig"] or "").strip()
        if not key:
            continue
        try:
            dm = float(r["diameter"])
        except ValueError:
            continue
        try:
            pv = float(r["v_albedo"])
        except ValueError:
            pv = float("nan")
        acc.setdefault(key, ([], []))
        acc[key][0].append(dm)
        acc[key][1].append(pv)
    objs = {k: [round(float(np.median(d)), 3), (None if np.all(np.isnan(a)) else round(float(np.nanmedian(a)), 3)),
                len(d)] for k, (d, a) in acc.items()}
    p.write_text(json.dumps({"fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"), "objects": objs}))
    log(f"wise-lists: NEOWISE diameters of {len(objs)} asteroids")
    return len(objs)


# ---------------------------------------------------------------- loading, cached by mtime

_LOCK = threading.Lock()
_FILES = {}


def _json(path: Path, default):
    """A JSON file, reread only when it changes (precovery_jpl.json is ~60 MB)."""
    try:
        m = path.stat().st_mtime
    except OSError:
        return default
    with _LOCK:
        hit = _FILES.get(path)
        if hit and hit[0] == m:
            return hit[1]
    try:
        v = json.loads(path.read_text())
    except (OSError, ValueError):
        return default
    with _LOCK:
        _FILES[path] = (m, v)
    return v


def _arcs(out) -> dict:
    from . import precovery
    return _json(Path(out) / precovery.JPL_NAME, {}).get("arcs", {})


def _precoveries(out) -> dict:
    from . import precovery
    return _json(Path(out) / precovery.NAME, {}).get("detections", {})


def _key(kid: str, name: Optional[str]) -> list:
    """Lookup keys of a catalogued asteroid: its number, then its designation."""
    from . import precovery
    keys = [str(kid)] if kid is not None else []
    if name:
        keys.append(precovery.designation(name))
        keys.append(name.strip())
    return keys


def _found(keys, table: dict):
    for k in keys:
        if k in table:
            return table[k]
    return None


# ---------------------------------------------------------------- photometry and thermal model

def absolute_mag(v, r, delta, alpha_deg, G: float = 0.15) -> Optional[float]:
    """H from a predicted V, distances (AU) and phase angle (H-G system)."""
    if None in (v, r, delta, alpha_deg) or r <= 0 or delta <= 0:
        return None
    t = math.tan(math.radians(alpha_deg) / 2)
    phi1, phi2 = math.exp(-3.33 * t ** 0.63), math.exp(-1.87 * t ** 1.22)
    return v - 5 * math.log10(r * delta) + 2.5 * math.log10((1 - G) * phi1 + G * phi2)


def d_from_h(h, albedo: float = 0.1) -> float:
    return 1329.0 / math.sqrt(albedo) * 10 ** (-h / 5)


@functools.lru_cache(maxsize=1)
def _w3_table():
    """ln of the NEATM W3 flux density (Jy) of a 1 km body 1 AU away,
    on a grid of ln T_ss x phase angle."""
    from scipy.interpolate import RegularGridInterpolator
    from . import orbit as O
    h, c, k = 6.62607015e-34, 2.99792458e8, 1.380649e-23
    nu = c / (O.W3_UM * 1e-6)
    lnT = np.linspace(math.log(60.0), math.log(900.0), 80)
    alph = np.radians(np.linspace(0.0, 150.0, 31))
    th = np.radians(np.linspace(0.75, 179.25, 120))
    ph = np.radians(np.linspace(1.5, 358.5, 120))
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    n = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1)
    dOm = np.sin(TH) * math.radians(1.5) * math.radians(3.0)
    cos_sun = np.clip(n[..., 2], 0.0, None)
    out = np.empty((len(lnT), len(alph)))
    for j, a in enumerate(alph):
        mu = np.clip(n @ np.array([math.sin(a), 0.0, math.cos(a)]), 0.0, None) * dOm
        for i, lt in enumerate(lnT):
            T = math.exp(lt) * cos_sun ** 0.25
            with np.errstate(over="ignore", divide="ignore"):
                B = np.where(T > 1, 2 * h * nu ** 3 / c ** 2 / np.expm1(np.minimum(h * nu / (k * np.maximum(T, 1)), 700)), 0)
            F = O.EMISSIVITY * (500.0 / AU_M) ** 2 * (B * mu).sum() * 1e26  # radius 500 m at 1 AU
            out[i, j] = math.log(max(F, 1e-300))
    return RegularGridInterpolator((lnT, alph), out, bounds_error=False, fill_value=None)


def eta_default(alpha_deg: float) -> float:
    return 0.79 + 0.011 * alpha_deg  # the orbit step's median beaming parameter


def diameter_km(w3_jy, r, delta, alpha_deg, eta: Optional[float] = None) -> Optional[float]:
    """NEATM diameter from the W3 flux density at distances r (Sun), delta
    (WISE) in AU and phase angle; beaming ``eta_default`` unless given."""
    from . import orbit as O
    if not w3_jy or w3_jy <= 0 or None in (r, delta, alpha_deg) or r <= 0 or delta <= 0:
        return None
    eta = eta or eta_default(alpha_deg)
    T = O.T1AU * ((1 - O.BOND_A) / (eta * O.EMISSIVITY)) ** 0.25 / math.sqrt(r)
    f1 = math.exp(float(_w3_table()([[math.log(T), math.radians(min(alpha_deg, 150.0))]])[0])) / delta ** 2
    return math.sqrt(w3_jy / f1)


def _phase(r, delta, s: float = 1.0) -> Optional[float]:
    if None in (r, delta) or r <= 0 or delta <= 0:
        return None
    c = (r * r + delta * delta - s * s) / (2 * r * delta)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# ---------------------------------------------------------------- the eight figures' data

def _rows(db, include_likely, cols="id, visit_dir, det, status, score, mag, known_name, near"):
    cond, params, vcols = P.chosen(include_likely)
    return [dict(r) for r in db.execute(f"SELECT {cols}, {vcols} FROM candidates WHERE {cond} ORDER BY id", params)]


def _precovery_ids(out, verdicts=("confirmed", "likely")) -> tuple:
    """(ids of the detections judged real that are earlier than everything
    on record, new to the MPC and verified with Horizons; of them those that
    improve the orbit) -- ``precovery.reportable``."""
    from . import precovery
    recs = _precoveries(out)
    every = {int(k) for k, r in recs.items() if precovery.reportable(r, verdicts=verdicts, all_=True)}
    adds = {int(k) for k, r in recs.items() if precovery.reportable(r, verdicts=verdicts, all_=False)}
    return every, adds


def stacking(out, db, visits: dict, include_likely=True) -> dict:
    every, _ = _precovery_ids(out)
    pts = []
    for r in _rows(db, include_likely):
        s = visits.get(r["visit_dir"], {}).get("dets", {}).get(str(r["det"]))
        if s:
            pts.append([round(r["score"], 2), s[0], s[1], s[2], int(r["status"] == "known"), int(r["id"] in every)])
    n = len(pts)
    cat = [p for p in pts if p[4]]
    new = [p for p in pts if not p[4]]
    f = lambda sel, test: (sum(1 for p in sel if test(p)), len(sel))  # noqa: E731
    return {"points": pts, "n": n, "z_single": P.Z_SINGLE, "min_frames": WISE_MIN_FRAMES,
            "never": {"all": f(pts, lambda p: p[1] < P.Z_SINGLE), "cat": f(cat, lambda p: p[1] < P.Z_SINGLE),
                      "new": f(new, lambda p: p[1] < P.Z_SINGLE)},
            "short": {"all": f(pts, lambda p: p[2] < WISE_MIN_FRAMES), "cat": f(cat, lambda p: p[2] < WISE_MIN_FRAMES),
                      "new": f(new, lambda p: p[2] < WISE_MIN_FRAMES)},
            "which": P.which(include_likely)}


GROUPS = (("inner main belt", ("Hungaria", "MB inner")), ("middle main belt", ("MB middle",)),
          ("outer main belt", ("MB outer",)), ("Cybele, Hilda", ("Cybele", "Hilda")),
          ("Jupiter Trojans", ("Trojan",)))  # apart: ~1.5 AU farther (colder) than Cybele/Hilda, so mixing them
# makes a false bump in the found fraction by H where the catalogued Trojans run out (H ~ 15)
V_EDGES = tuple(np.arange(16.0, 23.51, 0.5).round(1))
H_EDGES = tuple(np.arange(10.0, 18.51, 0.5).round(1))


def _crossed_rows(visits: dict, min_frames: int = P.MIN_FRAMES) -> list:
    rows = []
    for d, v in visits.items():
        kin = v.get("kin") or {}
        for c in v["crossed"]:
            if c[3] < min_frames:
                continue
            k = kin.get(c[0]) or [None] * 5
            rows.append({"visit": d, "id": c[0], "name": k[0], "class": c[1], "frames": c[3], "snr": c[4],
                         "found": bool(c[5]), "v": k[1], "delta": k[2], "r": k[3], "alpha": k[4],
                         "H": absolute_mag(k[1], k[3], k[2], k[4])})
    return rows


def _half(bins) -> Optional[float]:
    """Where a falling fraction-found curve first drops through 50%."""
    pts = [(b["x"], b["frac"]) for b in bins if b["frac"] is not None and b["n"] >= 10]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 >= 0.5 > y1:
            return round(x0 + (x1 - x0) * (y0 - 0.5) / (y0 - y1), 2)
    return None


def recovery(visits: dict) -> dict:
    rows = _crossed_rows(visits)
    out = {"n": len(rows), "found": sum(r["found"] for r in rows), "groups": []}
    for name, classes in GROUPS:
        sel = [r for r in rows if r["class"] in classes]
        by_v = P._binned(sel, "v", V_EDGES[1:-1])
        by_h = P._binned(sel, "H", H_EDGES[1:-1])
        out["groups"].append({"name": name, "n": len(sel), "found": sum(r["found"] for r in sel),
                              "by_v": by_v, "by_h": by_h, "v50": _half(by_v), "h50": _half(by_h)})
    allb = P._binned(rows, "v", V_EDGES[1:-1])
    out["by_v"], out["v50"] = allb, _half(allb)
    return out


def wise_catalog(out, visits: dict) -> dict:
    """The catalogued asteroids on at least ``WISE_MIN_FRAMES`` frames of a
    visit with WISE's association list: found here, and on enough frames of
    WISE's single-exposure catalogue for its moving-object pipeline."""
    assoc = _json(Path(out) / ASSOC_NAME, {}).get("visits", {})
    rows = [r for r in _crossed_rows(visits, WISE_MIN_FRAMES) if r["visit"] in assoc]
    for r in rows:
        o = _found(_key(r["id"], r["name"]), assoc[r["visit"]]["objs"])
        r["listed"] = o is not None
        r["wise"] = bool(o and o[1] >= WISE_MIN_FRAMES)
        r["wise_frames"] = o[1] if o else 0
    listed = [r for r in rows if r["listed"]]

    def binned(sel, value, edges):
        out = []
        for lo, hi in zip((-math.inf,) + tuple(edges), tuple(edges) + (math.inf,)):
            b = [r for r in sel if r[value] is not None and lo <= r[value] < hi]
            if len(b) < 5:
                continue
            xs = sorted(r[value] for r in b)
            us, wi = P._wilson(sum(r["found"] for r in b), len(b)), P._wilson(sum(r["wise"] for r in b), len(b))
            out.append({"x": xs[len(xs) // 2], "lo": None if lo == -math.inf else lo, "hi": None if hi == math.inf else hi,
                        "n": len(b), "us": us, "wise": wi})
        return out
    for r in listed:
        if r["snr"] is not None and r["snr"] < P.SNR_EDGES[0]:
            r["snr"] = P.SNR_EDGES[0] * 0.75
    both = sum(r["found"] and r["wise"] for r in listed)
    us_only = sum(r["found"] and not r["wise"] for r in listed)
    wise_only = sum(r["wise"] and not r["found"] for r in listed)
    unl = [r for r in rows if not r["listed"]]
    return {"visits": len(assoc), "visits_searched": len(visits), "n": len(listed), "both": both, "us_only": us_only,
            "wise_only": wise_only, "neither": len(listed) - both - us_only - wise_only,
            "found": sum(r["found"] for r in listed), "wise": sum(r["wise"] for r in listed),
            "unlisted": len(unl), "unlisted_found": sum(r["found"] for r in unl),
            "by_snr": binned(listed, "snr", P.SNR_EDGES), "by_v": binned(listed, "v", V_EDGES[1:-1]),
            "min_frames": WISE_MIN_FRAMES}


CC_POOR = 5


def orbit_gain(out, db, include_likely=True) -> dict:
    from . import precovery
    arcs, recs = _arcs(out), _precoveries(out)
    every, adds = _precovery_ids(out)
    objs = {}
    for r in _rows(db, include_likely, "id, visit_dir, det, status, score, t_ref, known_name, near"):
        if r["status"] == "known" and r["known_name"]:
            name = r["known_name"]
        elif r["status"] == "near-known" and r["near"]:
            name = precovery.near_name(r["near"])
        else:
            continue
        des = precovery.designation(name)
        o = objs.setdefault(des, {"name": name, "t": r["t_ref"], "ids": []})
        o["t"] = min(o["t"], r["t_ref"])
        o["ids"].append(r["id"])
    cc = {str(k): 0 for k in range(10)}
    good_old = 0
    ext = []
    for des, o in objs.items():
        a = arcs.get(des)
        if a is None:
            good_old += 1  # not in JPL's list: first seen before WISE and condition code <= 2
            continue
        if isinstance(a["cc"], int):
            cc[str(a["cc"])] += 1
        try:
            first, last = precovery._mjd(a["first"]), precovery._mjd(a["last"])
        except (TypeError, ValueError):
            continue
        if o["t"] < first - 1:
            rec = next((recs[str(i)] for i in o["ids"] if str(i) in recs), None)
            hz = (rec or {}).get("horizons") or {}
            ext.append({"name": o["name"], "cc": a["cc"], "arc_y": round((last - first) / 365.25, 3),
                        "new_y": round((last - o["t"]) / 365.25, 3), "earlier_y": round((first - o["t"]) / 365.25, 3),
                        "sigma3": hz.get("sigma3_arcsec"), "ident": (rec or {}).get("ident"),
                        "verified": any(i in every for i in o["ids"]), "adds": any(i in adds for i in o["ids"])})
    ext.sort(key=lambda e: -e["new_y"] / max(e["arc_y"], 0.01))
    poor = sum(v for k, v in cc.items() if int(k) >= CC_POOR)
    return {"objects": len(objs), "cc": cc, "good_old": good_old, "poor": poor, "cc_poor": CC_POOR,
            "extended": ext, "n_ext": len(ext), "n_verified": sum(e["verified"] for e in ext),
            "n_adds": sum(e["adds"] for e in ext),
            "median_gain": float(np.median([e["new_y"] / max(e["arc_y"], 0.01) for e in ext])) if ext else None,
            "which": P.which(include_likely)}


def w3_offset(out, db, visits: dict, by_det: Optional[dict] = None) -> tuple:
    """(median of this search's W3 magnitude minus WISE's profile-fit one,
    for the same catalogued asteroids on the same frames; how many), from
    WISE's association list, every catalogued detection not discarded."""
    assoc = _json(Path(out) / ASSOC_NAME, {}).get("visits", {})
    by_det = by_det if by_det is not None else _by_det(visits)
    diffs = []
    for r in db.execute("SELECT visit_dir, det, mag FROM candidates WHERE status='known' AND mag IS NOT NULL "
                        "AND COALESCE(verdict, '') != 'rejected'"):
        a = assoc.get(r["visit_dir"])
        kid = by_det.get((r["visit_dir"], r["det"]))
        if not a or kid is None:
            continue
        k = (visits[r["visit_dir"]].get("kin") or {}).get(kid) or [None]
        o = _found(_key(kid, k[0]), a["objs"])
        if o and len(o) > 4 and o[4] is not None and o[2] >= 3:
            diffs.append(r["mag"] - o[4])
    return (float(np.median(diffs)) if len(diffs) >= 20 else None), len(diffs)


def _by_det(visits: dict) -> dict:
    """(visit, detection index) -> the catalogued asteroid it was matched to."""
    out = {}
    for d, v in visits.items():
        for c in v["crossed"]:
            if c[5] and c[6] >= 0:
                out[(d, c[6])] = c[0]
    return out


def sizes(out, db, visits: dict, include_likely=True) -> dict:
    """NEATM diameters from the W3 flux, the magnitudes first put on WISE's
    catalogue scale (``w3_offset``: this search's photometry reads fainter)."""
    from . import orbit as O
    diam = _json(Path(out) / DIAM_NAME, {}).get("objects", {})
    by_det = _by_det(visits)
    off, n_off = w3_offset(out, db, visits, by_det)
    cat, new = [], []
    for r in _rows(db, include_likely):
        if r["mag"] is None:
            continue
        f = O.to_jy(r["mag"] - (off or 0.0), "3")
        v = visits.get(r["visit_dir"], {})
        if r["status"] == "known":
            kid = by_det.get((r["visit_dir"], r["det"]))
            k = (v.get("kin") or {}).get(kid) if kid else None
            if not k:
                continue
            D = diameter_km(f, k[3], k[2], k[4])
            if D is None:
                continue
            nw = _found(_key(kid, k[0]), diam)
            cat.append([round(D, 3), k[3], nw[0] if nw else None, nw[1] if nw else None, r["id"]])
        else:
            o = (v.get("orbits") or {}).get(str(r["det"]))
            if not o or not o.get("v"):
                continue
            use, _ = P._pick_variant(o["v"])
            sm = o["v"].get(use) or {}
            if "rho" not in sm or "r_helio" not in sm:
                continue
            Ds = []
            for q in (1, 2, 3):  # p16, p50, p84 of distance: nearer is smaller
                rr, dd = sm["r_helio"][q], sm["rho"][q]
                Ds.append(diameter_km(f, rr, dd, _phase(rr, dd)))
            if None in Ds:
                continue
            # the range: the smallest and largest of the three (the phase angle changes with the distance too,
            # so the diameter at the 16th percentile of distance is not always the smaller one)
            new.append([round(Ds[1], 3), round(min(Ds), 3), round(max(Ds), 3), sm["r_helio"][2], sm["r_helio"][1],
                        sm["r_helio"][3], r["id"], use])
    both = [(c[0], c[2]) for c in cat if c[2]]
    ratio = np.array([a / b for a, b in both]) if both else np.array([])
    return {"catalogued": cat, "new": new, "n_neowise": len(both), "w3_offset": off, "n_offset": n_off,
            "ratio_median": float(np.median(ratio)) if both else None,
            "ratio_scatter": float(np.median(np.abs(np.log10(ratio) - np.median(np.log10(ratio))))) * 1.4826 if both else None,
            "diameters_listed": len(diam), "which": P.which(include_likely)}


def funnel(out, db, visits: dict) -> dict:
    st = {k: 0 for k in ("frames", "stack", "seeds", "refined", "detected")}
    for v in visits.values():
        for k in st:
            st[k] += (v.get("stats") or {}).get(k) or 0
    q = lambda s, *a: db.execute(s, a).fetchone()[0]  # noqa: E731
    every, adds = _precovery_ids(out)
    real = "verdict IN ('confirmed','likely')"
    stages = [
        ("W3 frames searched", st["frames"], "search"),
        ("trial tracks (linked detections and stack peaks)", st["seeds"], "search"),
        ("tracks refined", st["refined"], "search"),
        ("detections", q("SELECT COUNT(*) FROM candidates"), "search"),
        ("catalogued", q("SELECT COUNT(*) FROM candidates WHERE status='known'"), "cat"),
        ("not catalogued", q("SELECT COUNT(*) FROM candidates WHERE status!='known'"), "new"),
        ("catalogued, reviewed", q("SELECT COUNT(*) FROM candidates WHERE status='known' AND verdict IS NOT NULL"), "cat"),
        ("not catalogued, reviewed", q("SELECT COUNT(*) FROM candidates WHERE status!='known' AND verdict IS NOT NULL"), "new"),
        ("catalogued, judged real", q(f"SELECT COUNT(*) FROM candidates WHERE status='known' AND {real}"), "cat"),
        ("not catalogued, judged real", q(f"SELECT COUNT(*) FROM candidates WHERE status!='known' AND {real}"), "new"),
        ("precoveries: before every observation on record", len(every), "pre"),
        ("of them improving the orbit", len(adds), "pre"),
    ]
    return {"visits": len(visits), "stages": [{"label": a, "n": int(b), "kind": c} for a, b, c in stages]}


B_EDGES = (0, 5, 10, 20, 30, 45, 60, 90)
REAL_SCALE_LAT = 10  # deg: beyond it, the uncatalogued judged real are scaled from the catalogued


def yield_(out, db) -> dict:
    every, adds = _precovery_ids(out)
    vis = [dict(r) for r in db.execute(
        "SELECT v.dir, v.field_id, f.elat, v.searched_at FROM visits v JOIN fields f ON f.id=v.field_id "
        "WHERE v.status='done' ORDER BY COALESCE(v.searched_at, 0), v.dir")]
    per = {}
    for r in db.execute("SELECT id, visit_dir, status, verdict FROM candidates"):
        p = per.setdefault(r["visit_dir"], [0, 0, 0, 0, 0])
        if r["verdict"] == "rejected":
            continue
        if r["status"] == "known":
            p[0] += 1
        else:
            p[1] += 1
            p[2] += r["verdict"] in ("confirmed", "likely")
            p[4] += r["verdict"] is None
        p[3] += r["id"] in every
    rev = db.execute("SELECT SUM(verdict IN ('confirmed','likely')), SUM(verdict IS NOT NULL) FROM candidates "
                     "WHERE status!='known'").fetchone()
    real_frac = (rev[0] or 0) / rev[1] if rev[1] else None
    cum, acc = [], [0, 0, 0, 0, 0]
    step = max(1, len(vis) // 400)
    for k, v in enumerate(vis, 1):
        p = per.get(v["dir"], [0] * 5)
        acc = [a + b for a, b in zip(acc, p)]
        if k % step == 0 or k == len(vis):
            cum.append([k] + acc)
    fields_all = {}
    for (b,) in db.execute("SELECT elat FROM fields"):
        fields_all.setdefault(_bbin(b), 0)
        fields_all[_bbin(b)] += 1
    searched = {}
    for v in vis:
        s = searched.setdefault(_bbin(v["elat"]), {"fields": set(), "visits": 0, "new": 0, "real": 0.0, "pre": 0, "cat": 0})
        p = per.get(v["dir"], [0] * 5)
        s["fields"].add(v["field_id"])
        s["visits"] += 1
        s["cat"] += p[0]
        s["new"] += p[1]
        s["real"] += p[2] + (p[4] * real_frac if real_frac is not None else 0)
        s["pre"] += p[3]
    bins = []
    for lo, hi in zip(B_EDGES[:-1], B_EDGES[1:]):
        s = searched.get(lo)
        nf = fields_all.get(lo, 0)
        if not s:
            bins.append({"lo": lo, "hi": hi, "fields_all": nf, "fields": 0})
            continue
        f = len(s["fields"])
        b = {"lo": lo, "hi": hi, "fields_all": nf, "fields": f, "visits": s["visits"]}
        for k in ("cat", "new", "real", "pre"):
            rate = s[k] / f
            b[k + "_per_field"] = rate
            b[k + "_projected"] = rate * nf
            b[k + "_projected_err"] = math.sqrt(max(s[k], 1)) / f * nf
        bins.append(b)
    # Off the ecliptic the catalogued fall ~10^4-fold but the uncatalogued judged
    # real hardly at all: there they are mostly false positives that got through.
    # So beyond REAL_SCALE_LAT the real ones are scaled from the catalogued, at the
    # ratio measured near the ecliptic; the raw count stays as an upper limit.
    near = [searched[b["lo"]] for b in bins if b["fields"] and b["hi"] <= REAL_SCALE_LAT]
    n_real, n_cat = sum(x["real"] for x in near), sum(x["cat"] for x in near)
    ratio = n_real / n_cat if n_cat else None
    ratio_err = math.sqrt(max(n_real, 1)) / n_cat if n_cat else None
    for b in bins:
        if not b["fields"]:
            continue
        if b["hi"] <= REAL_SCALE_LAT or ratio is None:
            b["real_scaled_projected"], b["real_scaled_projected_err"] = b["real_projected"], b["real_projected_err"]
        else:
            b["real_scaled_projected"] = b["cat_projected"] * ratio
            b["real_scaled_projected_err"] = math.hypot(b["cat_projected_err"] * ratio, b["cat_projected"] * ratio_err)
    total = lambda k: sum(b.get(k + "_projected", 0) for b in bins)  # noqa: E731
    err = lambda k: math.sqrt(sum(b.get(k + "_projected_err", 0) ** 2 for b in bins))  # noqa: E731
    unsampled = sum(b["fields_all"] for b in bins if not b["fields"])
    keys = ("cat", "new", "real", "real_scaled", "pre")
    inner = lambda k: sum(b.get(k + "_projected", 0) for b in bins if b["hi"] <= REAL_SCALE_LAT)  # noqa: E731
    return {"cum": cum, "visits": len(vis), "real_frac": real_frac, "bins": bins,
            "fields_searched": sum(b["fields"] for b in bins), "fields_all": sum(b["fields_all"] for b in bins),
            "unsampled_fields": unsampled, "real_ratio": ratio, "real_ratio_err": ratio_err,
            "scale_lat": REAL_SCALE_LAT, "real_inner": round(inner("real")),
            "projected": {k: round(total(k)) for k in keys},
            "projected_err": {k: round(err(k)) for k in keys}}


def _bbin(elat) -> int:
    b = abs(elat or 0.0)
    for lo, hi in zip(B_EDGES[:-1], B_EDGES[1:]):
        if b < hi:
            return lo
    return B_EDGES[-2]


REVIEW_EDGES = (9, 10, 11, 12, 14, 17, 20, 30)
REVIEW_MIN = 8  # fewer cards in a score bin: not drawn


def review(out, db) -> dict:
    """The blind review on its test cards, by track score: catalogued
    asteroids called real, decoys discarded; and the share of the cards not
    catalogued called real."""
    p = Path(out) / "game" / "game.sqlite"
    if not p.exists():
        return {"n": 0, "bins": []}
    g = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        ev = g.execute("SELECT cid, verdict, kind, correct FROM events").fetchall()
        dsrc = dict(g.execute("SELECT id, src FROM decoys").fetchall())
    finally:
        g.close()
    score = dict(db.execute("SELECT id, score FROM candidates").fetchall())
    rows = []
    for cid, verdict, kind, correct in ev:
        s = score.get(dsrc.get(-cid)) if cid < 0 else score.get(cid)
        if s is None:
            continue
        if kind == "decoy":
            rows.append(("decoy", s, bool(correct)))
        elif kind == "known":
            rows.append(("known", s, bool(correct)))
        else:
            rows.append(("new", s, verdict in ("confirmed", "likely")))
    bins = []
    for lo, hi in zip((-math.inf,) + REVIEW_EDGES, REVIEW_EDGES + (math.inf,)):
        b = {"lo": None if lo == -math.inf else lo, "hi": None if hi == math.inf else hi}
        for k in ("known", "decoy", "new"):
            sel = [ok for kind, s, ok in rows if kind == k and lo <= s < hi]
            b[k] = [sum(sel), len(sel), *P._wilson(sum(sel), len(sel))[1:]] if sel else [0, 0, None, None]
        bins.append(b)
    tot = {k: [sum(ok for kind, _, ok in rows if kind == k), sum(1 for kind, _, _ in rows if kind == k)]
           for k in ("known", "decoy", "new")}
    return {"n": len(rows), "bins": bins, "total": tot}


def data(out, db, visits: dict, include_likely=True) -> dict:
    return {"stacking": stacking(out, db, visits, include_likely), "recovery": recovery(visits),
            "wise_catalog": wise_catalog(out, visits), "orbit_gain": orbit_gain(out, db, include_likely),
            "sizes": sizes(out, db, visits, include_likely), "funnel": funnel(out, db, visits),
            "yield": yield_(out, db), "review": review(out, db), "purity": purity(out, db)}


def purity(out, db) -> dict:
    """``purity.load``: cached, refitted now and then (it takes a minute or two)."""
    from . import purity as PU
    try:
        return PU.load(out, db)
    except Exception as e:  # doesn't lose the other figures
        print(f"purity: {type(e).__name__}: {e}")
        return {"n": 0}


# ---------------------------------------------------------------- one sentence each

def _pc(k, n) -> str:
    if not n:
        return "n/a"
    p = 100 * k / n
    return f"{p:.1f}%" if 99 < p < 100 or 0 < p < 1 else f"{p:.0f}%"


def headlines(d: dict) -> dict:
    h = {}
    s = d["stacking"]
    if s["n"]:
        h["stacking"] = (f"{_pc(*s['never']['all'])} of the {s['n']} {s['which']} detections never reach "
                         f"{s['z_single']:g}σ on any single frame ({_pc(*s['never']['new'])} of those not catalogued), "
                         f"and {_pc(*s['short']['all'])} reach it on fewer than {s['min_frames']} frames: "
                         f"only stacking finds them.")
    r = d["recovery"]
    if r["n"]:
        bits = [f"{g['name']} at H≈{g['h50']:.1f}" for g in r["groups"] if g.get("h50")]
        h["recovery"] = (f"Of the {r['n']} catalogued asteroids that crossed a searched field, {_pc(r['found'], r['n'])} "
                         f"were found; half are found down to V≈{r['v50']:.1f}" if r.get("v50") else
                         f"Of the {r['n']} catalogued asteroids that crossed a searched field, {_pc(r['found'], r['n'])} "
                         f"were found") + ("; " + ", ".join(bits) if bits else "") + "."
    w = d["wise_catalog"]
    if w["n"]:
        h["wise_catalog"] = (f"Of {w['n']} catalogued asteroids on at least {w['min_frames']} frames ({w['visits']} of "
                             f"{w['visits_searched']} visits checked so far), this search found {_pc(w['found'], w['n'])} and WISE's "
                             f"single-exposure catalogue had {w['min_frames']}+ detections of {_pc(w['wise'], w['n'])}; "
                             f"{w['us_only']} were found only here, {w['wise_only']} only by WISE's catalogue."
                             + (f" Another {w['unlisted_found']} found here weren't known when WISE's list was made."
                                if w["unlisted_found"] else ""))
    o = d["orbit_gain"]
    if o["objects"]:
        h["orbit_gain"] = (f"{o['objects']} catalogued asteroids found ({o['which']}); {o['poor']} have poor orbits "
                           f"(condition code {o['cc_poor']}+). {o['n_ext']} were found before their first observation "
                           f"on record" + (f", lengthening the arc by a median factor of {o['median_gain']:.1f}"
                                           if o["median_gain"] else "")
                           + f"; {o['n_verified']} verified with Horizons, {o['n_adds']} improving the orbit.")
    z = d["sizes"]
    if z["catalogued"] or z["new"]:
        h["sizes"] = ((f"This search's W3 magnitudes read {z['w3_offset']:.2f} mag fainter than WISE's catalogue for the "
                       f"same {z['n_offset']} asteroids, so they are put on its scale first. " if z.get("w3_offset") else
                       "Not yet calibrated against WISE's catalogue (its W3 magnitudes not fetched yet). ")
                      + f"W3 sizes of {len(z['catalogued'])} catalogued asteroids"
                      + (f" agree with NEOWISE's {z['n_neowise']} to a median ratio of {z['ratio_median']:.2f} "
                         f"(scatter {100 * (10 ** z['ratio_scatter'] - 1):.0f}%)" if z["ratio_median"] else "")
                      + (f"; the {len(z['new'])} not catalogued have a median diameter of "
                         f"{np.median([n[0] for n in z['new']]):.1f} km" if z["new"] else "") + ".")
    f = d["funnel"]
    st = {s["label"]: s["n"] for s in f["stages"]}
    h["funnel"] = (f"{st['W3 frames searched']:,} frames in {f['visits']:,} visits gave {st['trial tracks (linked detections and stack peaks)']:,} "
                   f"trial tracks and {st['detections']:,} detections; of the {st['not catalogued']:,} not catalogued, "
                   f"{st['not catalogued, reviewed']:,} reviewed and {st['not catalogued, judged real']:,} judged real; "
                   f"{st['precoveries: before every observation on record']} precoveries.")
    y = d["yield"]
    if y["visits"]:
        pr, pe = y["projected"], y["projected_err"]
        h["yield"] = (f"If the rest of the 2010 sky yields like the {y['fields_searched']:,} fields searched so far "
                      f"(of {y['fields_all']:,}) at the same ecliptic latitude: about {pr['real_scaled']:,} ± "
                      f"{pe['real_scaled']:,} uncatalogued asteroids in all ({y['real_inner']:,} within "
                      f"{y['scale_lat']}° of the ecliptic, as judged real; beyond it, the catalogued count times the "
                      f"ratio found within it, {100 * y['real_ratio']:.1f}%), and {pr['pre']:,} ± {pe['pre']:,} "
                      f"precoveries. Counting every detection judged real beyond {y['scale_lat']}° would give "
                      f"{pr['real']:,}, an upper limit: there the catalogued fall steeply with latitude but the "
                      f"uncatalogued judged real hardly at all, so most of those are likely false positives."
                      if y.get("real_ratio") else
                      f"If the rest of the 2010 sky yields like the {y['fields_searched']:,} fields searched so far "
                      f"(of {y['fields_all']:,}): about {pr['real']:,} ± {pe['real']:,} uncatalogued detections judged "
                      f"real and {pr['pre']:,} ± {pe['pre']:,} precoveries in all.")
    v = d["review"]
    if v["n"]:
        t = v["total"]
        h["review"] = (f"Blind, reviewers called {_pc(*t['known'])} of {t['known'][1]} catalogued test cards real and "
                       f"discarded {_pc(*t['decoy'])} of {t['decoy'][1]} decoys; of the cards not catalogued, "
                       f"{_pc(*t['new'])} were called real.")
    if (d.get("purity") or {}).get("n"):
        from . import purity as PU
        h["purity"] = PU.headline(d["purity"])
    return h


# ---------------------------------------------------------------- figures (drawn at print size: 7 in wide)

W = 7.0


def _fig(h=3.0, ncols=2, **kw):
    plt = P._plt()
    fig, axes = plt.subplots(1, ncols, figsize=(W, h), dpi=200, **kw)
    return plt, fig, (axes if ncols > 1 else [axes])


def _st(ax, fs=8):
    P._style(ax)
    ax.tick_params(labelsize=fs)
    ax.xaxis.label.set_size(fs + 1)
    ax.yaxis.label.set_size(fs + 1)


def _done(plt, fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def _legend(ax, *a, **kw):
    """A legend, if anything is labelled (``a``: handles and labels from elsewhere)."""
    if (a[0] if a else ax.get_legend_handles_labels()[0]):
        ax.legend(*a, **kw)


def _log(ax, axis: str, values) -> None:
    """Log scale on ``axis`` ("x"/"y") when there is something positive to show."""
    v = np.asarray(values, float).ravel()
    if v.size and np.any(np.isfinite(v) & (v > 0)):
        (ax.set_xscale if axis == "x" else ax.set_yscale)("log")


def _pos(v):
    """Zeros and negatives as NaN (not drawn on a log axis)."""
    v = np.asarray(v, float)
    return np.where(v > 0, v, np.nan)


def _letter(ax, s):
    ax.text(-0.02, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right", color=P.INK)


def plot_stacking(s: dict, path) -> Path:
    plt, fig, (a1, a2) = _fig(3.2)
    pts = np.array(s["points"], float) if s["points"] else np.zeros((0, 6))
    pts = pts[(pts[:, 0] > 0) & (pts[:, 1] > 0)] if len(pts) else pts
    for flag, col, lab, zo in ((1, CAT, "catalogued", 2), (0, NEW, "not catalogued", 3)):
        sel = pts[pts[:, 4] == flag] if len(pts) else pts
        a1.scatter(sel[:, 0], sel[:, 1], s=4 if flag else 9, color=col, alpha=0.35 if flag else 0.85, lw=0,
                   label=f"{lab} ({len(sel)})", zorder=zo, rasterized=True)
    pre = pts[pts[:, 5] == 1] if len(pts) else pts
    if len(pre):
        a1.scatter(pre[:, 0], pre[:, 1], s=26, facecolors="none", edgecolors=P.INK, lw=0.9, zorder=4,
                   label=f"precovery ({len(pre)})")
    a1.axhline(s["z_single"], color=P.INK, ls="--", lw=0.9)
    a1.text(0.99, s["z_single"], f" {s['z_single']:g}σ on one frame", transform=a1.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=7, color=P.INK)
    _log(a1, "x", pts[:, 0])
    _log(a1, "y", pts[:, 1])
    a1.set_xlabel("stacked signal (track score, σ)")
    a1.set_ylabel("best single frame (σ)")
    _legend(a1, fontsize=7, frameon=False, loc="upper left", markerscale=1.5)
    _st(a1)
    _letter(a1, "a")
    if len(pts):
        top = int(min(pts[:, 2].max(), 20))
        edges = np.arange(-0.5, top + 1.5)
        for flag, col, lab in ((1, CAT, "catalogued"), (0, NEW, "not catalogued")):
            sel = np.minimum(pts[pts[:, 4] == flag][:, 2], top)
            if len(sel):
                a2.hist(sel, edges, density=True, histtype="step", lw=1.6, color=col, label=lab)
        a2.axvspan(-0.5, s["min_frames"] - 0.5, color=GREY, alpha=0.18, lw=0)
        a2.set_ylim(0, a2.get_ylim()[1] * 1.15)
        a2.text((s["min_frames"] - 1) / 2, 0.985, f"fewer than {s['min_frames']}", transform=a2.get_xaxis_transform(),
                ha="center", va="top", fontsize=7, color=P.MUTE)
    a2.set_xlabel(f"frames on which the track is {s['z_single']:g}σ or more")
    a2.set_ylabel("fraction of detections")
    _legend(a2, fontsize=7, frameon=False, loc="upper right")
    _st(a2)
    _letter(a2, "b")
    return _done(plt, fig, path)


GROUP_COLORS = ("#2a78d6", "#1baf7a", "#eb6834", "#8a5cc2", "#4a5560")
GROUP_STYLES = ("-", "-", "-", "-", "--")  # the Trojans dashed: not by colour alone


def _frac_line(ax, bins, color, label, ls="-", key=None):
    sel = [b for b in bins if b["n"] >= 10]
    if not sel:
        return
    x = [b["x"] for b in sel]
    if key:
        y = [b[key][0] for b in sel]
        lo = [b[key][0] - b[key][1] for b in sel]
        hi = [b[key][2] - b[key][0] for b in sel]
    else:
        y = [b["frac"] for b in sel]
        lo = [b["frac"] - b["lo68"] for b in sel]
        hi = [b["hi68"] - b["frac"] for b in sel]
    ax.errorbar(x, y, yerr=[lo, hi], color=color, ls=ls, lw=1.4, marker="o", ms=3, capsize=0, label=label)


def plot_recovery(r: dict, path) -> Path:
    plt, fig, (a1, a2) = _fig(3.1, sharey=True)
    for g, col, ls in zip(r["groups"], GROUP_COLORS, GROUP_STYLES):
        _frac_line(a1, g["by_v"], col, f"{g['name']} ({g['n']})", ls=ls)
        _frac_line(a2, g["by_h"], col, g["name"], ls=ls)
    for ax in (a1, a2):
        ax.axhline(0.5, color=GREY, lw=0.8, ls=":")
        ax.set_ylim(0, 1.02)
        _st(ax)
    a1.set_xlabel("predicted V magnitude (fainter →)")
    a1.set_ylabel("fraction found")
    a2.set_xlabel("absolute magnitude H (smaller →)")
    sec = a2.secondary_xaxis("top", functions=(lambda h: d_from_h_arr(h), lambda d: h_from_d_arr(d)))
    sec.set_xlabel("diameter at albedo 0.1 (km)", fontsize=8)
    sec.tick_params(labelsize=7, colors=P.MUTE)
    _legend(a1, fontsize=7, frameon=False, loc="lower left")
    _letter(a1, "a")
    _letter(a2, "b")
    return _done(plt, fig, path)


def d_from_h_arr(h):
    return 1329.0 / math.sqrt(0.1) * 10 ** (-np.asarray(h, float) / 5)


def h_from_d_arr(d):
    d = np.maximum(np.asarray(d, float), 1e-6)
    return -5 * np.log10(d * math.sqrt(0.1) / 1329.0)


def plot_wise_catalog(w: dict, path) -> Path:
    plt, fig, (a1, a2) = _fig(3.1, sharey=True)
    if not w["n"]:
        for ax in (a1, a2):
            ax.text(0.5, 0.5, "WISE's association list not fetched yet", ha="center", transform=ax.transAxes,
                    fontsize=8, color=P.MUTE)
            _st(ax)
        return _done(plt, fig, path)
    for ax, key, xl in ((a1, "by_snr", "signal on the predicted track (σ)"), (a2, "by_v", "predicted V magnitude (fainter →)")):
        _frac_line(ax, w[key], CAT, "this search", key="us")
        _frac_line(ax, w[key], AQUA, f"WISE single-exposure catalogue ({w['min_frames']}+ frames)", ls="--", key="wise")
        ax.set_xlabel(xl)
        ax.set_ylim(0, 1.02)
        _st(ax)
    _log(a1, "x", [b["x"] for b in w["by_snr"]])
    a1.set_ylabel("fraction found")
    _legend(a2, *a1.get_legend_handles_labels(), fontsize=7, frameon=False, loc="upper right")
    _letter(a1, "a")
    _letter(a2, "b")
    return _done(plt, fig, path)


CC_COLORS = {k: c for k, c in zip(range(10), ("#1d5fa8", "#2a78d6", "#5a98e0", "#8fb8ea", "#c8c6bd",
                                               "#f2b38a", "#eb8a50", "#eb6834", "#c94f1f", "#9c3a12"))}


def plot_orbit_gain(o: dict, path) -> Path:
    plt, fig, (a1, a2) = _fig(3.2, gridspec_kw={"width_ratios": [1, 1.25]})
    labels = ["pre-\n2010,\n0–2"] + [str(k) for k in range(10)]
    vals = [o["good_old"]] + [o["cc"][str(k)] for k in range(10)]
    cols = [GREY] + [CC_COLORS[k] for k in range(10)]
    xs = np.arange(len(vals))
    a1.bar(xs, vals, color=cols, width=0.8)
    _log(a1, "y", vals)
    a1.set_xticks(xs)
    a1.set_xticklabels(labels, fontsize=7)
    a1.set_xlabel("JPL condition code (0 best, 9 worst)")
    a1.set_ylabel("asteroids found")
    for x, v in zip(xs, vals):
        if v:
            a1.annotate(str(v), (x, v), textcoords="offset points", xytext=(0, 1.5), ha="center", fontsize=6, color=P.MUTE)
    _st(a1)
    _letter(a1, "a")
    e = o["extended"]
    if e:
        x = np.array([max(v["arc_y"], 0.01) for v in e])
        y = np.array([v["new_y"] / max(v["arc_y"], 0.01) for v in e])
        c = [CC_COLORS.get(v["cc"], GREY) if isinstance(v["cc"], int) else GREY for v in e]
        a2.scatter(x, y, s=12, c=c, lw=0, zorder=2)
        ver = np.array([v["verified"] for v in e])
        add = np.array([v["adds"] for v in e])
        if ver.any():
            a2.scatter(x[ver], y[ver], s=34, facecolors="none", edgecolors=P.INK, lw=0.8, zorder=3,
                       label=f"verified with Horizons ({int(ver.sum())})")
        if add.any():
            a2.scatter(x[add], y[add], s=60, marker="*", color=P.INK, lw=0, zorder=4,
                       label=f"improves the orbit ({int(add.sum())})")
        _log(a2, "x", x)
        _log(a2, "y", y)
        a2.axhline(1, color=GREY, lw=0.8)
        _legend(a2, fontsize=7, frameon=False, loc="upper right")
    a2.set_xlabel("observed arc on record (years)")
    a2.set_ylabel("arc with this detection / arc on record")
    _st(a2)
    _letter(a2, "b")
    return _done(plt, fig, path)


def plot_sizes(z: dict, path) -> Path:
    plt, fig, (a1, a2) = _fig(3.2)
    both = [(c[2], c[0]) for c in z["catalogued"] if c[2]]
    if both:
        nw, us = np.array(both).T
        a1.scatter(nw, us, s=4, color=CAT, alpha=0.4, lw=0, rasterized=True)
        lo, hi = max(0.3, min(nw.min(), us.min())), max(nw.max(), us.max())
        a1.plot([lo, hi], [lo, hi], color=P.INK, lw=0.9, ls="--")
        _log(a1, "x", nw)
        _log(a1, "y", us)
    else:
        a1.text(0.5, 0.5, "NEOWISE diameters not fetched yet", ha="center", transform=a1.transAxes, fontsize=8, color=P.MUTE)
    a1.set_xlabel("NEOWISE diameter (km)")
    a1.set_ylabel("diameter from this W3 flux (km)")
    _st(a1)
    _letter(a1, "a")
    if z["catalogued"]:
        cat = np.array([(c[1], c[0]) for c in z["catalogued"] if c[1]])
        a2.scatter(cat[:, 0], cat[:, 1], s=3, color=GREY, alpha=0.35, lw=0, rasterized=True,
                   label=f"catalogued ({len(cat)})")
    if z["new"]:
        n = np.array([x[:6] for x in z["new"]], float)
        a2.errorbar(n[:, 3], n[:, 0], xerr=[n[:, 3] - n[:, 4], n[:, 5] - n[:, 3]], yerr=[n[:, 0] - n[:, 1], n[:, 2] - n[:, 0]],
                    fmt="o", ms=3, color=NEW, ecolor=NEW, elinewidth=0.6, alpha=0.85, label=f"not catalogued ({len(n)})")
    _log(a2, "y", [c[0] for c in z["catalogued"]] + [x[0] for x in z["new"]])
    a2.set_xlabel("distance from the Sun (AU)")
    a2.set_ylabel("diameter (km)")
    _legend(a2, fontsize=7, frameon=False, loc="lower right")
    _st(a2)
    _letter(a2, "b")
    return _done(plt, fig, path)


KIND_COLORS = {"search": "#52514e", "cat": CAT, "new": NEW, "review": "#8a5cc2", "pre": AQUA}


def plot_funnel(f: dict, path) -> Path:
    plt, fig, (ax,) = _fig(3.6, ncols=1)
    st = f["stages"]
    ys = np.arange(len(st))[::-1]
    ax.barh(ys, [max(s["n"], 0.8) for s in st], color=[KIND_COLORS[s["kind"]] for s in st], height=0.7)
    for y, s in zip(ys, st):
        ax.text(max(s["n"], 0.8) * 1.15, y, f"{s['n']:,}", va="center", fontsize=7.5, color=P.INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([s["label"] for s in st], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(0.7, max(s["n"] for s in st) * 8)
    ax.set_xlabel("count")
    _st(ax)
    ax.grid(False, axis="y")
    return _done(plt, fig, path)


def plot_yield(y: dict, path) -> Path:
    plt, fig, (a1, a2) = _fig(3.2)
    if y["cum"]:
        c = np.array(y["cum"], float)
        a1.plot(c[:, 0], _pos(c[:, 1]), color=CAT, lw=1.4, label="catalogued")
        a1.plot(c[:, 0], _pos(c[:, 2]), color=NEW, lw=1.4, label="not catalogued")
        a1.plot(c[:, 0], _pos(c[:, 3]), color=NEW, lw=1.4, ls="--", label="not catalogued, judged real")
        a1.plot(c[:, 0], _pos(c[:, 4]), color=AQUA, lw=1.4, label="precoveries")
        _log(a1, "y", c[:, 1:5])
    a1.set_xlabel("visits searched")
    a1.set_ylabel("detections (cumulative)")
    _legend(a1, fontsize=7, frameon=False, loc="upper left")
    _st(a1)
    _letter(a1, "a")
    bins = y["bins"]
    xs = np.arange(len(bins))
    lab = [f"{b['lo']}–{b['hi']}°" for b in bins]
    w = 0.38
    scale = y.get("scale_lat", 90)
    raw = [(x, b) for x, b in zip(xs, bins) if b.get("real_projected") and b["lo"] >= scale]
    if raw:  # every detection judged real off the ecliptic: an upper limit, behind the estimate
        a2.bar([x - w / 2 for x, _ in raw], [b["real_projected"] for _, b in raw], w, facecolor="none",
               edgecolor=NEW, lw=0.9, ls="--", label="judged real (upper limit)", zorder=1)
    for k, dx, col, name in (("real_scaled", -w / 2, NEW, "not catalogued (estimate)"),
                             ("pre", w / 2, AQUA, "precoveries")):
        sel = [(x, b) for x, b in zip(xs, bins) if b.get(k + "_projected")]
        if sel:
            a2.bar([x + dx for x, _ in sel], [b[k + "_projected"] for _, b in sel], w, color=col, label=name,
                   yerr=[min(b[k + "_projected_err"], b[k + "_projected"] * 0.999) for _, b in sel],
                   error_kw={"lw": 0.7, "ecolor": P.MUTE}, zorder=2)
        if k == "real_scaled":  # an estimate below the axis
            for x, b in zip(xs, bins):
                if b.get("real_projected") and 0 < b.get("real_scaled_projected", 0) < 1:
                    a2.text(x + dx, 1.3, "<1", ha="center", va="bottom", fontsize=6.5, color=col)
        k = "real" if k == "real_scaled" else k  # "0" and "not sampled" go by the counts
        for x, b in zip(xs, bins):
            if b["fields"] and not b.get(k + "_projected"):
                a2.text(x + dx, 1.3, "0", ha="center", va="bottom", fontsize=6.5, color=col)
            elif not b["fields"] and k == "real":
                a2.text(x, 1.3, "not\nsampled", ha="center", va="bottom", fontsize=6, color=P.MUTE)
    a2.set_yscale("log")
    a2.set_ylim(1, max([b.get("real_projected", 1) for b in bins] + [10]) * 6)
    a2.set_xticks(xs)
    a2.set_xticklabels(lab, fontsize=7, rotation=30, ha="right")
    a2.set_xlabel("|ecliptic latitude|")
    a2.set_ylabel("projected over every field")
    _legend(a2, fontsize=7, frameon=False, loc="upper left", ncol=2)
    _st(a2)
    _letter(a2, "b")
    return _done(plt, fig, path)


def plot_review(v: dict, path) -> Path:
    plt, fig, (ax,) = _fig(3.0, ncols=1)
    bins = v["bins"]
    xs = np.arange(len(bins))
    for k, col, lab, dx in (("known", CAT, "catalogued test cards called real", -0.12),
                            ("decoy", AQUA, "decoys discarded", 0.0),
                            ("new", NEW, "not catalogued, called real", 0.12)):
        sel = [(x, b[k]) for x, b in zip(xs, bins) if b[k][1] >= REVIEW_MIN]
        if not sel:
            continue
        x = np.array([s[0] for s in sel]) + dx
        f = np.array([s[1][0] / s[1][1] for s in sel])
        lo = np.array([s[1][2] for s in sel])
        hi = np.array([s[1][3] for s in sel])
        ax.errorbar(x, f, yerr=[f - lo, hi - f], fmt="o-", color=col, lw=1.2, ms=4, capsize=0,
                    label=f"{lab} ({sum(s[1][1] for s in sel)})")
    ax.set_xticks(xs)
    ax.set_xticklabels([P._bin_label(b) for b in bins], fontsize=7.5)
    ax.set_xlabel("track score (σ)")
    ax.set_ylabel("fraction")
    ax.set_ylim(0, 1.04)
    _legend(ax, fontsize=7, frameon=False, loc="lower left")
    _st(ax)
    return _done(plt, fig, path)


def plot_purity(u: dict, path) -> Path:
    from . import purity as PU
    plt, fig, axes = _fig(3.2, ncols=2, sharey=True)
    for ax, key, xl, labels, letter in (
            (axes[0], "score", "track score (σ)", None, "a"), (axes[1], "frames", "frames in the track", PU.FRAME_LABELS, "b")):
        m = u.get(key)
        if not m:
            continue
        x = np.arange(len(m["pi"][1]))
        for lo, md, hi, col, lab in ((np.array(m["pur"][0])[:, 0], np.array(m["pur"][1])[:, 0], np.array(m["pur"][2])[:, 0], CAT, "confirmed"),
                                     (np.array(m["pur"][0])[:, 1], np.array(m["pur"][1])[:, 1], np.array(m["pur"][2])[:, 1], NEW, "likely"),
                                     (m["pi"][0], m["pi"][1], m["pi"][2], "#52514e", "all, before review")):
            ax.fill_between(x, lo, hi, color=col, alpha=0.16, lw=0)
            ax.plot(x, md, "o-", color=col, lw=1.6, ms=3.5, label=lab)
        c = (u.get("chance") or {}).get(key)
        if c:
            f, n = np.array(c["false"]), np.array(c["uncatalogued"])
            ax.plot(x, np.where(n > 0, f / np.maximum(n, 1), np.nan), "s--", color="#0b0b0b", lw=1.0, ms=3,
                    label="chance alignments")
        for i, k in enumerate(m["cards"]):
            ax.text(i, 0.015, f"{sum(k)}", ha="center", fontsize=5.5, color=GREY)
        e = u["score_edges" if key == "score" else "frame_edges"]
        ticks = labels or ([f"<{e[0]}"] + [f"{a}" if b - a == 1 else f"{a}–{b}" for a, b in zip(e[:-1], e[1:])] + [f"≥{e[-1]}"])
        ax.set_xticks(x)
        ax.set_xticklabels(ticks, fontsize=7, rotation=30)
        ax.set_xlabel(xl)
        ax.set_ylim(0, 1.03)
        _letter(ax, letter)
        _st(ax)
    axes[0].set_ylabel("share real")
    _legend(axes[1], fontsize=6.5, frameon=False, loc="center right")
    return _done(plt, fig, path)


PLOTTERS = {"stacking": plot_stacking, "recovery": plot_recovery, "wise_catalog": plot_wise_catalog,
            "orbit_gain": plot_orbit_gain, "sizes": plot_sizes, "funnel": plot_funnel, "yield": plot_yield,
            "review": plot_review, "purity": plot_purity}


def render(name: str, d: dict, path) -> Path:
    return PLOTTERS[name](d[name], path)
