"""Asteroids whose brightness changes a lot within a visit.

Every frame a detection's track crosses has a forced flux measured along the
track (``detections.json``, ``frames[].flux``). ``campaign.variability``
turns that into a trimmed range: the second-brightest over the second-faintest
frame with W3 SNR >= 5, in magnitudes, so that one frame with a star, a cosmic
ray or masked pixels on the track can't set it. Detections with a range of at
least ``campaign.VAR_AMP`` mag at ``campaign.VAR_SIG`` sigma or more are
flagged: a large rotational amplitude (an elongated or binary asteroid), or
something else worth a look.

Two checks need the network and are cached in OUT, so the report and the paper
never wait on them:

- ``check``: WISE's own single-exposure catalogue (IRSA) on the same frames,
  an independent measurement of the same change (``variable_check.json``);
- ``epochs``: every WISE / NEOWISE single-exposure detection of one numbered
  asteroid, at each time WISE could see it (Horizons for the track, IRSA for
  the photometry): does the large amplitude come back? (``variable_epochs/``).
"""

from __future__ import annotations

import json
import functools
import math
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import campaign as C

CHECK = "variable_check.json"
EPOCHS_DIR = "variable_epochs"
LIGHTCURVES = 6  # drawn in the figure: the largest ranges
TABLE_MAX = 40  # rows in the paper's table (the report lists them all)
# cutout sheets shown in the report: one range that is the asteroid's, one that is this search's
SHEETS = (("245406", "the asteroid's own: on the track on every frame, it fades steadily over the visit (z 44 to 7); "
                     "WISE's catalogue has the same fade on the same frames."),
          ("1834", "this search's: on the first frames the asteroid sits off the fitted track and comes onto it "
                   "only later, so the flux along the track rises though the asteroid's doesn't; WISE's catalogue is "
                   "flat (0.03 mag)."))
W4_BACKED = 3.0  # the same two frames differ by this many sigma in W4, the same way
AGREE = 0.6  # WISE's catalogue backs a flag up: its trimmed range at least this share of ours
IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
MISSION = (  # IRSA single-exposure tables by date (MJD), and the bands each has
    (55203.0, 55414.0, "allsky_4band_p1bs_psd", "1234"),
    (55414.0, 55468.0, "allsky_3band_p1bs_psd", "123"),
    (55468.0, 55594.0, "allsky_2band_p1bs_psd", "12"),
    (56639.0, 60531.0, "neowiser_p1bs_psd", "12"))


def flagged_sql(alias: str = "") -> str:
    a = f"{alias}." if alias else ""
    return f"{a}var_amp >= {C.VAR_AMP} AND {a}var_sig >= {C.VAR_SIG}"


def _number(name: str):
    """'2005 HF5 (245406)' -> '245406'; 'Orosei (19224)' -> '19224'; None without a number."""
    if name and name.endswith(")") and "(" in name:
        n = name[name.rindex("(") + 1:-1]
        return n if n.isdigit() else None
    return None


def lightcurve(visit_dir, det: int) -> dict:
    """The forced W3 (and W4) fluxes along a detection's track, frame by frame."""
    d = json.loads((Path(visit_dir) / "detections.json").read_text())["detections"][det]
    w4 = d.get("w4_phot") or {}
    ff, fe = w4.get("frame_flux") or [], w4.get("frame_flux_err") or []
    rows = []
    for f in d.get("frames") or []:
        if not (f.get("covered") and f.get("flux") is not None and (f.get("flux_err") or 0) > 0):
            continue
        k = f["frame"]
        rows.append({"frame": k, "mjd": f["mjd"], "ra": f["ra_deg"], "dec": f["dec_deg"], "flux": f["flux"],
                     "err": f["flux_err"], "used": bool(f.get("used")),
                     "w4": ff[k] if k < len(ff) else None, "w4_err": fe[k] if k < len(fe) else None})
    return {"frames": rows}


def _dmag(flux, ref):
    return -2.5 * math.log10(flux / ref) if flux and flux > 0 and ref > 0 else None


def data(out, db=None, include_likely=True) -> dict:
    """The flagged detections (catalogued, or reviewed confirmed or likely),
    their light curves, and the cached checks; the distribution of the range
    over every detection measured."""
    from . import plots as P
    db = db or C.connect(out)
    C.fill_variability(db)  # those recorded since the last fill
    where, params, _ = P.chosen(include_likely, "c.")
    amps = [r[0] for r in db.execute(f"SELECT var_amp FROM candidates c WHERE var_amp >= 0 AND {where}", params)]
    rows = db.execute(
        f"SELECT c.id, c.visit_dir, c.det, c.known_name, c.status, c.verdict, c.var_amp, c.var_sig, c.var_w4, c.mag, "
        f"c.t_ref, c.n_frames, c.score, c.rate FROM candidates c WHERE {flagged_sql('c')} AND {where} "
        "ORDER BY c.var_amp DESC", params).fetchall()
    check = _load(Path(out) / CHECK)
    flagged = []
    for r in rows:
        x = dict(r)
        x["name"] = r["known_name"] or f"#{r['id']} (not catalogued)"
        x["number"] = _number(r["known_name"] or "")
        x["w4_backed"] = r["var_w4"] is not None and r["var_w4"] >= W4_BACKED
        ck = check.get(str(r["id"]))
        x["cat_amp"] = (ck or {}).get("cat_amp")
        x["cat_frames"] = (ck or {}).get("n")
        x["cat_agrees"] = None if x["cat_amp"] is None else x["cat_amp"] >= AGREE * r["var_amp"]
        x["cat_none"] = ck is not None and not ck.get("n")  # checked: WISE's catalogue has nothing on the track
        try:
            x["lc"] = lightcurve(r["visit_dir"], r["det"])
        except (OSError, ValueError, KeyError, IndexError):
            x["lc"] = {"frames": []}
        x["span_h"] = ((max(f["mjd"] for f in x["lc"]["frames"]) - min(f["mjd"] for f in x["lc"]["frames"])) * 24
                       if x["lc"]["frames"] else None)
        if ck:
            for f in x["lc"]["frames"]:
                f["cat_w3"] = (ck.get("w3") or {}).get(str(f["frame"]))
        flagged.append(x)
    edges = np.arange(0.0, max(2.0, math.ceil(max(amps or [0]) * 4) / 4) + 0.25, 0.125)
    counts = np.histogram(np.clip(amps, 0, edges[-1] - 1e-9), edges)[0] if amps else np.zeros(len(edges) - 1)
    ep = {}
    d = Path(out) / EPOCHS_DIR
    if d.is_dir():
        for p in sorted(d.glob("*.json")):
            try:
                ep[p.stem] = epochs_summary(json.loads(p.read_text()))
            except (OSError, ValueError, KeyError):
                pass
    return {"measured": len(amps), "edges": edges.tolist(), "counts": counts.tolist(),
            "median_amp": float(np.median(amps)) if amps else None,
            "p99_amp": float(np.percentile(amps, 99)) if amps else None,
            "flagged": flagged, "objects": len({x["name"] for x in flagged}),
            "catalogued": sum(x["status"] in ("known", "near-known") for x in flagged),
            "w4_backed": sum(x["w4_backed"] for x in flagged),
            "checked": sum(x["cat_amp"] is not None or x["cat_none"] for x in flagged),
            "agree": sum(bool(x["cat_agrees"]) for x in flagged),
            "disagree": [x for x in flagged if x["cat_agrees"] is False or x["cat_none"]],
            "amp": C.VAR_AMP, "sig": C.VAR_SIG, "min_snr": C.VAR_MIN_SNR, "min_frames": C.VAR_MIN_FRAMES,
            "epochs": ep, "sheets": sheets(db)}


def sheets(db) -> list:
    """``SHEETS``: each asteroid's detection with the largest range, its cutout sheet and a note."""
    out = []
    for num, note in SHEETS:
        r = db.execute("SELECT id, known_name, var_amp, var_sig, t_ref, sheet FROM candidates WHERE known_name LIKE ? "
                       "AND var_amp >= 0 ORDER BY var_amp DESC LIMIT 1", (f"%({num})",)).fetchone()
        if r and r["sheet"] and Path(r["sheet"]).exists():
            out.append({"id": r["id"], "name": r["known_name"], "var_amp": r["var_amp"], "var_sig": r["var_sig"],
                        "t_ref": r["t_ref"], "path": r["sheet"], "note": note})
    return out


def text(v: dict) -> str:
    """A few sentences on the flagged detections, for the report and the paper."""
    if not v.get("measured"):
        return "No detection has enough bright frames to measure a change in brightness yet."
    t = (f"Of the {v['measured']:,} detections with at least {v['min_frames']} frames at W3 SNR ≥ {v['min_snr']:g}, "
         f"the median trimmed range (second-brightest to second-faintest frame) is {v['median_amp']:.2f} mag and 99% are "
         f"below {v['p99_amp']:.2f} mag. {len(v['flagged'])} detections ({v['objects']} objects) change by at least "
         f"{v['amp']:g} mag at {v['sig']:g}σ or more")
    t += (f"; in {v['w4_backed']} of them W4 changes the same way on the same frames" if v["flagged"] else "") + "."
    if v["checked"]:
        t += (f" WISE's own single-exposure catalogue, an independent measurement on the same frames, gives a range at "
              f"least {AGREE:.0%} of this search's for {v['agree']} of the {v['checked']} checked")
        bad = v.get("disagree") or []
        t += ((f"; for the other {len(bad)} it is flat or has nothing on the track, so the change there is this "
               "search's: a star on two or more frames of the track, or a track fitted slightly off the asteroid so "
               "that it lands on it only on some frames." ) if bad else ".")
    if v.get("epochs"):
        t += " " + epochs_line(v["epochs"])
    return t


def _visit_ranges(s: list) -> list:
    """(visit, band, band summary) for each visit with a measured range: W3
    if it has one, else W2, else W1; in time order."""
    best = {}
    for x in s:
        for b in ("W3", "W2", "W1"):
            r = x["bands"].get(b) or {}
            if r.get("range") is not None:
                best.setdefault(x["mjd0"], (x, b, r))
    return sorted(best.values(), key=lambda t: t[0]["mjd0"])


def _repeats(s: list) -> bool:
    return sum(r["range"] >= C.VAR_AMP for _, _, r in _visit_ranges(s)) >= 2


def epochs_line(epochs: dict) -> str:
    """One sentence: of the asteroids checked at their other WISE visits,
    which change by ``VAR_AMP`` or more again (W3, or W2/W1 after 2010)."""
    rep = sorted((n for n, s in epochs.items() if _repeats(s)), key=int)
    two = [n for n, s in epochs.items() if len(_visit_ranges(s)) >= 2]
    t = (f"{len(epochs)} of the flagged asteroids were looked up at every WISE visit in its single-exposure catalogue; "
         f"{len(two)} have a second visit with enough frames to measure (W3, or W1/W2 after 2010)")
    if not two:
        return t + "."
    return t + (f", and the range is {C.VAR_AMP:g} mag or more again for {len(rep)}"
                + (f" ({', '.join(f'({n})' for n in rep)})" if rep else "") + ".")


# ------------------------------------------------------------------ WISE's catalogue on the same frames

def _tap(query: str, tries: int = 3, timeout: int = 600) -> list:
    """Rows (lists of strings, the header first) of an IRSA TAP query."""
    err = None
    for _ in range(tries):
        try:
            txt = urllib.request.urlopen(IRSA_TAP + "?" + urllib.parse.urlencode({"QUERY": query, "FORMAT": "csv"}),
                                         timeout=timeout).read().decode()
            return [l.split(",") for l in txt.strip().splitlines()]
        except Exception as e:  # the archive refuses now and then: again
            err = e
    raise RuntimeError(f"IRSA: {err}")


def _table(mjd: float):
    return next(((t, b) for a, z, t, b in MISSION if a <= mjd < z), (None, ""))


def _check_one(x: dict) -> dict:
    fr = x["lc"]["frames"]
    ra = np.array([f["ra"] for f in fr])
    de = np.array([f["dec"] for f in fr])
    t = np.array([f["mjd"] for f in fr])
    ra0, de0 = float(ra.mean()), float(de.mean())
    rad = float(np.max(np.hypot((ra - ra0) * math.cos(math.radians(de0)), de - de0))) + 0.005
    tab, bands = _table(float(t.min()))
    if tab is None or "3" not in bands:
        return {}
    rows = _tap(f"SELECT ra,dec,mjd,w3mpro,w3snr FROM {tab} WHERE CONTAINS(POINT('ICRS',ra,dec),"
                f"CIRCLE('ICRS',{ra0},{de0},{rad}))=1 AND mjd BETWEEN {t.min() - 0.002} AND {t.max() + 0.002}")[1:]
    w3 = {}
    for f in fr:
        best = None
        for v in rows:
            if not v[3] or abs(float(v[2]) - f["mjd"]) > 0.0015:
                continue
            s = math.hypot((float(v[0]) - f["ra"]) * math.cos(math.radians(f["dec"])), float(v[1]) - f["dec"]) * 3600
            if s < 4 and (best is None or s < best[0]):
                best = (s, float(v[3]), float(v[4] or "nan"))
        if best and best[2] >= C.VAR_MIN_SNR:
            w3[str(f["frame"])] = best[1]
    m = sorted(w3.values())
    return {"w3": w3, "n": len(m), "cat_amp": round(m[-2] - m[1], 3) if len(m) >= C.VAR_MIN_FRAMES else None}


def check(out, db=None, include_likely=True, refresh: bool = False, workers: int = 4, log=print) -> int:
    """WISE's single-exposure W3 photometry on the frames of each flagged
    detection (cached in ``OUT/variable_check.json``); how many checked now."""
    out = Path(out)
    v = data(out, db, include_likely)
    cache = _load(out / CHECK)
    todo = [x for x in v["flagged"] if refresh or str(x["id"]) not in cache]
    log(f"variable: {len(todo)} flagged detections to check against WISE's catalogue")
    n = 0
    with ThreadPoolExecutor(workers) as ex:
        for x, r in zip(todo, ex.map(lambda x: _safe(_check_one, x), todo)):
            if r is None:
                continue
            cache[str(x["id"])] = r
            n += 1
            if n % 10 == 0:
                _save(out / CHECK, cache)
    _save(out / CHECK, cache)
    return n


# ------------------------------------------------------------------ every WISE epoch of one asteroid

WISE_CENTER = "500@-163"  # the spacecraft: from the geocentre the track is off by up to ~5" (WISE's orbit)
EPH_STEP = "5m"  # WISE's 95-min orbit: a 30-min grid interpolated linearly is off by ~1"
MATCH_ARCSEC = 2.0  # a catalogue source this close to the WISE-centred track, the nearest in its frame


def _horizons(target: str, t0: float, t1: float, step: str, quantities: str, center: str = "500@399") -> list:
    q = {"format": "json", "COMMAND": f"'{target};'", "EPHEM_TYPE": "OBSERVER", "CENTER": f"'{center}'",
         "START_TIME": f"'JD{t0 + 2400000.5}'", "STOP_TIME": f"'JD{t1 + 2400000.5}'", "STEP_SIZE": f"'{step}'",
         "QUANTITIES": f"'{quantities}'", "ANG_FORMAT": "'DEG'", "CAL_FORMAT": "'JD'"}
    t = json.load(urllib.request.urlopen(HORIZONS + "?" + urllib.parse.urlencode(q), timeout=180))["result"]
    if "$$SOE" not in t:
        raise RuntimeError(f"Horizons: {t[:300]}")
    return [l.split() for l in t[t.find("$$SOE") + 5:t.find("$$EOE")].strip().splitlines()]


def _quadratures(number: str) -> list:
    """When the asteroid was 90 deg from the Sun (as WISE scanned) during the missions (MJD)."""
    out = []
    for a, z in ((55203.0, 55594.0), (56639.0, 60531.0)):
        rows = _horizons(number, a, z, "1d", "1,9,19,20,23,24")
        m = np.array([float(r[0]) - 2400000.5 for r in rows])
        el = np.array([float(r[9]) for r in rows])  # S-O-T
        for i in range(len(m) - 1):
            if (el[i] - 90) * (el[i + 1] - 90) <= 0 and el[i + 1] != el[i]:
                out.append(float(m[i] + (90 - el[i]) / (el[i + 1] - el[i]) * (m[i + 1] - m[i])))
    return out


def _track(number, t0, t1) -> np.ndarray:
    """The asteroid seen from WISE: rows JD, RA, Dec, (unused), r, delta, phase."""
    eph = _horizons(number, t0, t1, EPH_STEP, "1,19,20,24", center=WISE_CENTER)
    # columns: JD, RA, Dec, r, rdot, delta, deldot, S-T-O
    return np.array([[float(r[0]), float(r[1]), float(r[2]), 0.0, float(r[3]), float(r[5]), float(r[7])]
                     for r in eph])


def _sep(E, ra, de, t) -> float:
    pr = float(np.interp(t + 2400000.5, E[:, 0], E[:, 1]))
    pd = float(np.interp(t + 2400000.5, E[:, 0], E[:, 2]))
    return math.hypot((ra - pr) * math.cos(math.radians(de)), de - pd) * 3600


def rematch(out, number: str, log=print) -> Path:
    """Searches made from the geocentre: each stored detection's distance
    from the WISE-centred track, again (no catalogue query)."""
    path = Path(out) / EPOCHS_DIR / f"{str(number).strip('() ')}.json"
    d = _load(path)
    if not d or d.get("center") == WISE_CENTER:
        return path
    for q in d["quadratures"]:
        rows = [r for r in d["rows"] if r.get("quadrature") == round(q, 2)]
        if rows:
            ts = [r["mjd"] for r in rows]
            E = _track(d["number"], min(ts) - 0.1, max(ts) + 0.1)
            for r in rows:
                r["sep"] = round(_sep(E, r["ra"], r["dec"], r["mjd"]), 2)
    d["center"] = WISE_CENTER
    _save(path, d)
    log(f"variable: ({d['number']}) matched again from WISE: "
        f"{sum(r['sep'] <= MATCH_ARCSEC for r in d['rows'])} of {len(d['rows'])} within {MATCH_ARCSEC:g}\"")
    return path


def _epoch_piece(number, E, a, b) -> list:
    """Catalogue detections within 5" of the asteroid's track between MJD a and b."""
    jd = E[:, 0] - 2400000.5
    s = E[(jd >= a - 0.03) & (jd <= b + 0.03)]
    if not len(s):
        return []
    ra0, de0 = float(s[:, 1].mean()), float(s[:, 2].mean())
    rad = float(np.max(np.hypot((s[:, 1] - ra0) * math.cos(math.radians(de0)), s[:, 2] - de0))) + 0.01
    tab, bands = _table(a)
    if tab is None:
        return []
    cols = ",".join(f"w{k}mpro,w{k}sigmpro,w{k}snr" for k in bands)
    rows = _tap(f"SELECT ra,dec,mjd,{cols} FROM {tab} WHERE CONTAINS(POINT('ICRS',ra,dec),"
                f"CIRCLE('ICRS',{ra0},{de0},{rad}))=1 AND mjd BETWEEN {a} AND {b}")
    head, out = rows[0], []
    for v in rows[1:]:
        ra, de, t = float(v[0]), float(v[1]), float(v[2])
        sep = _sep(E, ra, de, t)
        if sep < 5:
            r = {k: (float(x) if x else None) for k, x in zip(head, v)}
            r.update(sep=round(sep, 2), table=tab, **{k: float(np.interp(t + 2400000.5, E[:, 0], E[:, i]))
                                                      for k, i in (("r", 4), ("delta", 5), ("phase", 6))})
            out.append(r)
    return out


def epochs(out, number: str, days: float = 8.0, workers: int = 6, refresh: bool = False, log=print) -> Path:
    """Every WISE / NEOWISE single-exposure detection of the numbered
    asteroid ``number``, within ``days`` of each time it was 90 deg from the
    Sun during the missions; ``OUT/variable_epochs/<number>.json``.  Windows
    whose query failed are listed under ``failed`` and retried on the next
    run; the rest are kept (``refresh`` starts over)."""
    number = str(number).strip("() ")
    path = Path(out) / EPOCHS_DIR / f"{number}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    old = {} if refresh else _load(path)
    if old and "failed" not in old:  # written before failures were kept: nothing to tell which
        old = {}
    if old and old.get("center") != WISE_CENTER:  # searched from the geocentre: distances again first
        rematch(out, number, log)
        old = _load(path)
    quads = old.get("quadratures") or _quadratures(number)
    rows = list(old.get("rows", []))
    todo = [tuple(w) for w in old["failed"]] if old else [(round(float(a), 2), round(float(a) + 0.5, 2))
                                                          for q in quads for a in np.arange(q - days, q + days, 0.5)]
    log(f"variable: ({number}) at quadrature {len(quads)} times during the WISE missions; {len(todo)} windows to query")
    failed = []
    for q in quads:
        jobs = [w for w in todo if q - days - 0.01 <= w[0] < q + days]
        if not jobs:
            continue
        E = _track(number, q - days - 1, q + days + 1)
        with ThreadPoolExecutor(workers) as ex:
            got = list(ex.map(lambda j: _safe(_epoch_piece, number, E, *j), jobs))
        failed += [list(j) for j, g in zip(jobs, got) if g is None]
        new = [dict(r, quadrature=round(q, 2)) for g in got if g for r in g]
        rows += new
        log(f"  quadrature MJD {q:.1f}: {len(new)} detections"
            + (f", {sum(g is None for g in got)} windows failed" if any(g is None for g in got) else ""))
    _save(path, {"number": number, "quadratures": quads, "rows": rows, "failed": failed, "center": WISE_CENTER})
    if failed:
        log(f"variable: {len(failed)} windows failed (IRSA); run again to retry them")
    return path


def epochs_summary(e: dict) -> list:
    """Per WISE visit of the asteroid (detections within 3 days of each
    other): date, frames, bands and the trimmed range in each band."""
    best = {}  # per frame, the source nearest the track, if within MATCH_ARCSEC
    for r in e.get("rows", []):
        k = round(r.get("mjd") or 0, 4)
        if r.get("mjd") and r.get("sep", 0) <= MATCH_ARCSEC and (k not in best or r["sep"] < best[k]["sep"]):
            best[k] = r
    rows = sorted(best.values(), key=lambda r: r["mjd"])
    out = []
    for r in rows:
        if out and r["mjd"] - out[-1][-1]["mjd"] <= 3:
            out[-1].append(r)
        else:
            out.append([r])
    res = []
    for v in out:
        s = {"mjd0": v[0]["mjd"], "mjd1": v[-1]["mjd"], "n": len(v), "table": v[0]["table"],
             "r": v[0]["r"], "delta": v[0]["delta"], "phase": v[0]["phase"], "bands": {}}
        for k in "1234":
            pts = [(round(r["mjd"], 4), r[f"w{k}mpro"]) for r in v
                   if r.get(f"w{k}mpro") is not None and (r.get(f"w{k}snr") or 0) >= 5]
            m = sorted(x for _, x in pts)
            if m:
                s["bands"][f"W{k}"] = {"n": len(m), "median": round(m[len(m) // 2], 2),
                                       "range": round(m[-2] - m[1], 2) if len(m) >= 4 else None,
                                       "full": round(m[-1] - m[0], 2), "pts": pts}
        res.append(s)
    return res


def epochs_text(number: str, s: list) -> str:
    """A sentence on one asteroid's other WISE visits."""
    if not s:
        return f"WISE's catalogue has no other detections of ({number})."
    ranged = [x for x in s if any((b.get("range") or 0) for b in x["bands"].values())]
    parts = []
    for x in ranged:
        b = max(x["bands"].items(), key=lambda kv: (kv[0] == "W3", kv[0] == "W2", kv[1]["n"]))
        if b[1]["range"] is not None:
            parts.append(f"{_date(x['mjd0'])}: {b[1]['range']:.2f} mag in {b[0]} over {x['n']} frames")
    t = f"WISE's catalogue has ({number}) on {len(s)} visit{'s' if len(s) != 1 else ''}"
    return t + (" (trimmed ranges: " + "; ".join(parts) + ")." if parts else ".")


def epochs_discussion(epochs: dict) -> str:
    """For the paper's discussion: does the large range repeat at the
    asteroid's other WISE visits?  Ranges need >= 4 frames at SNR >= 5."""
    out = []
    for num, s in (epochs or {}).items():
        ranged = _visit_ranges(s)
        short = len(s) - len(ranged)
        if not ranged:
            out.append(f"({num}): no other visit has enough frames to measure a range.")
            continue
        t = f"({num}) varies by " + ", ".join(
            f"{r['range']:.2f} mag in {b} on {_date(x['mjd0'])} ({x['n']} frames)" for x, b, r in ranged)
        if _repeats(s):
            t += "; the large range repeats, so it is the body's shape or spin state rather than a one-off event"
        if short:
            t += (f"; its other {short} visit{'s' if short != 1 else ''} (NEOWISE: W1 and W2 only) "
                  f"{'have' if short != 1 else 'has'} too few frames to tell")
        out.append(t + ".")
    return " ".join(out)


SIZE_EDGES = (1.0, 2.0, 3.0, 5.0, 10.0, 30.0)
SIZE_MAX_ERR = 0.15  # mag per frame (from the range and its significance): noisier detections left out
SIZE_MIN_N = 50


@functools.lru_cache(maxsize=1)
def _noise_k() -> dict:
    """Expected trimmed range (second-largest minus second-smallest) of N
    standard normal values, N = 4..60 (Monte Carlo, fixed seed)."""
    rng = np.random.default_rng(12345)
    return {n: float(np.mean(np.diff(np.sort(rng.standard_normal((20000, n)), 1)[:, [1, -2]], axis=1)))
            for n in range(C.VAR_MIN_FRAMES, 61)}


def corrected_range(amp, sig, n) -> tuple:
    """(range less the noise's expected range, in quadrature; per-frame error
    in mag). The per-frame error comes from the two frames that set the
    range: sigma ~ amp / sig / sqrt(2)."""
    if amp is None or not sig or sig <= 0 or amp < 0:
        return None, None
    e = amp / sig / math.sqrt(2)
    k = _noise_k()[max(C.VAR_MIN_FRAMES, min(60, int(n or C.VAR_MIN_FRAMES)))]
    return math.sqrt(max(amp * amp - (k * e) ** 2, 0.0)), e


SIZE_R_ZONES = ((2.0, 2.5, "inner belt, r 2.0–2.5 AU"), (2.5, 2.82, "middle, 2.5–2.82 AU"),
                (2.82, 3.3, "outer, 2.82–3.3 AU"))  # the Kirkwood gaps
SIZE_R_MIN_N = 30


def by_size(db, sizes: dict, rs: dict = None) -> dict:
    """The noise-corrected trimmed W3 range of every catalogued detection
    with a diameter (``sizes``: detection id -> km) and a per-frame error
    below ``SIZE_MAX_ERR``, by diameter: median, quartiles, share above
    0.3 and 0.5 mag. A visit lasts about a day, so the range is a lower
    limit on the rotational amplitude, the closer the shorter the period."""
    sizes = {int(k): v for k, v in sizes.items()}
    rs = {int(k): v for k, v in (rs or {}).items()}
    rows = []
    for r in db.execute("SELECT id, var_amp, var_sig, n_frames FROM candidates WHERE var_amp >= 0 AND var_sig > 0"):
        D = sizes.get(r[0])
        if D is None:
            continue
        a, e = corrected_range(r[1], r[2], r[3])
        if a is not None and e < SIZE_MAX_ERR:
            rows.append((D, a, rs.get(r[0])))
    bins = []
    for lo, hi in zip(SIZE_EDGES[:-1], SIZE_EDGES[1:]):
        v = np.array([a for D, a, _ in rows if lo <= D < hi])
        if len(v) >= SIZE_MIN_N:
            bins.append({"lo": lo, "hi": hi, "n": int(len(v)), "median": float(np.median(v)),
                         "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75)),
                         "over03": float(np.mean(v > 0.3)), "over05": float(np.mean(v > 0.5))})
    zones = []  # the same at a fixed distance from the Sun: is it only where the small ones are found?
    for r0, r1, lab in SIZE_R_ZONES:
        zb = []
        for lo, hi in zip(SIZE_EDGES[:-1], SIZE_EDGES[1:]):
            v = [a for D, a, r in rows if r is not None and r0 <= r < r1 and lo <= D < hi]
            if len(v) >= SIZE_R_MIN_N:
                zb.append({"lo": lo, "hi": hi, "n": len(v), "median": float(np.median(v))})
        if len(zb) >= 2:
            zones.append({"lo": r0, "hi": r1, "label": lab, "bins": zb})
    return {"n": len(rows), "bins": bins, "max_err": SIZE_MAX_ERR, "by_r": zones}


def _zones_text(b: dict) -> str:
    """Within each zone of the belt: the median at its smallest and largest
    size bin; which zone reads highest at a shared size."""
    z = b.get("by_r") or []
    if not z:
        return ""
    t = " (" + "; ".join(f"{x['label'].split(',')[0]} {x['bins'][0]['median']:.2f} to {x['bins'][-1]['median']:.2f}"
                         for x in z) + ")"
    shared = set.intersection(*[{(v["lo"], v["hi"]) for v in x["bins"]} for x in z]) if len(z) > 1 else set()
    if shared:
        lo, hi = max(shared)
        m = [next(v["median"] for v in x["bins"] if (v["lo"], v["hi"]) == (lo, hi)) for x in z]
        if m == sorted(m):
            t += (f", and at {lo:g}–{hi:g} km the farther zones read larger ranges ({m[0]:.2f} to {m[-1]:.2f}), a "
                  "dependence on distance or temperature of its own")
    return t


def size_text(b: dict) -> str:
    """A sentence on the range against size, with what it can't say."""
    bins = b.get("bins") or []
    if len(bins) < 2:
        return ""
    lo, hi = bins[0], bins[-1]
    return (f"With the noise taken out (in quadrature, the noise's expected trimmed range for that many frames), the "
            f"median range of {b['n']:,} catalogued detections with a diameter goes from {lo['median']:.2f} mag at "
            f"{lo['lo']:g}–{lo['hi']:g} km to {hi['median']:.2f} mag at {hi['lo']:g}–{hi['hi']:g} km; "
            f"{lo['over05']:.0%} and {hi['over05']:.0%} change by more than 0.5 mag. Optical surveys find the opposite, "
            "larger amplitudes for smaller asteroids, and the trend here persists at a fixed distance from the Sun, so "
            "it isn't only where the small ones are found" + _zones_text(b) + "; a visit of about a day samples a lightcurve's full "
            "amplitude only for periods shorter than that, so these are lower limits, and in the thermal infrared "
            "the amplitude needn't be the optical one. It isn't explained yet.")


# ------------------------------------------------------------------ the figure

def plot(v: dict, path) -> Path:
    """Left: the trimmed range of every detection measured (log scale), the
    flag's threshold marked; right: the light curves of the largest ranges,
    this search's forced W3 (and W4) against WISE's catalogue on the same frames."""
    from .plots import COLORS, GRID, INK, MUTE, _plt, _style
    plt = _plt()
    lcs = [x for x in v.get("flagged", []) if len(x["lc"]["frames"]) >= 3  # WISE's catalogue doesn't contradict them
           and x["cat_agrees"] is not False and not x["cat_none"]]
    seen, pick = set(), []
    for x in lcs:  # one light curve per object, the largest range first
        if x["name"] not in seen:
            seen.add(x["name"])
            pick.append(x)
        if len(pick) == LIGHTCURVES:
            break
    fig = plt.figure(figsize=(13, 6.4), dpi=150)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.35, 1, 1, 1], hspace=0.5, wspace=0.32)
    ax = fig.add_subplot(gs[:, 0])
    e = np.array(v.get("edges") or [0, 1])
    c = np.array(v.get("counts") or [0])
    if v.get("measured"):
        ax.bar(e[:-1], np.maximum(c, 0.1), width=np.diff(e) * 0.9, align="edge", color=COLORS["catalogued"],
               label=f"{v['measured']:,} detections measured")
        ax.set_yscale("log")
        ax.set_ylim(0.5, max(c.max() * 2, 10))
        ax.axvline(v["amp"], color=INK, lw=1, ls="--",
                   label=f"flagged: ≥ {v['amp']:g} mag at ≥ {v['sig']:g}σ ({len(v['flagged'])})")
        ax.legend(fontsize=8, frameon=False, loc="upper right")
    else:
        ax.text(0.5, 0.5, "nothing measured yet", ha="center", transform=ax.transAxes)
    ax.set_xlabel("trimmed W3 range within the visit (mag)", fontsize=9)
    ax.set_ylabel("detections (log scale)", fontsize=9)
    ax.set_title("Brightness change within a visit", fontsize=10, color=INK, loc="left")
    _style(ax)
    for i in range(LIGHTCURVES):
        a = fig.add_subplot(gs[i // 3, 1 + i % 3])
        if i >= len(pick):
            a.axis("off")
            continue
        x = pick[i]
        fr = sorted(x["lc"]["frames"], key=lambda f: f["mjd"])
        t0 = fr[0]["mjd"]
        good = [f for f in fr if f["flux"] / f["err"] >= C.VAR_MIN_SNR] or fr
        ref = float(np.median([f["flux"] for f in good]))
        h = np.array([(f["mjd"] - t0) * 24 for f in fr])
        m = [_dmag(f["flux"], ref) for f in fr]
        ok = np.array([mm is not None for mm in m])
        dm = np.array([mm if mm is not None else np.nan for mm in m])
        err = np.array([1.0857 * f["err"] / f["flux"] if f["flux"] > 0 else np.nan for f in fr])
        a.errorbar(h[ok], dm[ok], yerr=np.minimum(err[ok], 1.5), fmt="o", ms=4, color=COLORS["catalogued"],
                   ecolor=COLORS["catalogued"], elinewidth=0.8, capsize=0, label="W3, this search", zorder=3)
        w4 = [(hh, f["w4"], f["w4_err"]) for hh, f in zip(h, fr) if f.get("w4") and f["w4"] > 0 and f.get("w4_err")
              and f["w4"] / f["w4_err"] >= 3]
        if len(w4) >= 2:
            r4 = float(np.median([q[1] for q in w4]))
            a.plot([q[0] for q in w4], [_dmag(q[1], r4) for q in w4], "s", ms=3.5, mfc="none",
                   mec=MUTE, mew=0.8, label="W4", zorder=2)
        cat = [(hh, f["cat_w3"]) for hh, f in zip(h, fr) if f.get("cat_w3") is not None]
        if len(cat) >= 2:
            cm = float(np.median([q[1] for q in cat]))
            a.plot([q[0] for q in cat], [q[1] - cm for q in cat], "x", ms=5, color=INK, mew=1.0,
                   label="W3, WISE catalogue", zorder=4)
        a.invert_yaxis()
        a.set_title(f"{x['name'][:26]}\n{_date(t0)}, range {x['var_amp']:.2f} mag", fontsize=8, color=INK, loc="left")
        a.set_xlabel("hours", fontsize=8)
        if i % 3 == 0:
            a.set_ylabel("Δmag (brighter ↑)", fontsize=8)
        a.tick_params(labelsize=7)
        a.grid(color=GRID, lw=0.5)
        if i == 0:
            a.legend(fontsize=6.5, frameon=False, loc="lower left")
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return Path(path)


# ------------------------------------------------------------------ bits

def _date(mjd) -> str:
    from datetime import datetime, timedelta
    return (datetime(1858, 11, 17) + timedelta(days=float(mjd))).strftime("%Y-%m-%d")


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:  # one query failing doesn't lose the rest
        print(f"variable: {type(e).__name__}: {e}")
        return None


def _load(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def _save(path: Path, obj) -> None:
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def plot_size(b: dict, path) -> Path:
    """The noise-corrected trimmed range against diameter: median and
    quartiles (left), share above 0.3 and 0.5 mag (middle), the median in
    three zones of the belt, so at a fixed distance from the Sun (right)."""
    from .plots import AQUA, COLORS, INK, _plt, _style
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.5), dpi=150)
    bins = b.get("bins") or []
    x = [math.sqrt(v["lo"] * v["hi"]) for v in bins]
    if bins:
        ax[0].fill_between(x, [v["q25"] for v in bins], [v["q75"] for v in bins], color=COLORS["catalogued"],
                           alpha=0.18, lw=0, label="middle half")
        ax[0].plot(x, [v["median"] for v in bins], "o-", color=COLORS["catalogued"], lw=2, ms=6, label="median")
        ax[1].plot(x, [v["over03"] for v in bins], "o-", color=COLORS["catalogued"], lw=2, ms=6, label="> 0.3 mag")
        ax[1].plot(x, [v["over05"] for v in bins], "s-", color=COLORS["not catalogued"], lw=2, ms=6, label="> 0.5 mag")
    else:
        ax[0].text(0.5, 0.5, "no diameters yet", ha="center", transform=ax[0].transAxes)
    for z, col, mk in zip(b.get("by_r") or [], (COLORS["catalogued"], COLORS["not catalogued"], AQUA), "os^"):
        ax[2].plot([math.sqrt(v["lo"] * v["hi"]) for v in z["bins"]], [v["median"] for v in z["bins"]], mk + "-",
                   color=col, lw=2, ms=6, label=z["label"])
    for a, yl, t in ((ax[0], "trimmed W3 range, noise removed (mag)", "Range against size"),
                     (ax[1], "share of detections", "Large ranges"),
                     (ax[2], "median range, noise removed (mag)", "At a fixed distance from the Sun")):
        a.set_xscale("log")
        a.set_xticks([1, 2, 3, 5, 10, 20, 30], ["1", "2", "3", "5", "10", "20", "30"])
        a.minorticks_off()
        a.set_xlabel("diameter (km)", fontsize=9)
        a.set_ylabel(yl, fontsize=9)
        a.set_title(t, fontsize=10, color=INK, loc="left")
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=8, frameon=False)
        _style(a)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_epochs(epochs: dict, path) -> Path:
    """The asteroids whose large range comes back at another WISE visit:
    each visit's light curve (WISE's single-exposure catalogue, W3 in 2010,
    else W2 or W1) relative to its median, brighter up; the visits with a
    range of ``VAR_AMP`` or more in colour, the others grey."""
    from .plots import AQUA, COLORS, INK, MUTE, _plt, _style
    plt = _plt()
    rep = sorted((n for n, s in (epochs or {}).items() if _repeats(s)), key=int)
    n = max(len(rep), 1)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.9 * rows), dpi=150, squeeze=False)
    palette = (COLORS["catalogued"], COLORS["not catalogued"], AQUA)
    for a, num in zip(axs.flat, rep):
        big = 0
        grey = False
        for x, band, r in _visit_ranges(epochs[num]):
            pts = sorted(r.get("pts") or [])
            if len(pts) < C.VAR_MIN_FRAMES:
                continue
            t0, med = pts[0][0], r["median"]
            h = [(t - t0) * 24 for t, _ in pts]
            dm = [m - med for _, m in pts]
            if r["range"] >= C.VAR_AMP and big < len(palette):
                a.plot(h, dm, "o-", color=palette[big], lw=1.5, ms=4, zorder=3,
                       label=f"{_date(x['mjd0'])} {band}: {r['range']:.2f}")
                big += 1
            else:
                a.plot(h, dm, "o-", color="#b4b2a9", lw=1, ms=2.5, zorder=2,
                       label=None if grey else f"other visits (< {C.VAR_AMP:g} mag)")
                grey = True
        a.invert_yaxis()
        a.axhline(0, color=MUTE, lw=0.8, ls="--", zorder=1)
        a.set_title(f"({num})", fontsize=10, color=INK, loc="left")
        a.set_xlabel("hours into the visit", fontsize=9)
        hs, ls = a.get_legend_handles_labels()
        order = sorted(range(len(ls)), key=lambda i: ls[i].startswith("other"))
        a.legend([hs[i] for i in order], [ls[i] for i in order], fontsize=7, frameon=False, loc="upper left",
                 bbox_to_anchor=(0, -0.2),
                 title="visit, band: trimmed range (mag)", title_fontsize=7, alignment="left")
        _style(a)
    axs.flat[0].set_ylabel("magnitude − visit median", fontsize=9)
    for a in list(axs.flat)[len(rep):]:
        a.axis("off")
    if not rep:
        axs.flat[0].text(0.5, 0.5, "no range repeats", ha="center", transform=axs.flat[0].transAxes)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)
