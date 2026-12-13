"""Diameters and albedos of the catalogued asteroids, calibrated on NEOWISE.

Each catalogued detection's W3 flux (on WISE's catalogue scale,
``value.w3_offset``) gives a NEATM diameter (``value.diameter_km``). Two
things are taken from NEOWISE's own thermal fits (IRSA ``neowisesbpropv2``,
``fetch_fits``), matched to the same epoch (within ``SAME_EPOCH`` days):

* the beaming parameter: ln eta = c0 + c1 (alpha - 20 deg) + c2 (log10 D - 0.6),
  fitted to every asteroid whose eta NEOWISE fitted (fit code ``DVB-``), the
  diameter iterated with it;
* one scale, so that the median ratio to NEOWISE is 1 for the asteroids it
  measured best: eta fitted, larger than ``CAL_MIN_KM``.

Smaller asteroids are not forced onto NEOWISE: its fits average only the
frames WISE's catalogue detected the asteroid on, which reads bright when
that is a minority of them (``completeness``); this search's forced
photometry takes every frame the track crosses. What remains is quoted as a
systematic, not calibrated away.

Per asteroid: the median over its detections, with the spread between them;
H from the predicted V (H-G, G = 0.15) and so the visible albedo
pV = (1329 km / D)^2 10^(-0.4 H). ``OUT/diameters.csv``; ``data`` for the
report and the paper, ``plot`` the figure.
"""

from __future__ import annotations

import csv
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import value as V

FITS_NAME = "neowise_fits.json"
CSV_NAME = "diameters.csv"
SAME_EPOCH = 3.0  # days between this search's detection and NEOWISE's fit's mean epoch
CAL_MIN_KM = 10.0  # NEOWISE's eta-fitted asteroids larger than this set the scale
ETA_FITTED = "DVB-"  # NEOWISE fit code: diameter, albedo and beaming fitted
ETA_FIXED = "DV--"  # ... beaming fixed (1.0 for the main belt)
SYS_FRAC = 0.10  # systematic on each diameter (model, calibration), added to the spread
SIZE_EDGES = (0.5, 2.0, 3.0, 5.0, 10.0, 300.0)
COMPLETE_EDGES = (0.0, 0.5, 0.7, 0.9, 1.01)  # share of the predicted frames WISE's catalogue detected
COLS = ("asteroid_number", "prov_desig", "absolute_mag", "mean_jd", "n_w3", "n_w4", "fit_code", "diameter",
        "diameter_err", "v_albedo", "beaming_param", "reference")


def fetch_fits(out, refresh: bool = False, log=print) -> int:
    """Every NEOWISE thermal fit (IRSA ``neowisesbpropv2``, one query) in
    ``OUT/neowise_fits.json``: {key: [[mean MJD, D km, pV, eta, fit code,
    n W3, n W4, H, reference], ...]}, key the number or else the designation."""
    p = Path(out) / FITS_NAME
    if p.exists() and not refresh:
        return len(V._json(p, {}).get("objects", {}))
    rows = V._tap_csv(f"select {', '.join(COLS)} from neowisesbpropv2 where diameter is not null")
    objs = {}

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None
    for r in rows:
        n = (r["asteroid_number"] or "").strip()
        key = str(int(float(n))) if n else (r["prov_desig"] or "").strip()
        if not key or num(r["diameter"]) is None:
            continue
        jd = num(r["mean_jd"])
        objs.setdefault(key, []).append([None if jd is None else round(jd - 2400000.5, 4), num(r["diameter"]),
                                         num(r["v_albedo"]), num(r["beaming_param"]), (r["fit_code"] or "").strip(),
                                         num(r["n_w3"]), num(r["n_w4"]), num(r["absolute_mag"]),
                                         (r["reference"] or "").strip()])
    _save(p, {"fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"), "objects": objs})
    log(f"diameters: {sum(len(v) for v in objs.values()):,} NEOWISE fits of {len(objs):,} asteroids")
    return len(objs)


def _eta(c, alpha, D):
    return math.exp(c[0] + c[1] * (alpha - 20.0) + c[2] * (math.log10(max(D, 1e-3)) - 0.6))


def _diameter(f3, r, delta, alpha, c):
    """NEATM diameter with eta from the relation ``c`` (None: ``value.eta_default``), iterated."""
    D = V.diameter_km(f3, r, delta, alpha)
    if c is None or D is None:
        return D, V.eta_default(alpha)
    for _ in range(4):
        e = _eta(c, alpha, D)
        D = V.diameter_km(f3, r, delta, alpha, eta=e)
    return D, e


def _closest(fits, mjd):
    f = [x for x in fits or [] if x[0] is not None and x[1]]
    return min(f, key=lambda x: abs(x[0] - mjd)) if f else None


def _bins(pairs, edges):
    """Median ratio (and how many) of (x, log ratio) pairs binned in x."""
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        v = [lr for x, lr in pairs if a <= x < b]
        out.append({"lo": a, "hi": b, "n": len(v), "ratio": float(10 ** np.median(v)) if v else None,
                    "scatter": float(1.4826 * np.median(np.abs(np.array(v) - np.median(v)))) if len(v) > 2 else None})
    return out


def detections(out, db, visits: dict, include_likely=True) -> list:
    """Each catalogued detection with a W3 magnitude and its geometry:
    the asteroid, W3 flux on WISE's scale (Jy), r, delta, phase, predicted V."""
    by_det = V._by_det(visits)
    off, _ = V.w3_offset(out, db, visits, by_det)
    rows = []
    for r in V._rows(db, include_likely, cols="id, visit_dir, det, status, mag, t_ref"):
        if r["status"] != "known" or r["mag"] is None:
            continue
        kid = by_det.get((r["visit_dir"], r["det"]))
        k = (visits.get(r["visit_dir"], {}).get("kin") or {}).get(kid) if kid else None
        if not k or None in (k[2], k[3], k[4]):
            continue
        rows.append({"id": r["id"], "visit_dir": r["visit_dir"], "kid": str(kid), "name": k[0], "v": k[1],
                     "delta": k[2], "r": k[3], "alpha": k[4], "t": r["t_ref"],
                     "f3": _jy(r["mag"] - (off or 0.0))})
    return rows


def _save(path: Path, obj) -> None:
    import json
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def _jy(mag):
    from . import orbit as O
    return O.to_jy(mag, "3")


def calibrate(dets: list, fits: dict) -> dict:
    """The eta relation and the scale from NEOWISE's fits at the same epoch."""
    same = []
    for x in dets:
        f = _closest(V._found(V._key(x["kid"], x["name"]), fits), x["t"])
        if f and abs(f[0] - x["t"]) <= SAME_EPOCH:
            same.append((x, f))
    A = np.array([(math.log(f[3]), x["alpha"], math.log10(f[1])) for x, f in same
                  if f[4] == ETA_FITTED and f[3] and f[3] > 0])
    if len(A) < 50:
        return {"c": None, "scale": 1.0, "n_eta": len(A), "n_scale": 0, "n_same": len(same)}
    X = np.column_stack([np.ones(len(A)), A[:, 1] - 20.0, A[:, 2] - 0.6])
    c, *_ = np.linalg.lstsq(X, A[:, 0], rcond=None)
    big = []
    for x, f in same:
        if f[4] == ETA_FITTED and f[1] > CAL_MIN_KM:
            D, _ = _diameter(x["f3"], x["r"], x["delta"], x["alpha"], c)
            if D:
                big.append(math.log10(D / f[1]))
    scale = float(10 ** np.median(big)) if len(big) >= 20 else 1.0
    return {"c": [float(v) for v in c], "eta_sd": float(np.std(A[:, 0] - X @ c)), "scale": scale,
            "n_eta": len(A), "n_scale": len(big), "n_same": len(same)}


def completeness(out, dets: list, sized: dict, fits: dict) -> dict:
    """Ratio to NEOWISE (same epoch) against the share of the predicted
    frames WISE's catalogue detected the asteroid on in the visit
    (``value.ASSOC_NAME``), for its eta-fitted and eta-fixed fits; and how
    much brighter the catalogue reads than this search there."""
    assoc = V._json(Path(out) / V.ASSOC_NAME, {}).get("visits", {})
    by_code = {ETA_FITTED: [], ETA_FIXED: []}
    for x in dets:
        a = assoc.get(x["visit_dir"])
        D = sized.get(x["id"])
        if not a or not D:
            continue
        o = V._found(V._key(x["kid"], x["name"]), a["objs"])
        f = _closest(V._found(V._key(x["kid"], x["name"]), fits), x["t"])
        if not o or not o[0] or not f or abs(f[0] - x["t"]) > SAME_EPOCH or f[4] not in by_code:
            continue
        by_code[f[4]].append((o[2] / o[0], math.log10(D / f[1])))
    return {k: _bins(v, COMPLETE_EDGES) for k, v in by_code.items()}


WISE_BINS = ((0, 0, "none"), (1, 2, "1-2"), (3, 4, "3-4"), (5, 999, "5 or more"))


def wise_frames(out, dets: list, keys: set) -> dict:
    """The asteroids ``keys`` (by their first visit in WISE's association
    list), counted by how many frames WISE's catalogue measured them in W3
    on: its moving-object pipeline needed 5 detections to link them."""
    assoc = V._json(Path(out) / V.ASSOC_NAME, {}).get("visits", {})
    seen, n = set(), {lab: 0 for *_, lab in WISE_BINS}
    for x in dets:
        if x["kid"] not in keys or x["kid"] in seen or x["visit_dir"] not in assoc:
            continue
        seen.add(x["kid"])
        o = V._found(V._key(x["kid"], x["name"]), assoc[x["visit_dir"]]["objs"])
        k = o[2] if o else 0
        n[next(lab for a, b, lab in WISE_BINS if a <= k <= b)] += 1
    return n


def objects(dets: list, cal: dict, fits: dict) -> tuple:
    """(per asteroid, {detection id: calibrated D})."""
    per, sized = {}, {}
    for x in dets:
        D, e = _diameter(x["f3"], x["r"], x["delta"], x["alpha"], cal["c"])
        if not D:
            continue
        D /= cal["scale"]
        sized[x["id"]] = D
        H = V.absolute_mag(x["v"], x["r"], x["delta"], x["alpha"])
        per.setdefault(x["kid"], {"name": x["name"], "D": [], "H": [], "eta": [], "t": []})
        o = per[x["kid"]]
        o["D"].append(D)
        o["eta"].append(e)
        o["t"].append(x["t"])
        if H is not None:
            o["H"].append(H)
    rows = []
    for kid, o in per.items():
        lD = np.log10(o["D"])
        D = float(10 ** np.median(lD))
        spread = float(np.std(lD)) if len(lD) > 1 else 0.0
        H = float(np.median(o["H"])) if o["H"] else None
        nw = V._found(V._key(kid, o["name"]), fits) or []
        f = _closest(nw, float(np.median(o["t"])))
        rows.append({"key": kid, "name": o["name"], "n": len(o["D"]), "D": D, "spread": spread,
                     "D_err": D * math.log(10) * math.hypot(spread / math.sqrt(len(lD)), SYS_FRAC / math.log(10)),
                     "eta": float(np.median(o["eta"])), "H": H,
                     "pV": (1329.0 / D) ** 2 * 10 ** (-0.4 * H) if H is not None else None,
                     "nw_D": float(np.median([x[1] for x in nw])) if nw else None,
                     "nw_pV": float(np.median([x[2] for x in nw if x[2]])) if any(x[2] for x in nw) else None,
                     "nw_code": f[4] if f else None, "nw_n": len(nw)})
    rows.sort(key=lambda r: -r["D"])
    return rows, sized


def write_csv(out, rows: list) -> Path:
    p = Path(out) / CSV_NAME
    with p.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("asteroid", "key", "detections", "D_km", "D_err_km", "eta", "H", "pV", "NEOWISE_D_km",
                    "NEOWISE_pV", "NEOWISE_fit", "new"))
        for r in rows:
            w.writerow((r["name"], r["key"], r["n"], f"{r['D']:.3f}", f"{r['D_err']:.3f}", f"{r['eta']:.3f}",
                        "" if r["H"] is None else f"{r['H']:.2f}", "" if r["pV"] is None else f"{r['pV']:.3f}",
                        "" if r["nw_D"] is None else f"{r['nw_D']:.3f}", "" if r["nw_pV"] is None else f"{r['nw_pV']:.3f}",
                        r["nw_code"] or "", int(r["nw_D"] is None)))
    return p


def data(out, db, visits: dict, include_likely=True, write: bool = True) -> dict:
    fits = V._json(Path(out) / FITS_NAME, {}).get("objects", {})
    dets = detections(out, db, visits, include_likely)
    if not dets:
        return {}
    cal = calibrate(dets, fits) if fits else {"c": None, "scale": 1.0, "n_eta": 0, "n_scale": 0, "n_same": 0}
    rows, sized = objects(dets, cal, fits)
    by_code = {ETA_FITTED: [], ETA_FIXED: []}
    for x in dets:
        f = _closest(V._found(V._key(x["kid"], x["name"]), fits), x["t"])
        if f and abs(f[0] - x["t"]) <= SAME_EPOCH and f[4] in by_code and sized.get(x["id"]):
            by_code[f[4]].append((f[1], math.log10(sized[x["id"]] / f[1])))
    both = [r for r in rows if r["nw_D"]]
    new = [r for r in rows if not r["nw_D"]]
    lr = np.log10([r["D"] / r["nw_D"] for r in both]) if both else np.array([])
    pv = [(r["pV"], r["nw_pV"]) for r in both if r["pV"] and r["nw_pV"]]
    lp = np.log10([a / b for a, b in pv]) if pv else np.array([])
    rep = [r for r in rows if r["n"] > 1]
    if write:
        write_csv(out, rows)
    return {"objects": len(rows), "detections": len(sized), "with_neowise": len(both), "new": len(new),
            "calibration": cal, "by_size": {k: _bins(v, SIZE_EDGES) for k, v in by_code.items()},
            "completeness": completeness(out, dets, sized, fits) if fits else {},
            "ratio": float(10 ** np.median(lr)) if len(lr) else None,
            "scatter": float(1.4826 * np.median(np.abs(lr - np.median(lr)))) if len(lr) > 2 else None,
            "pv_ratio": float(10 ** np.median(lp)) if len(lp) else None,
            "pv_scatter": float(1.4826 * np.median(np.abs(lp - np.median(lp)))) if len(lp) > 2 else None,
            "n_pv": len(pv), "repeat_objects": len(rep),
            "repeat_spread": float(np.median([r["spread"] for r in rep])) if rep else None,  # dex, between visits
            "D_known": [round(r["D"], 3) for r in both], "D_new": [round(r["D"], 3) for r in new],
            "pV_known": [round(r["pV"], 4) for r in both if r["pV"]],
            "pV_new": [round(r["pV"], 4) for r in new if r["pV"]],
            "median_D_new": float(np.median([r["D"] for r in new])) if new else None,
            "median_D_known": float(np.median([r["D"] for r in both])) if both else None,
            "largest_new": [{k: r[k] for k in ("name", "D", "D_err", "pV", "n")} for r in new[:15]],
            "new_wise_frames": wise_frames(out, dets, {r["key"] for r in new}),
            "known_wise_frames": wise_frames(out, dets, {r["key"] for r in both}),
            "fits_listed": len(fits), "csv": CSV_NAME,
            "by_id": {i: round(D, 3) for i, D in sized.items()},
            "r_by_id": {x["id"]: round(x["r"], 3) for x in dets if x["id"] in sized}}  # each detection's diameter, for ``variable.by_size``


def _pc(a, b) -> str:
    return f"{100 * a / b:.0f}%" if b else "–"


def text(d: dict) -> str:
    """A paragraph for the report and the paper."""
    if not d.get("objects"):
        return "No catalogued asteroid has a diameter yet."
    cal, nw = d["calibration"], d["new_wise_frames"]
    nn = sum(nw.values())
    t = (f"Diameters of {d['objects']:,} catalogued asteroids ({d['detections']:,} detections) from the W3 flux with NEATM. "
         f"The beaming parameter comes from NEOWISE's own fits where it fitted one ({cal['n_eta']:,} at the same "
         f"epoch): ln η = {cal['c'][0]:.3f} + {cal['c'][1]:.4f}(α − 20°) {'+' if cal['c'][2] >= 0 else '−'} "
         f"{abs(cal['c'][2]):.3f}(log D − 0.6), rising "
         f"with phase angle and slightly towards small sizes; the scale is set by the {cal['n_scale']:,} asteroids larger "
         f"than {CAL_MIN_KM:g} km among them (×{1 / cal['scale']:.3f}). " if cal.get("c") else
         f"Diameters of {d['objects']:,} catalogued asteroids from the W3 flux with NEATM (NEOWISE's fits not fetched: "
         "not calibrated). ")
    if d.get("ratio"):
        bs = d["by_size"]
        fit = [b for b in bs.get(ETA_FITTED, []) if b["n"] >= 30]
        fix = [b for b in bs.get(ETA_FIXED, []) if b["n"] >= 30]
        t += (f"For the {d['with_neowise']:,} NEOWISE also measured, the median ratio is {d['ratio']:.2f} with "
              f"{100 * (10 ** d['scatter'] - 1):.0f}% scatter; ")

        def mid(bs):
            return [b for b in bs if b["n"] >= 30 and 2.0 <= b["lo"] and b["hi"] <= CAL_MIN_KM]
        if mid(fit) and mid(fix):
            t += (f"between 2 and {CAL_MIN_KM:g} km ours are {min(b['ratio'] for b in mid(fit)):.2f}–"
                  f"{max(b['ratio'] for b in mid(fit)):.2f} of NEOWISE's where it fitted η and "
                  f"{min(b['ratio'] for b in mid(fix)):.2f}–{max(b['ratio'] for b in mid(fix)):.2f} where it fixed η "
                  "at 1, while above it they agree. ")
        cp = [b for b in (d.get("completeness", {}).get(ETA_FIXED) or []) if b["n"] >= 30]
        if len(cp) >= 2:
            t += (f"It isn't which frames NEOWISE averaged: the ratio stays {min(b['ratio'] for b in cp):.2f}–"
                  f"{max(b['ratio'] for b in cp):.2f} whether WISE's catalogue detected the asteroid on under half "
                  "the frames of the visit or on nearly all, so the difference, up to "
                  f"{100 * (1 - min(b['ratio'] for b in mid(fix) or cp)):.0f}% for the asteroids below "
                  f"{CAL_MIN_KM:g} km, is quoted as a systematic. ")
    if d.get("pv_ratio"):
        t += (f"Albedos from H agree with NEOWISE's to a median ratio of {d['pv_ratio']:.2f} "
              f"({100 * (10 ** d['pv_scatter'] - 1):.0f}% scatter, {d['n_pv']:,} asteroids). ")
    if d.get("repeat_spread") is not None:
        t += (f"The {d['repeat_objects']:,} asteroids measured at more than one visit agree with themselves to "
              f"{100 * (10 ** d['repeat_spread'] - 1):.0f}% (median). ")
    if d["new"]:
        t += (f"{d['new']:,} asteroids have no NEOWISE diameter (median {d['median_D_new']:.1f} km, against "
              f"{d['median_D_known']:.1f} km for those it has)")
        t += (f"; of the {nn:,} of them in WISE's association list, WISE's catalogue measured {_pc(nw['none'], nn)} on no "
              f"frame of the visit and {_pc(nw['1-2'] + nw['3-4'], nn)} on fewer than the 5 its moving-object pipeline "
              "needed: stacking measures them, single frames don't." if nn else ".")
    return t


def plot_checks(d: dict, path) -> Path:
    """Left: the ratio to NEOWISE against the share of the visit's frames
    WISE's catalogue detected the asteroid on (is NEOWISE's frame selection
    the gap?); right: on how many frames WISE's catalogue measured the
    asteroids NEOWISE has a diameter for and those it hasn't."""
    from .plots import COLORS, INK, MUTE, _plt, _style
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), dpi=150)
    a = ax[0]
    for k, (code, lab, col) in enumerate(((ETA_FITTED, "NEOWISE fitted η", COLORS["catalogued"]),
                                          (ETA_FIXED, "NEOWISE fixed η = 1", COLORS["not catalogued"]))):
        b = [x for x in (d.get("completeness") or {}).get(code) or [] if x["n"] >= 30 and x["ratio"]]
        if b:
            xs = [(x["lo"] + min(x["hi"], 1.0)) / 2 + (k - 0.5) * 0.012 for x in b]
            a.errorbar(xs, [x["ratio"] for x in b],
                       yerr=[x["ratio"] * (10 ** ((x["scatter"] or 0) / math.sqrt(x["n"])) - 1) for x in b],
                       marker="o", ms=5, lw=2, color=col, label=lab, capsize=0)
    a.axhline(1, color=MUTE, lw=1, ls="--")
    a.set_xlim(0, 1.02)
    a.set_xlabel("share of the visit's frames WISE's catalogue detected it on", fontsize=9)
    a.set_ylabel("this search / NEOWISE (median)", fontsize=9)
    a.set_title("Against how often WISE's catalogue saw it", fontsize=10, color=INK, loc="left")
    if a.get_legend_handles_labels()[0]:
        a.legend(fontsize=8, frameon=False, loc="lower left")
    _style(a)
    a = ax[1]
    labs = [lab for *_, lab in WISE_BINS]
    w = 0.38
    for k, (key, name, col) in enumerate((("known_wise_frames", "NEOWISE has a diameter", COLORS["catalogued"]),
                                          ("new_wise_frames", "no NEOWISE diameter", COLORS["not catalogued"]))):
        c = d.get(key) or {}
        tot = sum(c.values())
        if not tot:
            continue
        sh = [c.get(lab, 0) / tot for lab in labs]
        xs = np.arange(len(labs)) + (k - 0.5) * (w + 0.02)
        a.bar(xs, sh, width=w, color=col, label=f"{name} ({tot:,})")
        for xx, v in zip(xs, sh):
            a.text(xx, v + 0.01, f"{v:.0%}", ha="center", va="bottom", fontsize=7, color=INK)
    a.axvline(len(labs) - 1.5, color=MUTE, lw=1, ls="--")
    a.text(len(labs) - 1.6, 0.6, "WISE's moving-object\npipeline needed 5 →", fontsize=7, color=MUTE, ha="right",
           va="center")
    a.set_xticks(range(len(labs)), labs)
    a.set_xlabel("frames WISE's catalogue measured it on in W3 (the visit)", fontsize=9)
    a.set_ylabel("share of the asteroids", fontsize=9)
    a.set_title("Why NEOWISE has no diameter for them", fontsize=10, color=INK, loc="left")
    if a.get_legend_handles_labels()[0]:
        a.legend(fontsize=8, frameon=False, loc="upper left")
    _style(a)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot(d: dict, path) -> Path:
    """Left: ratio to NEOWISE (same epoch) against NEOWISE's diameter, where
    it fitted η and where it fixed it; middle: the diameters, NEOWISE's
    asteroids and the new ones; right: the albedos, the same two."""
    from .plots import COLORS, INK, MUTE, _plt, _style
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), dpi=150)
    a = ax[0]
    for code, lab, col in ((ETA_FITTED, "NEOWISE fitted η", COLORS["catalogued"]),
                           (ETA_FIXED, "NEOWISE fixed η = 1", COLORS["not catalogued"])):
        b = [x for x in d.get("by_size", {}).get(code, []) if x["n"] >= 30]
        if b:
            xs = [math.sqrt(x["lo"] * x["hi"]) for x in b]
            a.errorbar(xs, [x["ratio"] for x in b], yerr=[x["ratio"] * (10 ** (x["scatter"] / math.sqrt(x["n"])) - 1)
                                                         for x in b], marker="o", ms=5, lw=2, color=col, label=lab,
                       capsize=0)
    a.axhline(1, color=MUTE, lw=1, ls="--")
    a.set_xscale("log")
    a.set_xlabel("NEOWISE diameter (km)", fontsize=9)
    a.set_ylabel("this search / NEOWISE (median)", fontsize=9)
    a.set_title("Against NEOWISE, same epoch", fontsize=10, color=INK, loc="left")
    if a.get_legend_handles_labels()[0]:
        a.legend(fontsize=8, frameon=False, loc="lower right")
    _style(a)
    for a, key, lab, edges in ((ax[1], "D", "diameter (km)", np.logspace(np.log10(0.3), np.log10(300), 40)),
                               (ax[2], "pV", "visible albedo pV", np.logspace(np.log10(0.01), 0, 40))):
        for which, col, name in (("known", COLORS["catalogued"], "NEOWISE has it"),
                                 ("new", COLORS["not catalogued"], "new")):
            v = d.get(f"{key}_{which}") or []
            if v:
                a.hist(v, bins=edges, histtype="step", lw=2, color=col, label=f"{name} ({len(v):,})")
        a.set_xscale("log")
        a.set_xlabel(lab, fontsize=9)
        a.set_ylabel("asteroids", fontsize=9)
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=8, frameon=False)
        _style(a)
    ax[1].set_title("Diameters", fontsize=10, color=INK, loc="left")
    ax[2].set_title("Albedos (H from the catalogue)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)
