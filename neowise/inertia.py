"""Thermal inertia, a pilot: the W3/W4 colour of the same asteroid seen
east and west of the Sun.

WISE looked at 90 deg from the Sun, so it saw an asteroid's morning side
from one side of the Sun and its afternoon side from the other. With
thermal inertia the afternoon is warmer, so W3/W4 is bluer there; which
side is the afternoon turns on the spin's sense. Over many asteroids with
mixed spins the mean east-minus-west difference should vanish and the
signal show only as extra spread, beyond the noise, growing with inertia.

Each asteroid seen on both sides (W4 SNR >= ``MIN_SNR4`` both times, 120
to 240 days apart): d = ln(F3/F4 / model)_east - ln(F3/F4 / model)_west,
the model NEATM at eta = 1 for each geometry (so a different distance or
phase angle doesn't count); its noise from the two detections' W3 and W4
errors.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import diameters as DM
from . import orbit as O

W4_CACHE = "w4_phot.json"  # {visit dir: [detections.json mtime, {det: [f3 rel err, f4 Jy, f4 err Jy]}], "_v": 2}
CACHE_VERSION = 2
MIN_SNR4 = 5.0
GAP_DAYS = (120.0, 240.0)  # one apparition's two quadratures
SIZE_EDGES = (0.0, 3.0, 6.0, 12.0, 100.0)
MIN_PER_BIN = 30


def _sun_lon(mjd: float) -> float:
    """The Sun's apparent ecliptic longitude (deg; ~0.01 deg)."""
    n = mjd - 51544.5
    L = (280.460 + 0.9856474 * n) % 360
    g = math.radians((357.528 + 0.9856003 * n) % 360)
    return (L + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g)) % 360


def _ecl_lon(ra: float, dec: float) -> float:
    e = math.radians(23.4393)
    ra, dec = math.radians(ra), math.radians(dec)
    return math.degrees(math.atan2(math.sin(ra) * math.cos(e) + math.tan(dec) * math.sin(e), math.cos(ra))) % 360


def side(ra: float, dec: float, mjd: float) -> int:
    """+1 east of the Sun (evening sky), -1 west."""
    return 1 if (_ecl_lon(ra, dec) - _sun_lon(mjd)) % 360 < 180 else -1


def w4_phot(out, visit_dirs) -> dict:
    """{(visit dir, det): (W3 relative error, W4 Jy, W4 error Jy)} from each
    visit's detections.json, cached in ``OUT/w4_phot.json`` by its mtime."""
    path = Path(out) / W4_CACHE
    try:
        cache = json.loads(path.read_text())
    except (OSError, ValueError):
        cache = {}
    if cache.pop("_v", None) != CACHE_VERSION:
        cache = {}
    changed = False
    for vd in set(visit_dirs):
        f = Path(vd) / "detections.json"
        try:
            mt = f.stat().st_mtime
        except OSError:
            continue
        if vd in cache and cache[vd][0] == mt:
            continue
        try:
            dets = json.loads(f.read_text()).get("detections", [])
        except (OSError, ValueError):
            continue
        got = {}
        for k, d in enumerate(dets):
            p = d.get("w4_phot") or {}
            if p.get("flux") is not None and p.get("flux_err") and p.get("magzp") is not None:
                jy = O.F0_JY["4"] * 10 ** (-0.4 * p["magzp"])
                e3 = (d["flux_err"] / d["flux"] if d.get("flux_err") and d.get("flux")  # else the score, ~ the SNR
                      else 1.0 / d["score"] if d.get("score") else None)
                got[str(k)] = [e3, p["flux"] * jy, p["flux_err"] * jy]
        cache[vd] = [mt, got]
        changed = True
    if changed:
        path.write_text(json.dumps(dict(cache, _v=CACHE_VERSION)))
    return {(vd, int(k)): tuple(v) for vd, (_, g) in cache.items() for k, v in g.items()}


def pairs(dets: list, pos: dict, w4: dict, sizes: dict) -> list:
    """One east/west pair per asteroid: (d, noise, r_east - r_west,
    alpha_east - alpha_west, D)."""
    by_ast = {}
    for x in dets:
        p, w = pos.get(x["id"]), w4.get((x["visit_dir"], x.get("det")))
        if not p or not w or not w[0] or w[1] <= 0 or w[1] / w[2] < MIN_SNR4:
            continue
        model = float(np.ravel(O.thermal_ratio(x["r"], math.radians(x["alpha"]), 1.0))[0])
        by_ast.setdefault(x["kid"], []).append(
            (x["t"], math.log(x["f3"] / w[1] / model), math.hypot(w[0], w[2] / w[1]), side(p[0], p[1], x["t"]),
             x["r"], x["alpha"], sizes.get(x["id"])))
    out = []
    for v in by_ast.values():
        v.sort()
        pair = next(((a, b) for i, a in enumerate(v) for b in v[i + 1:]
                     if GAP_DAYS[0] <= b[0] - a[0] <= GAP_DAYS[1] and a[3] != b[3]), None)
        if pair:
            e, w = pair if pair[0][3] == 1 else pair[::-1]
            D = math.sqrt(e[6] * w[6]) if e[6] and w[6] else None
            out.append((e[1] - w[1], math.hypot(e[2], w[2]), e[4] - w[4], e[5] - w[5], D))
    return out


def _robust_sd(v) -> float:
    v = np.asarray(v)
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) > 2 else float("nan")


def _stats(d, s) -> dict:
    sd, nz = _robust_sd(d), float(np.median(s))
    return {"n": int(len(d)), "mean": float(np.mean(d)), "mean_err": float(np.std(d) / math.sqrt(len(d))),
            "median": float(np.median(d)), "sd": sd, "noise": nz, "excess": math.sqrt(max(sd * sd - nz * nz, 0.0))}


HIST_MIN_KM = 6.0  # the histogram: where the noise is small enough to show a spread beyond it


def analyse(P: list) -> dict:
    if len(P) < MIN_PER_BIN:
        return {"n": len(P)}
    A = np.array([p[:4] for p in P], float)
    d, s = A[:, 0], A[:, 1]
    res = _stats(d, s)
    X = np.column_stack([np.ones(len(d)), A[:, 2], A[:, 3]])
    c, *_ = np.linalg.lstsq(X, d, rcond=None)
    cov = np.linalg.pinv(X.T @ X) * float(np.sum((d - X @ c) ** 2) / max(len(d) - 3, 1))
    res["fit"] = [float(x) for x in c]  # d = c0 + c1 dr + c2 dalpha
    res["fit_err"] = [float(math.sqrt(cov[k, k])) for k in range(3)]
    Ds = np.array([p[4] if p[4] is not None else np.nan for p in P])
    big = Ds >= HIST_MIN_KM
    rng = np.random.default_rng(7)  # the same pairs with photometric noise only
    res["hist"] = {"min_km": HIST_MIN_KM, "n": int(big.sum()), "d": [round(float(x), 4) for x in d[big]],
                   "noise_only": [round(float(x), 4) for x in rng.normal(np.median(d[big]) if big.any() else 0.0,
                                                                         s[big])]}
    res["by_size"] = []
    for lo, hi in zip(SIZE_EDGES[:-1], SIZE_EDGES[1:]):
        sel = (Ds >= lo) & (Ds < hi)
        if sel.sum() >= MIN_PER_BIN:
            res["by_size"].append(dict(_stats(d[sel], s[sel]), lo=lo, hi=hi))
    return res


def data(out, db, visits: dict, include_likely=True, sizes: dict = None) -> dict:
    """The pilot's numbers (``sizes``: detection id -> km, from ``diameters``)."""
    dets = DM.detections(out, db, visits, include_likely)
    if not dets:
        return {}
    ids = {x["id"] for x in dets}
    pos, det_of = {}, {}
    for r in db.execute("SELECT id, ra, dec, det FROM candidates WHERE status='known'"):
        if r[0] in ids and r[1] is not None:
            pos[r[0]], det_of[r[0]] = (r[1], r[2]), r[3]
    for x in dets:
        x["det"] = det_of.get(x["id"])
    w4 = w4_phot(out, {x["visit_dir"] for x in dets})
    return analyse(pairs(dets, pos, w4, {int(k): v for k, v in (sizes or {}).items()}))


def _bin(b) -> str:
    return f"{b['lo']:g} km and up" if b["hi"] >= 100 else f"{b['lo']:g}–{b['hi']:g} km"


def text(d: dict) -> str:
    if not d or d.get("n", 0) < MIN_PER_BIN or "mean" not in d:
        return ""
    c, ce = d["fit"], d["fit_err"]
    sig = [k for k in (1, 2) if abs(c[k]) > 3 * ce[k]]
    t = (f"{d['n']:,} asteroids were seen both east and west of the Sun in one apparition (120–240 days apart, W4 "
         f"SNR ≥ {MIN_SNR4:g} both times). With thermal inertia the afternoon side is warmer and bluer in W3/W4, and "
         "which side WISE saw it from turns on the sense of the spin. The east-minus-west difference in ln(F3/F4), "
         f"each relative to NEATM at its geometry, is {d['mean']:+.3f} ± {d['mean_err']:.3f} on average, "
         + ("null, as it should be for spins of both senses" if abs(d["mean"]) < 3 * d["mean_err"] else
            "not zero, which mixed spins shouldn't give")
         + (f"; it changes by {c[1]:+.3f} ± {ce[1]:.3f} per AU and {c[2]:+.4f} ± {ce[2]:.4f} per degree of phase "
            "angle between the two sides"
            + (" (" + " and ".join(("distance", "phase angle")[k - 1] for k in sig) + " beyond 3σ: NEATM's "
               "geometry dependence isn't quite right)" if sig else ", consistent with none")
            if all(e > 0 for e in ce[1:]) else "") + ". ")
    sz = d.get("by_size") or []
    seen = [b for b in sz if b["excess"] > 0]
    t += (f"Its spread, {d['sd']:.3f}, is what the photometric noise gives ({d['noise']:.3f})"
          if d["excess"] < 0.2 * d["noise"] else
          f"Its spread is {d['sd']:.3f} against {d['noise']:.3f} from the photometric noise")
    if seen:
        t += ("; beyond the noise, " + ", ".join(f"{b['excess']:.3f} at {_bin(b)}" for b in seen)
              + "".join(f", none at {_bin(b)} (noise {b['noise']:.2f})" for b in sz if b["excess"] <= 0))
        ex = [b["excess"] for b in seen]
        if len(ex) >= 2 and ex == sorted(ex):
            t += (". The spread beyond the noise grows with size, where inertia should do the opposite (larger "
                  "asteroids keep finer, lower-inertia regolith); the W3/W4 ratio doesn't depend on the projected "
                  "area, so a flux-dependent difference between the W3 and W4 photometry, or the change in the "
                  "pole's aspect between the two sides, is the likelier cause, and an inertia signal is smaller "
                  "than it")
    return t + ". The test needs asteroids with known spin poles, whose sign is then known."


def plot(d: dict, path) -> Path:
    """Left: the mean east-minus-west difference by size; middle: its
    spread against the photometric noise by size; right: the pairs above
    ``HIST_MIN_KM`` against the same pairs with photometric noise only."""
    from .plots import COLORS, INK, MUTE, _plt, _style
    plt = _plt()
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), dpi=150)
    b = d.get("by_size") or []
    x = [math.sqrt(max(v["lo"], 1.0) * v["hi"]) if v["hi"] < 100 else 20.0 for v in b]
    if b:
        ax[0].errorbar(x, [v["mean"] for v in b], yerr=[v["mean_err"] for v in b], marker="o", ms=5, lw=2,
                       capsize=0, color=COLORS["catalogued"])
        ax[0].axhline(0, color=MUTE, lw=0.8, ls="--")
        ax[1].plot(x, [v["sd"] for v in b], "o-", ms=5, lw=2, color=COLORS["catalogued"], label="observed spread")
        ax[1].plot(x, [v["noise"] for v in b], "s--", ms=5, lw=2, color=MUTE, label="photometric noise")
        ax[1].set_yscale("log")
        ax[1].set_yticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
        ax[1].legend(fontsize=8, frameon=False)
    for a, yl, t in ((ax[0], "mean east − west ln(F3/F4)", "Mean: spins of both senses cancel"),
                     (ax[1], "spread of east − west (robust σ)", "Spread against the noise")):
        a.set_xscale("log")
        a.set_xticks([1, 2, 3, 5, 10, 20, 30], ["1", "2", "3", "5", "10", "20", "30"])
        a.minorticks_off()
        if a is ax[1] and b:
            lo_, hi_ = min(v["noise"] for v in b), max(v["sd"] for v in b)
            a.set_ylim(lo_ / 1.4, hi_ * 1.4)
        a.set_xlabel("diameter (km)", fontsize=9)
        a.set_ylabel(yl, fontsize=9)
        a.set_title(t, fontsize=10, color=INK, loc="left")
        _style(a)
    a = ax[2]
    h = d.get("hist") or {}
    if h.get("d"):
        lim = float(np.percentile(np.abs(h["d"] + h["noise_only"]), 99))
        bins = np.linspace(-lim, lim, 31)
        a.hist(h["noise_only"], bins=bins, histtype="step", lw=2, color=MUTE, ls="--", label="noise only")
        a.hist(h["d"], bins=bins, histtype="step", lw=2, color=COLORS["catalogued"], label=f"observed ({h['n']:,})")
        a.axvline(0, color=MUTE, lw=0.8)
        a.legend(fontsize=8, frameon=False, loc="upper left")
    a.set_xlabel("east − west ln(F3/F4), each relative to NEATM", fontsize=9)
    a.set_ylabel("asteroids", fontsize=9)
    a.set_title(f"Larger than {h.get('min_km', HIST_MIN_KM):g} km", fontsize=10, color=INK, loc="left")
    _style(a)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)
