"""How many of the uncatalogued detections are real: by verdict, by track
score and by number of frames.

The blind review's catalogued test cards show how the reviewer answers a
real object of a given score (or number of frames): confirmed, likely or
discarded. The uncatalogued cards of the same bin are a mixture of real
objects, answered the same way, and false ones, answered with a mix of
their own (``f``: one for all bins, fitted). The share real in each bin
(``pi``) and ``f`` are fitted to the uncatalogued cards' answers by
maximum likelihood; then

    P(real | verdict v, bin) = pi T_v / (pi T_v + (1 - pi) f_v)

with T the catalogued cards' answers. The data hardly constrain how often
a false one is confirmed (``f_c``; the fit tends to 0), so it is drawn
from its profile likelihood, and the catalogued and uncatalogued cards
bootstrapped (``N_BOOT``): the intervals hold both. The share real of all
the uncatalogued confirmed (likely, discarded) weighs each bin's by the
campaign's verdicts in it.

Two checks that don't rest on the review:

* chance alignments: the time-scrambled copies of past visits
  (``rank`` ``scrambles``; nothing real moves in them, every star, hot
  pixel and noise peak is still there), held to each visit's thresholds
  and veto sites, against the uncatalogued detections of the same visits;
* found again: a detection grouped (``repeats``) with one from another
  visit more than ``REDETECT_DAYS`` later (different exposures), against
  what the catalogued asteroids of the same score show.

Assumes a real uncatalogued object looks to the reviewer like a
catalogued one of the same score (or frames), and false ones are answered
alike in every cell (``chi2`` says how well that fits). The fit is on
cells of score and frames together: catalogued test cards on many frames
are mostly bright, uncatalogued detections on as many mostly faint, so
frames alone (or score alone) would compare unlike with unlike."""
import collections
import json
import math
import sqlite3
import time
from pathlib import Path

import numpy as np

CACHE = "purity.json"
SCORE_EDGES = (9, 10, 11, 12, 14, 17, 20, 30)
FRAME_EDGES = (4, 5, 6, 7, 8, 9, 11, 13)
FRAME_LABELS = ("3", "4", "5", "6", "7", "8", "9–10", "11–12", "≥13")
V = {"confirmed": 0, "likely": 1, "rejected": 2}
N_BOOT = 200
FC_GRID = np.linspace(0.0, 0.06, 25)
REDETECT_DAYS = 1.0
REFIT_EVENTS = 100  # new blind answers before the cache is refitted ...
REFIT_HOURS = 12.0  # ... or its age
SEED = 0


def _edges(e):
    return np.array((-np.inf,) + tuple(e) + (np.inf,))


def _bin(edges, x):
    return int(np.searchsorted(edges, x, side="right") - 1)


PI_GRID = np.linspace(0.0, 1.0, 401)
FL_STEPS = 121


def _fit(K, S, fc):
    """(-log L, pi, P(real | verdict, cell), f) with false ones confirmed at
    ``fc``: for each split of the rest between likely and discarded, each
    cell's pi is its own 1-D maximum (on ``PI_GRID``)."""
    T = (K + 0.5) / (K + 0.5).sum(1, keepdims=True)
    g = PI_GRID[None, :, None]
    best = None
    for fl in np.linspace(0.0, 1.0 - fc, FL_STEPS):
        f = np.array([fc, fl, 1.0 - fc - fl])
        L = (S[:, None, :] * np.log(np.maximum(g * T[:, None, :] + (1 - g) * f, 1e-300))).sum(2)
        j = L.argmax(1)
        ll = float(L[np.arange(len(L)), j].sum())
        if best is None or ll > best[0]:
            best = (ll, PI_GRID[j], f)
    ll, pi, f = best
    P = pi[:, None] * T + (1 - pi[:, None]) * f
    return -ll, pi, pi[:, None] * T / np.maximum(P, 1e-300), f, P


def _marg(pi, pur, S, U, groups, ng):
    """pi and P(real | verdict) summed over cells into ``groups`` (weights:
    uncatalogued cards for pi, the campaign's verdicts for P)."""
    mp, mu = np.full(ng, np.nan), np.full((ng, 3), np.nan)
    for k in range(ng):
        m = groups == k
        w = S[m].sum(1)
        if w.sum():
            mp[k] = (pi[m] * w).sum() / w.sum()
        for v in range(3):
            if U[m, v].sum():
                mu[k, v] = (pur[m, v] * U[m, v]).sum() / U[m, v].sum()
    return mp, mu


def mixture(K, S, U, axes, n_boot=N_BOOT, seed=SEED) -> dict:
    """The fit on the answers per cell: K catalogued cards, S uncatalogued
    cards, U the campaign's uncatalogued verdicts (each (cells, 3));
    ``axes``: {name: (group of each cell, number of groups)} to sum over."""
    rng = np.random.default_rng(seed)
    nl = np.array([_fit(K, S, fc)[0] for fc in FC_GRID])
    w = np.exp(-(nl - nl.min()))
    w /= w.sum()
    _, pi0, pur0, f0, P0 = _fit(K, S, FC_GRID[int(np.argmin(nl))])
    n = S.sum(1, keepdims=True)
    ok = n[:, 0] > 0
    chi2 = float((((S - P0 * n) ** 2) / np.maximum(P0 * n, 1e-9))[ok].sum())
    draws = {k: ([], []) for k in axes}
    tots = []
    for _ in range(n_boot):
        Kb = np.array([rng.multinomial(int(m), k / m) if m else k for k, m in zip(K, K.sum(1))])
        Sb = np.array([rng.multinomial(int(m), x / m) if m else x for x, m in zip(S, S.sum(1))])
        _, pi, pur, _, _ = _fit(Kb, Sb, rng.choice(FC_GRID, p=w))
        for k, (grp, ng) in axes.items():
            mp, mu = _marg(pi, pur, S, U, grp, ng)
            draws[k][0].append(mp)
            draws[k][1].append(mu)
        tots.append([(pur[:, v] * U[:, v]).sum() / U[:, v].sum() if U[:, v].sum() else np.nan for v in range(3)])
    q = lambda a: np.nanpercentile(np.array(a), [2.5, 50, 97.5], axis=0).tolist()  # noqa: E731
    out = {"total": q(tots), "f": f0.tolist(), "fc_95": float(FC_GRID[np.searchsorted(np.cumsum(w), 0.95)]),
           "chi2": chi2, "dof": int(ok.sum()) * 2 - int(ok.sum()) - 2, "cells": int(ok.sum())}
    for k, (grp, ng) in axes.items():
        out[k] = {"pi": q(draws[k][0]), "pur": q(draws[k][1]),
                  "cards": [S[grp == i].sum(0).astype(int).tolist() for i in range(ng)],
                  "verdicts": [U[grp == i].sum(0).astype(int).tolist() for i in range(ng)]}
    return out


def _cards(out, db):
    """[(kind, verdict, score, frames)] of the blind review's answers."""
    p = Path(out) / "game" / "game.sqlite"
    if not p.exists():
        return []
    g = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    try:
        ev = g.execute("SELECT cid, verdict, kind FROM events").fetchall()
        dsrc = dict(g.execute("SELECT id, src FROM decoys").fetchall())
    finally:
        g.close()
    info = {r[0]: r[1:] for r in db.execute("SELECT id, score, n_frames FROM candidates")}
    rows = []
    for cid, v, k in ev:
        x = info.get(dsrc.get(-cid)) if cid < 0 else info.get(cid)
        if x and v in V and x[0] is not None:
            rows.append((k, V[v], x[0], x[1] or 0))
    return rows


def _tables(cards, verdicts):
    """Answers per (score, frames) cell, and each cell's score and frames bin."""
    es, ef = _edges(SCORE_EDGES), _edges(FRAME_EDGES)
    ns, nf = len(es) - 1, len(ef) - 1
    K, S, U = np.zeros((ns * nf, 3)), np.zeros((ns * nf, 3)), np.zeros((ns * nf, 3))
    cell = lambda s, n: _bin(es, s) * nf + _bin(ef, n)  # noqa: E731
    for k, v, s, n in cards:
        if k == "known":
            K[cell(s, n), v] += 1
        elif k == "suspect":
            S[cell(s, n), v] += 1
    for v, s, n in verdicts:
        U[cell(s, n), v] += 1
    idx = np.arange(ns * nf)
    return K, S, U, {"score": (idx // nf, ns), "frames": (idx % nf, nf)}


def chance(out, db) -> dict:
    """Chance alignments passing the thresholds in the scrambled copies of
    past visits, per visit and against the same visits' uncatalogued
    detections, by score and by frames."""
    from neodetect import nullcal
    from . import rank
    unc = collections.defaultdict(list)
    for vd, s, n, st in db.execute("SELECT visit_dir, score, n_frames, status FROM candidates"):
        if st != "known" and s is not None:
            unc[vd].append((s, n or 0))
    es, ef = _edges(SCORE_EDGES), _edges(FRAME_EDGES)
    fs, ff, us, uf = (np.zeros(len(es) - 1), np.zeros(len(ef) - 1), np.zeros(len(es) - 1), np.zeros(len(ef) - 1))
    nvis = 0
    for p in sorted((Path(out) / rank.DIR / rank.SCRAMBLES).glob("*.json")):
        try:
            s = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        doc = rank._load(s["visit"])
        if doc is None:
            continue
        cal = doc.get("null_calibration") or {}
        thr = cal.get("thresholds") or s.get("thresholds")
        sites = np.asarray(cal.get("veto_sites") or [], float).reshape(-1, 2)
        copies = s.get("copy_detections") or []
        for cp in copies:
            for x in cp:
                n = x.get("n_frames_used") or 0
                t = rank.threshold(thr, n)
                if t and x["score"] >= t and not (len(sites) and nullcal.is_vetoed(x["ra_deg"], x["dec_deg"], sites)):
                    fs[_bin(es, x["score"])] += 1 / max(1, len(copies))
                    ff[_bin(ef, n)] += 1 / max(1, len(copies))
        for sc, n in unc.get(s["visit"], []):
            us[_bin(es, sc)] += 1
            uf[_bin(ef, n)] += 1
        nvis += 1
    return {"visits": nvis, "false": float(fs.sum()), "uncatalogued": int(us.sum()),
            "score": {"false": fs.tolist(), "uncatalogued": us.astype(int).tolist()},
            "frames": {"false": ff.tolist(), "uncatalogued": uf.astype(int).tolist()},
            "max_frames_false": int(max([i for i, x in enumerate(ff) if x > 0], default=-1))}


def redetected(db) -> dict:
    """Found again in another visit more than ``REDETECT_DAYS`` later: the
    uncatalogued by verdict, against the number expected if all were real
    (the catalogued asteroids' rate at the same score)."""
    rows = db.execute("SELECT status, verdict, score, t_ref, grp, visit_dir FROM candidates").fetchall()
    groups = collections.defaultdict(list)
    for r in rows:
        if r[4] is not None:
            groups[r[4]].append(r)

    def again(r):
        return r[4] is not None and any(abs(o[3] - r[3]) > REDETECT_DAYS and o[5] != r[5] for o in groups[r[4]])

    e = _edges(SCORE_EDGES)
    nb = len(e) - 1
    kn, kh = np.zeros(nb), np.zeros(nb)
    for r in rows:
        if r[0] == "known" and r[2] is not None:
            b = _bin(e, r[2])
            kn[b] += 1
            kh[b] += again(r)
    rate = kh / np.maximum(kn, 1)
    out = {}
    for v in V:
        sel = [r for r in rows if r[0] == "suspect" and r[1] == v and r[2] is not None]
        exp = float(sum(rate[_bin(e, r[2])] for r in sel))
        out[v] = {"n": len(sel), "found_again": int(sum(again(r) for r in sel)), "expected_if_real": exp}
    return out


def _poisson_ratio(k, mu):
    """(ratio, 95% interval) of k found against mu expected (Garwood)."""
    from scipy.stats import chi2
    if mu <= 0:
        return None, None, None
    lo = chi2.ppf(0.025, 2 * k) / 2 if k else 0.0
    hi = chi2.ppf(0.975, 2 * k + 2) / 2
    return k / mu, lo / mu, hi / mu


def compute(out, db) -> dict:
    cards = _cards(out, db)
    verdicts = [(V[v], s, n or 0) for s, n, v in db.execute(
        "SELECT score, n_frames, verdict FROM candidates WHERE status='suspect' AND verdict IS NOT NULL")
        if v in V and s is not None]
    d = {"made": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_cards": len(cards),
         "n_test": sum(k == "known" for k, *_ in cards), "n_unc_cards": sum(k == "suspect" for k, *_ in cards),
         "score_edges": list(SCORE_EDGES), "frame_edges": list(FRAME_EDGES)}
    if d["n_test"] < 100 or d["n_unc_cards"] < 100:
        return dict(d, n=0)
    K, S, U, axes = _tables(cards, verdicts)
    d["fit"] = mixture(K, S, U, axes)
    d["score"], d["frames"] = d["fit"].pop("score"), d["fit"].pop("frames")
    # by score alone, for how much the answer rests on the model
    gs, ns = axes["score"]
    Ks, Ss, Us = (np.array([X[gs == i].sum(0) for i in range(ns)]) for X in (K, S, U))
    one = mixture(Ks, Ss, Us, {}, n_boot=N_BOOT // 2)
    d["fit_score_only"] = {k: one[k] for k in ("total", "chi2", "dof")}
    try:
        d["chance"] = chance(out, db)
    except Exception as e:  # the check failing doesn't lose the fit
        d["chance"] = {"visits": 0, "error": f"{type(e).__name__}: {e}"}
    d["again"] = redetected(db)
    for v, a in d["again"].items():
        a["ratio"] = _poisson_ratio(a["found_again"], a["expected_if_real"])
    d["n"] = len(verdicts)
    return d


def load(out, db, force=False, log=print) -> dict:
    """The cached result (``CACHE``), refitted after ``REFIT_EVENTS`` new
    blind answers or ``REFIT_HOURS``."""
    p = Path(out) / CACHE
    old = None
    try:
        old = json.loads(p.read_text())
    except (OSError, ValueError):
        pass
    if old and not force:
        gp = Path(out) / "game" / "game.sqlite"
        n = 0
        if gp.exists():
            g = sqlite3.connect(f"file:{gp}?mode=ro", uri=True)
            try:
                n = g.execute("SELECT count(*) FROM events").fetchone()[0]
            finally:
                g.close()
        age = (time.time() - p.stat().st_mtime) / 3600
        if n - old.get("n_events", 0) < REFIT_EVENTS and age < REFIT_HOURS:
            return old
    t0 = time.time()
    d = compute(out, db)
    gp = Path(out) / "game" / "game.sqlite"
    if gp.exists():
        g = sqlite3.connect(f"file:{gp}?mode=ro", uri=True)
        try:
            d["n_events"] = g.execute("SELECT count(*) FROM events").fetchone()[0]
        finally:
            g.close()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(p)
    log(f"purity: refitted in {time.time() - t0:.0f} s")
    return d


def headline(d: dict) -> str:
    if not d.get("n"):
        return ""
    t = d["fit"]["total"]
    pc = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    lo_c, lo_l, hi_l = t[0][0], t[0][1], t[2][1]
    so = (d.get("fit_score_only") or {}).get("total")
    if so:  # the two models' 95% ranges together
        lo_c, lo_l, hi_l = min(lo_c, so[0][0]), min(lo_l, so[0][1]), max(hi_l, so[2][1])
    s = (f"From the blind review's {d['n_test']:,} catalogued test cards and {d['n_unc_cards']:,} uncatalogued cards: "
         f"about {pc(t[1][0])} of the uncatalogued confirmed are real and {pc(t[1][1])} of those judged likely; of "
         f"those discarded, {pc(t[1][2])}" + (
             f". Fitted by score alone (frames not matched, a worse fit) the likely come to {pc(so[1][1])}; over both, "
             f"95% ranges: confirmed at least {pc(lo_c)}, likely {pc(lo_l)}–{pc(hi_l)}." if so else
             f" (95%: confirmed at least {pc(lo_c)}, likely {pc(lo_l)}–{pc(hi_l)})."))
    pi = d["frames"]["pi"][1]
    s += (f" The number of frames tells far more than the score: before review {pc(min(pi[:3]))}–{pc(max(pi[:3]))} "
          f"of the uncatalogued on 3–5 frames are real, {pc(pi[3])} on 6, {pc(pi[5])} on 8, "
          f"{pc(float(np.mean(pi[6:])))} on 9 or more.")
    c = d.get("chance") or {}
    if c.get("visits"):
        s += (f" Chance alignments (time-scrambled copies of {c['visits']} visits) pass the thresholds "
              f"{c['false'] / c['visits']:.2f} times a visit, {pc(c['false'] / max(1, c['uncatalogued']))} of the "
              f"uncatalogued detections of those visits; the review discards far more, so most false ones are "
              f"artefacts that keep together from frame to frame, not chance.")
    a = (d.get("again") or {}).get("confirmed")
    if a and a["expected_if_real"] >= 3:
        r = a["ratio"]
        s += (f" Found again a day or more later: {a['found_again']} of the confirmed against "
              f"{a['expected_if_real']:.0f} expected if all were real ({pc(r[0])}, 95% {pc(r[1])}–{pc(min(r[2], 9.99))})")
        rj = d["again"]["rejected"]
        if rj["expected_if_real"] >= 3:
            s += f"; {rj['found_again']} of the discarded against {rj['expected_if_real']:.0f}"
        s += "."
    return s
