"""How likely each detection is real, beyond its track score: ``neowise rank OUT``.

The track score says how far the stacked signal stands above the noise,
but among the detections that pass the threshold it hardly tells real from
false (uncatalogued detections reviewed so far: AUC 0.54). What does is how
the signal is spread over the frames: a real asteroid's flux is about the
same on every frame, while a false track rests on one or two frames (a
cosmic ray, a latent, a star residual) or on frames whose noise differs.
``features`` measures that from what the search stores for every detection
(``detections.json``): the frames in the stack, the share of the signal
from the best frame, the agreement of the per-frame fluxes and of the
even and odd half-stacks, the frame-to-frame spread of the noise along the
track, negative frames, and the visit's noise. None of them is the score
or the motion: the score's scale is what the threshold already used, and
motion would teach the ranking that real asteroids move like the main
belt, against the fast NEOs most worth finding.

**Learning real from false without the reviewer's eye.** Real: catalogued
asteroids (by definition) no brighter than the uncatalogued ones,
weighted to their spread of score over threshold, and the confirmed uncatalogued ones. False: the
detections of time-scrambled copies of the visits (nothing real moves in a
straight line once the frame times are permuted, every artefact stays),
those of the search's own null calibration (``copy_detections``, kept since
2026-11-22) and those of ``collect_past``, and the discarded ones. A
regularised logistic regression on standardised features (``fit``); the
discards and confirmations alone would teach it the eye, which is weakest
for the faintest.

**A probability.** With the classes weighted equally the model's odds are a
likelihood ratio; P(real) puts it against the prior share of real ones
among the uncatalogued detections (``prior``): one minus the false ones the
scrambled copies predict (their detections passing the threshold, per
visit, times the visits searched) over those found, or, with too few
scrambled visits, the share of reviewed uncatalogued ones judged real.

Results: ``candidates.p_real`` and ``OUT/rank/model.json`` (coefficients,
the checks: cross-validated AUC on the reviewed, the share of catalogued
asteroids above 0.5). ``score_missing`` scores detections found since, with
the saved model (the review page calls it).
"""

import json
import math
import os
import random
import shutil
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import campaign as C
from . import rankimg  # loaded now: a long job keeps the code it started with

DIR = "rank"
MODEL = "model.json"
SCRAMBLES = "scrambles"
FEATURES = ("n_used", "n_cov", "used_frac", "log_cons_p", "zmax_frac", "zmin_frac", "n_neg", "z_cv", "evenodd",
            "ferr_cv", "flux_cv", "alpha_med", "crowded")
FALSE_MIN_RATIO = 0.9  # scrambled detections at least this fraction of the visit's threshold
IMAGE_FALSE_MIN_RATIO = 0.8  # ... for the image model, whose scrambled examples are fewer
IMAGE_MIN = 20  # an image model needs this many confirmed and as many discarded with image features
IMAGE_KEY = "width_ratio"
KNOWN_SHARE = 0.3  # of the real class's weight: catalogued (the rest: confirmed uncatalogued)
FALSE_SHARE = 0.5  # of the false class's weight: scrambled copies (the rest: discarded) ...
FALSE_FULL = 300  # ... once there are this many of them (in proportion before)
KNOWN_MAX_RATIO = 2.5  # catalogued examples up to this score over threshold: as faint as the uncatalogued
MIN_SCRAMBLED_VISITS = 50  # below this the prior comes from the review
MIN_FALSE_PASSING = 20  # ... and below this many false passing (5 would leave the prior uncertain by x3)
LAMBDA = 1.0  # L2 penalty (standardised features)
SEED = 1  # scrambled copies of past visits: not the search's own (seed 0)


# ------------------------------------------------------------------ features

def threshold(thr: dict, n: int) -> Optional[float]:
    """The visit's threshold for a track on ``n`` frames (``nullcal`` classes)."""
    if not thr:
        return None
    t = thr.get("5+") if n >= 5 else thr.get(str(n))
    return float(t) if t is not None else None


def features(d: dict, stats: dict) -> Optional[Dict[str, float]]:
    """``FEATURES`` of detection ``d`` (a detection of ``detections.json``
    or a scrambled copy's, ``nullcal.compact``) in a visit with ``stats``;
    None with fewer than 2 frames measured."""
    fr = [f for f in d.get("frames") or [] if f.get("used") and f.get("z") is not None]
    cov = [f for f in d.get("frames") or [] if f.get("covered")]
    if len(fr) < 2:
        return None
    z = np.array([f["z"] for f in fr], float)
    fe = np.array([f["flux_err"] for f in fr], float)
    fl = np.array([f["flux"] for f in fr], float)
    ev, od = z[0::2], z[1::2]
    tot = z.sum() / math.sqrt(len(z))
    s2 = float(np.sum(z ** 2))
    cp = d.get("consistency_p")
    alpha = stats.get("noise_alpha") or []
    return {"n_used": float(len(z)), "n_cov": float(len(cov)), "used_frac": len(z) / max(1, len(cov)),
            "log_cons_p": math.log10(max(cp, 1e-12)) if cp is not None else np.nan,
            "zmax_frac": float(z.max() ** 2 / s2) if s2 > 0 else np.nan,  # one frame carrying the stack
            "zmin_frac": float(z.min() / max(1e-6, abs(z.mean()))),  # the weakest frame against the average
            "n_neg": float((z < 0).sum()),
            "z_cv": float(z.std() / max(1e-6, abs(z.mean()))),
            "evenodd": float(abs(ev.sum() / math.sqrt(len(ev)) - od.sum() / math.sqrt(len(od))) / max(1e-6, abs(tot))),
            "ferr_cv": float(fe.std() / fe.mean()) if fe.mean() > 0 else np.nan,  # the noise along the track
            "flux_cv": float(fl.std() / max(1e-6, abs(fl.mean()))),
            "alpha_med": float(np.median(alpha)) if len(alpha) else np.nan,
            "crowded": float(bool(stats.get("crowded")))}


def _vec(f: dict, names=FEATURES) -> List[float]:
    return [f.get(k, np.nan) for k in names]


def has_image(f: dict) -> bool:
    """Whether features ``f`` include the images' (``rankimg``)."""
    return IMAGE_KEY in f


def _with_image(f: Optional[dict], img: Optional[dict]) -> Optional[dict]:
    return {**f, **{k: img.get(k, np.nan) for k in rankimg.IMAGE_FEATURES}} if f is not None and img else f


# ------------------------------------------------------------- the examples

AUTO_DISCARD = "auto: P(real)"  # the note of a detection discarded for its P(real) alone (``reviewer.discard_unlikely``)


def _docs(db, where: str = "1", args=()) -> Dict[str, list]:
    """visit_dir -> [(candidate row)] for the candidates matching ``where``."""
    out = {}
    for r in db.execute(f"SELECT id, visit_dir, det, status, verdict, score, n_frames, note FROM candidates "
                        f"WHERE {where}", args):
        r = dict(r)
        if (r.pop("note") or "").startswith(AUTO_DISCARD):  # the model's own verdict: not a label to learn from
            r["verdict"] = None
        out.setdefault(r["visit_dir"], []).append(r)
    return out


def _load(vdir) -> Optional[dict]:
    try:
        return json.loads((Path(vdir) / "detections.json").read_text())
    except (OSError, ValueError):
        return None


def examples(out, db, log=print) -> dict:
    """Every detection's features, and the scrambled copies' false ones:
    {"cands": [(id, status, verdict, ratio, feats)], "false": [(ratio, feats)],
    "visits_scrambled", "false_passing", "unc_scrambled", "own_copies", "visits"};
    feats include the images' (``rankimg``) where they were measured.

    A past visit's scrambled copy (``collect_past``) stands for the false
    detections of that visit's search: its detections are held to the
    search's thresholds and veto sites (from the search's own copy, seed
    0), and those passing (``false_passing``) are counted against the
    uncatalogued detections of the same visits (``unc_scrambled``; past
    visits are those whose FITS are still here, most of them with
    uncatalogued detections: not a fair sample of all). The search's own
    copy (``copy_detections``) gives false examples only: its veto sites
    are its own strongest detections, which would veto themselves."""
    from neodetect import nullcal
    cands, false = [], []
    n_scr = n_pass = n_own = n_unc = 0
    by_visit = _docs(db)
    for k, (vdir, rows) in enumerate(by_visit.items()):
        doc = _load(vdir)
        if doc is None:
            continue
        st = doc.get("stats") or {}
        cal = doc.get("null_calibration") or {}
        img = rankimg.load(out, vdir) or []
        for r in rows:
            if r["det"] >= len(doc["detections"]):
                continue
            d = doc["detections"][r["det"]]
            f = _with_image(features(d, st), img[r["det"]] if r["det"] < len(img) else None)
            if f is None:
                continue
            t = threshold(cal.get("thresholds"), d.get("n_frames_used") or 0)
            cands.append((r["id"], r["status"], r["verdict"], d["score"] / t if t else np.nan, f))
        if cal.get("copy_detections"):  # the search's own scrambled copy (visits searched since 2026-11-22)
            false += _false(cal["copy_detections"], cal.get("thresholds"), None, st, nullcal)[1]
            n_own += 1
        if k and k % 1000 == 0:
            log(f"rank: features of {k} of {len(by_visit)} visits")
    for p in sorted((Path(out) / DIR / SCRAMBLES).glob("*.json")):  # past visits (``collect_past``)
        try:
            s = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        doc = _load(s["visit"])
        if doc is None:
            continue
        cal = doc.get("null_calibration") or {}
        c, x = _false(s["copy_detections"], cal.get("thresholds") or s.get("thresholds"), cal.get("veto_sites"),
                      doc.get("stats") or {}, nullcal, s.get("image"))
        n_scr += 1
        n_pass += c
        n_unc += sum(r["status"] != "known" for r in by_visit.get(s["visit"], []))
        false += x
    return {"cands": cands, "false": false, "visits_scrambled": n_scr, "false_passing": n_pass,
            "unc_scrambled": n_unc, "own_copies": n_own, "visits": len(by_visit)}


def _false(copies, thr, sites, stats, nullcal, images=None):
    """(how many pass the threshold, [(ratio, feats)] at least
    ``FALSE_MIN_RATIO`` of it, or ``IMAGE_FALSE_MIN_RATIO`` with image
    features: ``images``, per copy per detection) of one visit's copies."""
    sites = np.asarray(sites or [], float).reshape(-1, 2)
    n_pass, out = 0, []
    for j, cp in enumerate(copies):
        im = images[j] if images and j < len(images) else []
        for i, d in enumerate(cp):
            t = threshold(thr, d.get("n_frames_used") or 0)
            if not t or (len(sites) and nullcal.is_vetoed(d["ra_deg"], d["dec_deg"], sites)):
                continue
            ratio = d["score"] / t
            n_pass += ratio >= 1.0
            g = im[i] if i < len(im) else None
            f = features(d, stats) if ratio >= (IMAGE_FALSE_MIN_RATIO if g else FALSE_MIN_RATIO) else None
            if f is not None:
                out.append((ratio, _with_image(f, g)))
    return n_pass / max(1, len(copies)), out


# --------------------------------------------------------------- the model

def _prep(X, med=None, mu=None, sd=None):
    X = np.array(X, float)
    if med is None:
        med = np.nanmedian(X, 0)
        med = np.where(np.isfinite(med), med, 0.0)
    i = np.where(~np.isfinite(X))
    X[i] = med[i[1]]
    if mu is None:
        mu, sd = X.mean(0), X.std(0) + 1e-9
    return (X - mu) / sd, med, mu, sd


def fit(X, y, w=None, lam: float = LAMBDA):
    """L2-regularised logistic regression (``X`` standardised): [b0, b...]."""
    from scipy.optimize import minimize
    y = np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)

    def f(b):
        z = X @ b[1:] + b[0]
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        ll = -(w * (y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))).sum() + lam * (b[1:] ** 2).sum() / 2
        g = np.r_[(w * (p - y)).sum(), X.T @ (w * (p - y)) + lam * b[1:]]
        return ll, g
    return minimize(f, np.zeros(X.shape[1] + 1), jac=True, method="L-BFGS-B").x


def log_odds(model: dict, F: List[dict]) -> np.ndarray:
    """The model's log likelihood ratio for features ``F`` (its image model's
    where it has one and they include the images')."""
    F = list(F)
    out = np.zeros(len(F))
    sub = model.get("image")
    use = np.array([bool(sub) and has_image(f) for f in F], bool)
    for m, sel in ((model, ~use), (sub, use)):
        if sel.any():
            names = m.get("features") or FEATURES
            X, _, _, _ = _prep([_vec(F[i], names) for i in np.flatnonzero(sel)], np.array(m["median"]),
                               np.array(m["mean"]), np.array(m["sd"]))
            b = np.array(m["coef"])
            out[sel] = X @ b[1:] + b[0]
    return out


def p_real(model: dict, F: List[dict]) -> np.ndarray:
    """P(real) of uncatalogued detections with features ``F``: the model's
    likelihood ratio against the prior."""
    lo = log_odds(model, F) + math.log(model["prior"] / (1 - model["prior"]))
    return 1 / (1 + np.exp(-np.clip(lo, -30, 30)))


def auc(y, s) -> float:
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    r = rankdata(s)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def _weights(ratios, target, bins=(1.0, 1.05, 1.1, 1.2, 1.35, 1.6, 2.0, np.inf)):
    """Weights making ``ratios`` follow ``target``'s distribution over ``bins``."""
    ratios, target = np.nan_to_num(np.asarray(ratios, float), nan=1.0), np.nan_to_num(np.asarray(target, float), nan=1.0)
    edges = np.r_[-np.inf, bins[1:-1], np.inf]
    a = np.histogram(ratios, edges)[0].astype(float)
    t = np.histogram(target, edges)[0].astype(float)
    k = np.clip(np.digitize(ratios, edges[1:-1]), 0, len(a) - 1)
    w = np.where(a[k] > 0, (t[k] / max(t.sum(), 1)) / (a[k] / max(a.sum(), 1)), 0.0)
    return w


def _classes(ex, skip=(), image=False):
    """(catalogued, confirmed, discarded, uncatalogued) candidates of
    ``examples``, without ids in ``skip`` (with ``image``: those with image features)."""
    cands = [c for c in ex["cands"] if c[0] not in skip and (not image or has_image(c[4]))]
    unc = [c for c in cands if c[1] != "known"]
    return ([c for c in cands if c[1] == "known" and c[2] != "rejected" and c[3] <= KNOWN_MAX_RATIO],
            [c for c in unc if c[2] in ("confirmed", "likely")], [c for c in unc if c[2] == "rejected"], unc)


def _half(a, b, share=0.5):
    """Weights: group ``a`` ``share`` of the class, ``b`` the rest (all to one if the other is empty)."""
    sa, sb = (a.sum() if len(a) else 0), (b.sum() if len(b) else 0)
    if sa and sb:
        return np.r_[share * a / sa, (1 - share) * b / sb]
    return np.r_[a / sa if sa else a, b / sb if sb else b]


def _scrambled(ex, image=False) -> list:
    """The scrambled false examples a model learns from."""
    if image:
        return [f for r, f in ex["false"] if has_image(f) and r >= IMAGE_FALSE_MIN_RATIO]
    return [f for r, f in ex["false"] if r >= FALSE_MIN_RATIO]


def _fit_model(ex, skip=(), image=False) -> dict:
    """Real = catalogued (weighted to the uncatalogued spread of score over
    threshold, half the class) and confirmed uncatalogued (the other half);
    false = scrambled and discarded likewise; the classes weigh the same.
    With ``image``: from the detections with image features, on those too."""
    known, conf, disc, unc = _classes(ex, skip, image)
    false = _scrambled(ex, image)
    names = FEATURES + (rankimg.IMAGE_FEATURES if image else ())
    wk = _weights([c[3] for c in known], [c[3] for c in unc])
    X = ([_vec(c[4], names) for c in known] + [_vec(c[4], names) for c in conf] + [_vec(f, names) for f in false]
         + [_vec(c[4], names) for c in disc])
    y = np.r_[np.ones(len(known) + len(conf)), np.zeros(len(false) + len(disc))]
    w = np.r_[_half(wk, np.ones(len(conf)), KNOWN_SHARE), _half(np.ones(len(false)), np.ones(len(disc)),
                                                                     FALSE_SHARE * min(1.0, len(false) / FALSE_FULL))]
    w = w * len(y) / w.sum()
    Xs, med, mu, sd = _prep(X)
    return {"features": list(names), "coef": fit(Xs, y, w).tolist(), "median": med.tolist(),
            "mean": mu.tolist(), "sd": sd.tolist(), "prior": 0.5}


def train(ex: dict, log=print) -> dict:
    """The model from ``examples`` (``_fit_model``), its prior and checks;
    and, with enough detections measured on the images, its image model
    (``image``: used for those with image features, if it tells the
    reviewed ones apart better than the model without the images does on
    the same detections; ``image_unused`` if not)."""
    known, conf, disc, unc = _classes(ex)
    model = _fit_model(ex)
    model["made"] = datetime.now().isoformat(timespec="seconds")
    model["n"] = {"catalogued": len(known), "confirmed": len(conf), "scrambled": len(_scrambled(ex)),
                  "discarded": len(disc), "visits_scrambled": ex["visits_scrambled"],
                  "own_copies": ex.get("own_copies", 0)}
    model["prior"], model["prior_from"] = prior(ex, len(unc), len(conf), len(disc))
    model["checks"] = checks(model, ex, known, conf, disc)
    log(f"rank: trained on {model['n']}; prior {model['prior']:.2f} ({model['prior_from']}); checks {model['checks']}")
    ik, ic, idd, _ = _classes(ex, image=True)
    if len(ic) >= IMAGE_MIN and len(idd) >= IMAGE_MIN:
        sub = _fit_model(ex, image=True)
        sub["prior"] = model["prior"]
        sub["n"] = {"catalogued": len(ik), "confirmed": len(ic), "scrambled": len(_scrambled(ex, True)),
                    "discarded": len(idd)}
        sub["checks"] = checks(sub, ex, ik, ic, idd, image=True)
        # the same detections without the images: what the images add
        sub["checks_without_images"] = checks(model, ex, ik, ic, idd, image=True, base=True)
        better = sub["checks"].get("auc_reviewed_cv", 0) > sub["checks_without_images"].get("auc_reviewed_cv", 1)
        model["image" if better else "image_unused"] = sub
        log(f"rank: image model on {sub['n']}; checks {sub['checks']}, without the images "
            f"{sub['checks_without_images']}" + ("" if better else ": not better, not used"))
    return model


def prior(ex, n_unc, n_conf, n_disc):
    """The share of real ones among the uncatalogued detections: one less
    the false ones the past visits' scrambled copies predict per
    uncatalogued detection of those visits, or (too few scrambled visits)
    from the review."""
    if (ex["visits_scrambled"] >= MIN_SCRAMBLED_VISITS and ex["false_passing"] >= MIN_FALSE_PASSING
            and ex.get("unc_scrambled")):
        f = ex["false_passing"] / ex["unc_scrambled"]
        return float(min(0.98, max(0.02, 1 - f))), (
            f"scrambled copies of {ex['visits_scrambled']} visits: {ex['false_passing']:.0f} false passing "
            f"against their {ex['unc_scrambled']} uncatalogued detections")
    if n_conf + n_disc:
        return float(min(0.98, max(0.02, (n_conf + 1) / (n_conf + n_disc + 2)))), (
            f"review: {n_conf} of {n_conf + n_disc} judged real")
    return 0.5, "none"


def checks(model, ex, known, conf, disc, image=False, base=False) -> dict:
    """Cross-validated AUC on the reviewed uncatalogued detections (each
    fifth scored by a model trained without it), AUC of catalogued against
    scrambled, and the share of catalogued asteroids given P(real) > 0.5
    (``image``: of an image model, or with ``base`` of the model without
    the images on the same detections)."""
    out = {}
    if len(conf) >= 5 and len(disc) >= 5:
        rev = conf + disc
        y = np.r_[np.ones(len(conf)), np.zeros(len(disc))]
        idx = np.random.default_rng(0).permutation(len(rev))
        s = np.zeros(len(rev))
        for j in range(5):
            te = idx[j::5]
            m = _fit_model(ex, skip={rev[i][0] for i in te}, image=image and not base)
            s[te] = log_odds(m, [rev[i][4] for i in te])
        out["auc_reviewed_cv"] = round(auc(y, s), 3)
    false = _scrambled(ex, image)
    if false and known:
        lk = log_odds(model, [c[4] for c in known])
        lf = log_odds(model, false)
        out["auc_scrambled_vs_catalogued"] = round(auc(np.r_[np.ones(len(lk)), np.zeros(len(lf))], np.r_[lk, lf]), 3)
    if known:
        out["catalogued_above_half"] = round(float(np.mean(p_real(model, [c[4] for c in known]) > 0.5)), 3)
    return out


# ------------------------------------------------------------- the results

def run(out, db=None, lock=None, log=print) -> dict:
    """Train on everything, save the model and P(real) of every
    uncatalogued detection (catalogued ones get theirs too: a check)."""
    from contextlib import nullcontext
    out = Path(out)
    db = db or C.connect(out)
    lock = lock or nullcontext()
    with lock:
        ex = examples(out, db, log)
    model = train(ex, log)
    (out / DIR).mkdir(exist_ok=True)
    (out / DIR / MODEL).write_text(json.dumps(model, indent=1))
    ids = [c[0] for c in ex["cands"]]
    p = p_real(model, [c[4] for c in ex["cands"]])
    with lock, db:
        db.execute("UPDATE candidates SET p_real=NULL")
        db.executemany("UPDATE candidates SET p_real=? WHERE id=?", [(round(float(x), 4), i) for x, i in zip(p, ids)])
    unc = [x for x, c in zip(p, ex["cands"]) if c[1] != "known" and c[2] is None]
    log(f"rank: P(real) of {len(ids)} detections; uncatalogued not reviewed: {sum(x > 0.8 for x in unc)} above 0.8, "
        f"{sum(x < 0.2 for x in unc)} below 0.2, of {len(unc)}")
    return model


def load_model(out) -> Optional[dict]:
    try:
        return json.loads((Path(out) / DIR / MODEL).read_text())
    except (OSError, ValueError):
        return None


# ------------------------------------------------------- the description

LABELS = {  # what each feature measures, for the report and the paper
    "n_used": "frames in the stack",
    "n_cov": "frames covering the track",
    "used_frac": "share of the covering frames that were stacked",
    "log_cons_p": "log10 p-value of one flux fitting every frame",
    "zmax_frac": "share of the stack's signal (sum of z squared) from its best frame",
    "zmin_frac": "the weakest frame's signal over the mean",
    "n_neg": "frames with a negative signal",
    "z_cv": "spread of the per-frame signal-to-noise over its mean",
    "evenodd": "even- against odd-frame half-stack, over the whole stack",
    "ferr_cv": "frame-to-frame spread of the flux uncertainty along the track",
    "flux_cv": "spread of the per-frame flux over its mean",
    "alpha_med": "the visit's noise rescaling (median over its frames)",
    "crowded": "the visit is a crowded star field",
}
# The images' features (``rankimg``) tested on the reviewed detections whose W3 images were kept (22 Nov 2026):
IMAGE_TEST = {"date": "22 Nov 2026", "confirmed": 390, "discarded": 96, "auc_with": 0.891, "auc_without": 0.912}


def review_share(model: dict) -> Optional[float]:
    """The share of the reviewed uncatalogued detections judged real (the model's training counts)."""
    n = model.get("n") or {}
    k = n.get("confirmed", 0) + n.get("discarded", 0)
    return n.get("confirmed", 0) / k if k else None


def coefficients(model: dict) -> List[tuple]:
    """(feature, what it measures, coefficient per standard deviation), largest first; positive: more likely real."""
    names = model.get("features") or FEATURES
    b = model["coef"][1:]
    return sorted(((k, LABELS.get(k, k), float(c)) for k, c in zip(names, b)), key=lambda r: -abs(r[2]))


def describe(model: dict, db=None) -> List[str]:
    """The ranking, how it is made and how well it does, as paragraphs of
    plain text with the saved model's numbers (``model.json``); with ``db``,
    how P(real) is spread over the detections not reviewed yet."""
    n, ck = model.get("n") or {}, model.get("checks") or {}
    out = [
        "The track score says how far a stacked signal stands above the noise, but among the detections that pass "
        "the threshold it barely separates real from false. What does is how the signal is spread over the frames: a "
        "real asteroid gives about the same flux on every frame, while a false track rests on one or two frames (a "
        "cosmic ray, a latent image, a star residual) or on frames whose noise differs. Each detection is therefore "
        "given P(real), the probability that it is a real moving object, from "
        f"{len(model.get('features') or FEATURES)} measures of that spread that the search already stores: "
        + "; ".join(f"{LABELS[k]}" for k in (model.get("features") or FEATURES) if k in LABELS) + ". "
        "Neither the score nor the motion is among them: the score is what the threshold already used, and the motion "
        "would teach the ranking that real asteroids move like the main belt, against the fast near-Earth objects most "
        "worth finding.",
        "The examples are labelled without relying on the reviewer's eye alone. Real: the catalogued asteroids "
        f"detected and not discarded ({n.get('catalogued', 0):,}), up to {KNOWN_MAX_RATIO:g} times the threshold and "
        "re-weighted to the uncatalogued detections' spread of score over threshold, so that they are as faint, with "
        f"{100 * KNOWN_SHARE:.0f}% of the real class's weight; and the uncatalogued detections confirmed or judged "
        f"likely in the review ({n.get('confirmed', 0):,}), with the rest. False: the detections of time-scrambled "
        "copies of the visits, in which the frame times are permuted so that nothing real moves along a straight track "
        "while every artefact stays where it was, at least "
        f"{100 * FALSE_MIN_RATIO:.0f}% of the visit's threshold ({n.get('scrambled', 0):,}, from the search's own null "
        f"calibration of {n.get('own_copies', 0):,} visits and from extra copies of {n.get('visits_scrambled', 0):,} "
        f"past visits), with {100 * FALSE_SHARE:.0f}% of the false class's weight once there are {FALSE_FULL} of them; "
        f"and the discarded uncatalogued detections ({n.get('discarded', 0):,}), with the rest. The two classes weigh "
        "the same.",
        f"The model is a logistic regression with an L2 penalty ({LAMBDA:g}) on the standardised measures, missing "
        "values replaced by the median. With the classes weighted equally its output is a likelihood ratio, "
        "P(data | real) / P(data | false); P(real) combines it with the prior share of real detections among the "
        "uncatalogued ones. That prior comes from the scrambled copies of past visits: one minus the false "
        "detections they produce above the search's threshold, away from its vetoed sites, over the uncatalogued "
        f"detections the same visits gave. It is used once at least {MIN_SCRAMBLED_VISITS} visits have been "
        f"scrambled and {MIN_FALSE_PASSING} false detections have passed; until then the share judged real in the "
        f"review stands in. The model is retrained every day as the review and the scrambled copies grow.",
    ]
    rv = review_share(model)
    pr = f"Now: prior {model.get('prior', 0.5):.2f}, from the {model.get('prior_from', 'review')}."
    if rv is not None and "scrambled" in str(model.get("prior_from")) and abs(model["prior"] - rv) > 0.15:
        pr += (f" The review, in contrast, judges {100 * rv:.0f}% of the uncatalogued detections real. Either some "
               "false detections depend on the frames' order and so are not reproduced by scrambling it (latent "
               "images, which stay on the same detector pixels and so drift steadily across the sky from frame to "
               "frame, for example), or the eye discards faint real ones; until this is settled P(real) is best read as a "
               "ranking, its absolute level depending on the prior.")
    out.append(pr)
    chk = []
    if ck.get("auc_reviewed_cv") is not None:
        chk.append(f"on the reviewed uncatalogued detections, each fifth scored by a model trained without it, the "
                   f"area under the ROC curve (AUC) is {ck['auc_reviewed_cv']:.2f}")
    if ck.get("auc_scrambled_vs_catalogued") is not None:
        chk.append(f"against labels the reviewer had no part in, catalogued asteroids against scrambled detections, "
                   f"it is {ck['auc_scrambled_vs_catalogued']:.2f}")
    if ck.get("catalogued_above_half") is not None:
        chk.append(f"{100 * ck['catalogued_above_half']:.1f}% of the catalogued asteroids get P(real) above 0.5")
    if chk:
        out.append("Checks: " + "; ".join(chk) + ".")
    sub = model.get("image") or model.get("image_unused")
    if sub:
        a, b = (sub.get("checks") or {}).get("auc_reviewed_cv"), (sub.get("checks_without_images") or {}).get("auc_reviewed_cv")
        out.append(f"Measures from the stacked W3 images themselves (the source's width and elongation, its fit to "
                   f"the PSF, the separation of the half-stacks' positions, how the signal falls off away from the "
                   f"track's motion, the static sky under the path) were tested on the {sub['n']['confirmed']} "
                   f"confirmed and {sub['n']['discarded']} discarded detections whose images were kept: AUC "
                   f"{a:.2f} with them against {b:.2f} without, so they are "
                   + ("used for those detections." if "image" in model else "not used."))
    else:
        t = IMAGE_TEST
        out.append(f"Measures from the stacked W3 images themselves (the source's width and elongation, its fit to the "
                   f"PSF, the separation of the half-stacks' positions, how the signal falls off away from the track's "
                   f"motion, the static sky under the path) were tested ({t['date']}) on {t['confirmed']} confirmed and "
                   f"{t['discarded']} discarded detections whose images were kept: AUC {t['auc_with']:.2f} with them "
                   f"against {t['auc_without']:.2f} without, so they are not used. For sources this faint the stack's "
                   "shape is mostly noise; what the images add, the per-frame measures already carry.")
    if db is not None:
        r = db.execute("SELECT COUNT(*), SUM(p_real > 0.9), SUM(p_real < 0.5) FROM candidates WHERE "
                       "COALESCE(status, '') != 'known' AND verdict IS NULL AND p_real IS NOT NULL").fetchone()
        if r[0]:
            out.append(f"Of the {r[0]:,} uncatalogued detections not reviewed yet, {r[1] or 0:,} have P(real) above "
                       f"0.9 and {r[2] or 0:,} below 0.5.")
    return out


def score_missing(out, db, lock=None, model=None) -> int:
    """P(real) of the detections found since the model was made (none
    without a model); how many."""
    from contextlib import nullcontext
    model = model or load_model(out)
    if model is None:
        return 0
    lock = lock or nullcontext()
    with lock:
        by_visit = _docs(db, "p_real IS NULL")
    rows = []
    for vdir, cs in by_visit.items():
        doc = _load(vdir)
        if doc is None:
            continue
        img = rankimg.load(out, vdir) or []
        for c in cs:
            if c["det"] < len(doc["detections"]):
                f = _with_image(features(doc["detections"][c["det"]], doc.get("stats") or {}),
                                img[c["det"]] if c["det"] < len(img) else None)
                if f is not None:
                    rows.append((c["id"], f))
    if not rows:
        return 0
    p = p_real(model, [f for _, f in rows])
    with lock, db:
        db.executemany("UPDATE candidates SET p_real=? WHERE id=?", [(round(float(x), 4), i) for x, (i, _) in zip(p, rows)])
    return len(rows)


# ---------------------------------------------------- scrambled past visits

def past_visits(out, db) -> List[str]:
    """Searched visits whose W3 FITS are still here and with no scrambled
    copy yet, in a fixed random order."""
    done = {p.stem for p in (Path(out) / DIR / SCRAMBLES).glob("*.json")}
    vs = [r[0] for r in db.execute("SELECT dir FROM visits WHERE status='done' ORDER BY dir")]
    vs = [v for v in vs if _key(v) not in done and next(Path(v).glob("*-w3-int-*.fits*"), None) is not None]
    random.Random(0).shuffle(vs)
    return vs


def _key(v) -> str:
    p = Path(v)
    return f"{p.parent.name}_{p.name}"


def scramble_past(out, vdir, threads: int = 8, backend: str = "numba", fetch_lock=None, log=print) -> Path:
    """A scrambled copy of searched visit ``vdir``, made as the search's own
    null calibration is (joint with W4: its twin, deleted after the search,
    is fetched again over one connection into a work directory and deleted
    after), its detections into ``OUT/rank/scrambles``."""
    from contextlib import nullcontext
    from neodetect.detector import DetectorConfig, attach_companion
    from neodetect.io import load_sequence
    from .download import download_visit
    from .query import FrameInfo
    out, V = Path(out), Path(vdir)
    key = _key(V)
    work = out / DIR / "work" / key
    w3 = work / V.parent.name / V.name
    w4 = work / V.parent.name.replace("_w3", "_w4") / V.name
    try:
        w3.mkdir(parents=True, exist_ok=True)
        for p in V.iterdir():
            if p.name.endswith(".fits.gz") or p.name in ("known.json", "visit.json"):
                q = w3 / p.name
                if not q.exists():
                    q.symlink_to(p)
        vj = json.loads((V / "visit.json").read_text())
        if vj["frames"][0]["table"] == "allsky":  # 4 bands: the W4 twin
            fr4 = [FrameInfo(**{**f, "band": 4, "corners": tuple(map(tuple, f.get("corners") or ()))})
                   for f in vj["frames"]]
            with fetch_lock or nullcontext():
                download_visit(fr4, w4, center=tuple(vj["center"]), size_deg=vj["size_deg"], workers=1)
            shutil.copy(V / "known.json", w4 / "known.json")  # the same exposures: the same asteroids to mask
        seq = load_sequence(str(w3))
        cfg = DetectorConfig(backend=backend, threads=threads, stack_rate_max=_stack_rate(out))
        attach_companion(seq, cfg)
        doc = {"visit": str(V), "joint": seq.companion is not None, "seed": SEED,
               "made": datetime.now().isoformat(timespec="seconds"), **scrambled_copy(seq, cfg)}
        dest = out / DIR / SCRAMBLES / f"{key}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        tmp.write_text(json.dumps(doc))
        tmp.replace(dest)
        return dest
    finally:
        shutil.rmtree(work, ignore_errors=True)


def scrambled_copy(seq, cfg, seed: int = SEED) -> dict:
    """One scrambled copy of ``seq`` as ``nullcal.self_calibrate`` makes it
    (thresholds, level, veto sites, ``copy_detections``) and its detections'
    image features (``image``, ``rankimg``) measured on the copy's own images."""
    from neodetect import nullcal
    from neodetect.detector import detect
    from neodetect.io import band_calibration
    bc = band_calibration(seq.frames[0], joint=seq.companion is not None) or {}
    res = detect(nullcal.scrambled(seq, np.random.default_rng(seed)), cfg)
    level = nullcal.null_level([[d["score"] for d in res.detections]])
    sites = nullcal.veto_sites([[(d["score"], d["n_frames_used"], d["ra_deg"], d["dec_deg"])
                                 for d in res.detections]], level)
    return {"thresholds": nullcal.thresholds(level, bc.get("ratios"), bc.get("floor")), "level": level,
            "veto_sites": sites.tolist(), "copy_detections": [[nullcal.compact(d) for d in res.detections]],
            "image": [rankimg.measure_all(res.reg, res.pre, res.detections)]}


def _stack_rate(out) -> float:
    """The campaign's fastest stacked motion (its searches' ``--stack-rate-max``)."""
    db = sqlite3.connect(f"file:{Path(out) / C.DB_NAME}?mode=ro", uri=True)
    try:
        r = db.execute("SELECT value FROM meta WHERE key='settings'").fetchone()
    finally:
        db.close()
    return float((json.loads(r[0]) if r else {}).get("stack_rate_max") or 0.25)


_FETCH = None


def _init(lock):
    global _FETCH
    _FETCH = lock
    try:
        os.nice(19)
    except OSError:
        pass


def _one(args):
    out, v, threads = args
    t = time.time()
    try:
        scramble_past(out, v, threads, fetch_lock=_FETCH)
        return v, time.time() - t, None
    except Exception as e:  # FITS deleted meanwhile, IRSA trouble: skip it
        return v, time.time() - t, f"{type(e).__name__}: {e}"


def collect_past(out, n: int = 300, workers: int = 2, threads: int = 8, log=print) -> int:
    """Scrambled copies of ``n`` past visits, ``workers`` processes at a
    time on the CPU at the lowest priority -- never the GPU, where another
    program makes the campaign yield and redo its searches -- with one
    download at a time; how many made. It runs beside the campaign and can
    be stopped any time: a visit half done is made again next time."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    out = Path(out)
    db = C.connect(out)
    todo = past_visits(out, db)[:n]
    db.close()
    log(f"rank: scrambled copies of {len(todo)} past visits, {workers} at a time")
    ctx = mp.get_context("fork")
    lock = ctx.Lock()
    made, t0 = 0, time.time()
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init, initargs=(lock,)) as ex:
        for k, (v, sec, err) in enumerate(ex.map(_one, [(out, v, threads) for v in todo]), 1):
            made += err is None
            log(f"rank: {k}/{len(todo)} {v}: " + (f"{sec:.0f} s" if err is None else f"skipped ({err})")
                + f"; {made} made in {(time.time() - t0) / 3600:.1f} h")
    return made
