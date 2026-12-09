"""Orbits from single-visit WISE arcs, by systematic ranging.

A WISE visit sees a mover for about a day: too short for Gauss's or
Laplace's method, since the distance barely shows in the path. Systematic
ranging (as in JPL's Scout or Find_Orb) instead tries a grid of topocentric
distances rho and radial speeds rho_dot at a reference time; at each grid
node the remaining four quantities (RA, Dec and their rates) are fitted to
the per-frame positions by least squares, so every node is a complete
orbit with a chi-square. Weighted by exp(-chi2/2), the nodes form a cloud
of possible orbits; its spread in a, e, i, q is what the arc can tell.

Positions are measured afresh on each frame the detection used (a Gaussian
PSF fit weighted by the uncertainty map, through the frame's own WCS), with
the spacecraft's heliocentric position from the frame header (``SUN2SC*``,
AU, equatorial J2000; ``MJD_OBS`` is UTC). Motion is two-body about the Sun,
with light time. Planetary perturbations over a day are far below the
astrometric noise except for close Earth approaches.

Nothing here talks to an outside service except :func:`jpl_elements`, which
sends an asteroid's number or designation to JPL's Small-Body Database to
fetch its catalogued orbit for comparison.
"""
from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
import warnings
from pathlib import Path
from typing import Optional

import numpy as np

GM = 2.959122082855911e-4  # Sun, AU^3/day^2
C_AU_DAY = 173.1446326846693
EPS = math.radians(23.43927944)  # J2000 obliquity: equatorial -> ecliptic
SBDB = "https://ssd-api.jpl.nasa.gov/sbdb.api"
SYS_FLOOR_ARCSEC = 0.25  # added in quadrature to each fitted position error


# ------------------------------------------------------------- astrometry

def _psf_fit(img, unc, bad, x0, y0, sigma, r=4):
    """Weighted fit of background + flux x Gaussian(sigma) near (x0, y0):
    (x, y, sx, sy, snr) in native px, or None."""
    from scipy.optimize import least_squares
    ny, nx = img.shape
    ix, iy = int(round(x0)), int(round(y0))
    if ix - r < 0 or iy - r < 0 or ix + r >= nx or iy + r >= ny:
        return None
    sl = (slice(iy - r, iy + r + 1), slice(ix - r, ix + r + 1))
    d, e, b = img[sl].astype(float), unc[sl].astype(float), bad[sl]
    ok = ~b & np.isfinite(d) & np.isfinite(e) & (e > 0)
    if ok.sum() < 0.7 * d.size:
        return None
    yy, xx = np.mgrid[iy - r:iy + r + 1, ix - r:ix + r + 1]
    xx, yy, d, w = xx[ok], yy[ok], d[ok], 1.0 / e[ok]

    def resid(p):
        x, y, f, c = p
        g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma * sigma)) / (2 * np.pi * sigma * sigma)
        return (d - c - f * g) * w

    c0 = float(np.median(d))
    f0 = max(float((d - c0).sum()), 1.0)
    try:
        s = least_squares(resid, [x0, y0, f0, c0], method="lm")
    except Exception:
        return None
    x, y, f, c = s.x
    if not s.success or f <= 0 or math.hypot(x - x0, y - y0) > 2.0:
        return None
    J = s.jac
    try:
        cov = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        return None
    dof = max(len(d) - 4, 1)
    cov *= max(float((s.fun ** 2).sum()) / dof, 1.0)  # inflate when the model fits worse than the noise
    sf = math.sqrt(cov[2, 2])
    return float(x), float(y), math.sqrt(cov[0, 0]), math.sqrt(cov[1, 1]), f / sf if sf > 0 else 0.0


def measure(visit_dir, det: dict, min_snr: float = 3.0, frames: Optional[dict] = None) -> list:
    """Per-frame astrometry of detection ``det`` (an entry of the visit's
    ``detections.json``) on the frames it used: dicts with mjd (UTC), ra,
    dec (deg), sig (arcsec, per axis), snr and obs (spacecraft heliocentric
    position, AU, equatorial). ``frames``: a cache, frame index -> Frame."""
    from neodetect.io import load_frame, default_psf_fwhm_arcsec
    paths = json.loads((Path(visit_dir) / "detections.json").read_text())["frames"]
    frames = {} if frames is None else frames
    out = []
    for fr in det["frames"]:
        if not fr.get("used"):
            continue
        k = fr["frame"]
        if k not in frames:
            path = _local(visit_dir, paths[k]["path"])
            if path is None:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                frames[k] = load_frame(path)
        f = frames[k]
        unc = f.unc if f.unc is not None else np.full(f.shape, np.nanstd(f.data), np.float32)
        scale = f.pixel_scale_arcsec
        sigma = default_psf_fwhm_arcsec(f) / 2.3548 / scale
        p = _psf_fit(f.data, unc, f.bad, fr["x_frame"], fr["y_frame"], sigma)
        if p is None or p[4] < min_snr:
            continue
        x, y, sx, sy, snr = p
        ra, dec = f.wcs.all_pix2world([x], [y], 0)
        h = f.header
        out.append({"frame": fr["frame"], "mjd": float(h["MJD_OBS"]), "ra": float(ra[0]),
                    "dec": float(dec[0]),
                    "sig": math.hypot(math.sqrt(sx * sy) * scale, SYS_FLOOR_ARCSEC), "snr": snr,
                    "obs": [float(h["SUN2SCX"]), float(h["SUN2SCY"]), float(h["SUN2SCZ"])]})
    return out


def _local(visit_dir, path) -> Optional[Path]:
    """A frame's file: as recorded, else by name in the visit directory (a
    copied visit); None once deleted."""
    p = Path(path)
    if p.exists():
        return p
    q = Path(visit_dir) / p.name
    return q if q.exists() else None


# --------------------------------------------------------------- dynamics

def _unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def _accel(r):
    return -GM * r / np.linalg.norm(r, axis=-1, keepdims=True) ** 3


def propagate(r0, v0, dts, step: float = 0.05):
    """Two-body positions and velocities at offsets ``dts`` (days, any
    sign) from states (N,3): arrays (N, len(dts), 3). RK4, both directions
    from t0."""
    dts = np.asarray(dts, float)
    N = r0.shape[0]
    R = np.empty((N, len(dts), 3))
    V = np.empty((N, len(dts), 3))
    for sgn in (1.0, -1.0):
        idx = [i for i in np.argsort(sgn * dts) if sgn * dts[i] >= 0] if sgn > 0 else \
              [i for i in np.argsort(sgn * dts) if dts[i] < 0]
        r, v, t = r0.copy(), v0.copy(), 0.0
        for i in idx:
            T = abs(dts[i])
            while t < T - 1e-12:
                h = min(step, T - t) * sgn
                k1v, k1r = _accel(r), v
                k2v, k2r = _accel(r + 0.5 * h * k1r), v + 0.5 * h * k1v
                k3v, k3r = _accel(r + 0.5 * h * k2r), v + 0.5 * h * k2v
                k4v, k4r = _accel(r + h * k3r), v + h * k3v
                r = r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
                v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
                t += abs(h)
            R[:, i], V[:, i] = r, v
    return R, V


def elements(r, v) -> dict:
    """Heliocentric ecliptic osculating a, e, i (deg), q from equatorial
    states (N,3)."""
    c, s = math.cos(EPS), math.sin(EPS)
    rot = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    r, v = r @ rot.T, v @ rot.T
    rn = np.linalg.norm(r, axis=1)
    v2 = (v * v).sum(1)
    hv = np.cross(r, v)
    hn = np.linalg.norm(hv, axis=1)
    en = v2 / 2 - GM / rn
    with np.errstate(divide="ignore", invalid="ignore"):
        a = -GM / (2 * en)
    evec = np.cross(v, hv) / GM - r / rn[:, None]
    e = np.linalg.norm(evec, axis=1)
    i = np.degrees(np.arccos(np.clip(hv[:, 2] / hn, -1, 1)))
    q = hn * hn / GM / (1 + e)
    # orientation: longitude of the ascending node, argument of perihelion,
    # true anomaly (deg)
    nv = np.stack([-hv[:, 1], hv[:, 0], np.zeros_like(hn)], -1)
    nn = np.linalg.norm(nv, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        node = np.degrees(np.arctan2(nv[:, 1], nv[:, 0])) % 360
        peri = np.degrees(np.arccos(np.clip((nv * evec).sum(1) / (nn * e), -1, 1)))
        peri = np.where(evec[:, 2] < 0, 360 - peri, peri)
        nu = np.degrees(np.arccos(np.clip((evec * r).sum(1) / (e * rn), -1, 1)))
        nu = np.where((r * v).sum(1) < 0, 360 - nu, nu)
    return {"a": a, "e": e, "i": i, "q": q, "node": node, "peri": peri, "nu": nu}


def samples(rg: dict, n: int = 30, seed: int = 0) -> list:
    """``n`` orbits drawn from a ranging cloud by weight, the most probable
    node first: rows of [a, e, i, node, peri, nu] (AU, deg) at its epoch."""
    w = rg["w"]
    if w.sum() <= 0:
        return []
    rng = np.random.default_rng(seed)
    idx = [int(np.argmax(w))] + list(rng.choice(len(w), n - 1, p=w / w.sum()))
    return [[round(float(rg[k][j]), 5) for k in ("a", "e", "i", "node", "peri", "nu")] for j in idx]


# ---------------------------------------------------------------- ranging

def _tdb_offset_days(mjd_utc: float) -> float:
    from astropy.time import Time
    t = Time(mjd_utc, format="mjd", scale="utc")
    return float(t.tdb.mjd - mjd_utc)


def _predict(state_ang, rho, rhod, u0_frame, O, Odot0, dts):
    """Predicted unit vectors (N, K, 3) for nodes with angular parameters
    ``state_ang`` (N,4: ra, dec rad; ra_dot, dec_dot rad/day) and rho,
    rho_dot (N,). O: observer positions (K,3); Odot0 its velocity at t0."""
    ra, dec, rad, decd = state_ang.T
    cd, sd, ca, sa = np.cos(dec), np.sin(dec), np.cos(ra), np.sin(ra)
    u = np.stack([cd * ca, cd * sa, sd], -1)
    du = np.stack([-cd * sa * rad - sd * ca * decd, cd * ca * rad - sd * sa * decd, cd * decd], -1)
    r0 = u0_frame + rho[:, None] * u
    v0 = Odot0 + rhod[:, None] * u + rho[:, None] * du
    R, V = propagate(r0, v0, dts)
    # light time: the object as it was rho/c earlier
    d = R - O[None]
    tau = np.linalg.norm(d, axis=-1, keepdims=True) / C_AU_DAY
    d = R - V * tau - O[None]
    return d / np.linalg.norm(d, axis=-1, keepdims=True), r0, v0


def _tangent_resid(pred, ra_obs, dec_obs, sig):
    """Residuals (N, 2K) in sigma units: predicted minus observed, in the
    tangent plane of each observation."""
    a, dl = np.radians(ra_obs), np.radians(dec_obs)
    e_ra = np.stack([-np.sin(a), np.cos(a), np.zeros_like(a)], -1)
    e_de = np.stack([-np.sin(dl) * np.cos(a), -np.sin(dl) * np.sin(a), np.cos(dl)], -1)
    x = (pred * e_ra[None]).sum(-1)
    y = (pred * e_de[None]).sum(-1)
    s = np.radians(sig / 3600.0)[None]
    return np.concatenate([x / s, y / s], axis=1)


def ranging(obs: list, n_rho: int = 200, n_rhod: int = 81, rho_min: float = 0.003,
            rho_max: float = 8.0, iters: int = 4) -> dict:
    """Systematic ranging on per-frame astrometry from :func:`measure`.
    Returns grid nodes with their chi2, weights and elements."""
    t = np.array([o["mjd"] for o in obs])
    t = t + _tdb_offset_days(float(t.mean()))
    t0 = float(t.mean())
    dts = t - t0
    ra = np.array([o["ra"] for o in obs])
    dec = np.array([o["dec"] for o in obs])
    sig = np.array([o["sig"] for o in obs])
    O = np.array([o["obs"] for o in obs])
    # observer at t0 and its velocity: a quadratic through the frames
    # (WISE's 95-minute orbit about Earth is sampled at about the same phase
    # every pass, so this is Earth's motion plus a near-constant offset).
    A = np.vander(dts, 3, increasing=True)
    coef, *_ = np.linalg.lstsq(A, O, rcond=None)
    O0, Od0 = coef[0], coef[1]
    # straight-line start for the angular parameters
    u = _unit(ra, dec)
    cu, *_ = np.linalg.lstsq(np.vander(dts, 2, increasing=True), u, rcond=None)
    u0 = cu[0] / np.linalg.norm(cu[0])
    du0 = cu[1] - u0 * (cu[1] @ u0)
    ra0, dec0 = math.atan2(u0[1], u0[0]), math.asin(u0[2])
    e_ra = np.array([-math.sin(ra0), math.cos(ra0), 0.0])
    e_de = np.array([-math.sin(dec0) * math.cos(ra0), -math.sin(dec0) * math.sin(ra0), math.cos(dec0)])
    rad0 = (du0 @ e_ra) / math.cos(dec0)
    decd0 = du0 @ e_de

    rho = np.geomspace(rho_min, rho_max, n_rho)
    # radial speed up to a little past the heliocentric escape speed, scaled
    # with distance for nearby objects
    vmax = 0.03  # AU/day ~ 52 km/s
    g = np.linspace(-1, 1, n_rhod)
    RH, RD = np.meshgrid(rho, g, indexing="ij")
    RD = RD * vmax
    RH, RD = RH.ravel(), RD.ravel()
    N = RH.size
    P = np.tile([ra0, dec0, rad0, decd0], (N, 1))
    scale = np.array([1e-6, 1e-6, 1e-5, 1e-5])
    for _ in range(iters):
        pred, _, _ = _predict(P, RH, RD, O0, O, Od0, dts)
        res = _tangent_resid(pred, ra, dec, sig)
        Jc = []
        for j in range(4):
            Pj = P.copy()
            Pj[:, j] += scale[j]
            pj, _, _ = _predict(Pj, RH, RD, O0, O, Od0, dts)
            Jc.append((_tangent_resid(pj, ra, dec, sig) - res) / scale[j])
        J = np.stack(Jc, -1)  # (N, 2K, 4)
        JtJ = np.einsum("nki,nkj->nij", J, J)
        Jtr = np.einsum("nki,nk->ni", J, res)
        try:
            step = np.linalg.solve(JtJ, -Jtr[..., None])[..., 0]
        except np.linalg.LinAlgError:
            step = np.zeros_like(P)
        P = P + step
    pred, r0, v0 = _predict(P, RH, RD, O0, O, Od0, dts)
    res = _tangent_resid(pred, ra, dec, sig)
    chi2 = (res ** 2).sum(1)
    el = elements(r0, v0)
    ok = np.isfinite(el["a"]) & (el["a"] > 0) & (el["e"] < 1)  # bound to the Sun
    # prior: uniform in rho and rho_dot (node weight = its rho cell width)
    drho = np.gradient(rho)
    prior = np.repeat(drho, n_rhod)
    chi_min = float(chi2[ok].min()) if ok.any() else math.inf
    dof = 2 * len(obs) - 4
    # a fit worse than the stated errors allow: widen them to match
    scale = max(1.0, chi_min / dof) if dof > 0 and math.isfinite(chi_min) else 1.0
    w = np.where(ok, prior * np.exp(-(chi2 - chi_min) / (2 * scale)), 0.0)
    if w.sum() > 0:
        w /= w.sum()
    return {"rho": RH, "rhod": RD, "chi2": chi2, "w": w, "chi2_min": chi_min, "chi2_scale": scale, "ok": ok,
            "shape": (n_rho, n_rhod), "dof": dof, "t0_tdb": t0, "obs0": O0, "r0": r0, "v0": v0, **el}


class PopulationPrior:
    """Prior density over (a, e, sin i) from a sample of real orbits (a
    Gaussian KDE in (log a, e, sin i)), mixed with a small flat share so an
    orbit unlike the sample is unlikely but not ruled out."""

    def __init__(self, a, e, i_deg, flat: float = 0.05):
        from scipy.stats import gaussian_kde
        a, e, i_deg = map(np.asarray, (a, e, i_deg))
        keep = (a > 0) & (e < 1) & (a < 100)
        self.kde = gaussian_kde(np.vstack([np.log(a[keep]), e[keep], np.sin(np.radians(i_deg[keep]))]))
        self.flat = flat

    def __call__(self, a, e, i_deg):
        x = np.vstack([np.log(np.clip(a, 1e-3, None)), e, np.sin(np.radians(i_deg))])
        # flat over log a in [ln 0.5, ln 6], e in [0, 1], sin i in [0, 1]
        flat = 1.0 / (math.log(12.0) * 1.0 * 1.0)
        return (1 - self.flat) * self.kde(x) + self.flat * flat


def reweight(rg: dict, prior) -> dict:
    """Weights under a prior density over (log a, e, sin i): the likelihood
    times the prior times the grid's local Jacobian |d(log a, e)/d(rho,
    rho_dot)| (which turns density per orbit into density per grid cell;
    inclination varies slowly across the grid and is left out of it)."""
    n_rho, n_rhod = rg["shape"]
    la = np.log(np.clip(rg["a"], 1e-6, None)).reshape(n_rho, n_rhod)
    e = rg["e"].reshape(n_rho, n_rhod)
    rho = rg["rho"].reshape(n_rho, n_rhod)[:, 0]
    rhod = rg["rhod"].reshape(n_rho, n_rhod)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        la_r, la_d = np.gradient(la, rho, rhod)
        e_r, e_d = np.gradient(e, rho, rhod)
    jac = np.abs(la_r * e_d - la_d * e_r).ravel()
    drho = np.repeat(np.gradient(rho), n_rhod)
    ok = rg["ok"] & np.isfinite(jac)
    m = np.where(ok)[0]
    p = np.zeros_like(rg["chi2"])
    if len(m):
        p[m] = prior(rg["a"][m], rg["e"][m], rg["i"][m])
    w = np.where(ok, np.exp(-(rg["chi2"] - rg["chi2_min"]) / (2 * rg.get("chi2_scale", 1.0))) * p * np.nan_to_num(jac) * drho, 0.0)
    if w.sum() > 0:
        w /= w.sum()
    return {**rg, "w": w}


def summarize(rg: dict) -> dict:
    """Weighted medians and 68% / 95% intervals of a, e, i, q, rho, and the
    probability of an NEO orbit (q < 1.3 AU)."""
    w = rg["w"]
    out = {"chi2_min": rg["chi2_min"], "dof": rg["dof"]}
    if w.sum() <= 0:
        return out
    for k in ("a", "e", "i", "q", "rho"):
        x = rg[k]
        m = w > 0
        o = np.argsort(x[m])
        cw = np.cumsum(w[m][o])
        xs = x[m][o]
        out[k] = {p: float(xs[np.searchsorted(cw, f)]) for p, f in
                  (("p2.5", 0.025), ("p16", 0.16), ("p50", 0.5), ("p84", 0.84), ("p97.5", 0.975))}
    out["p_neo"] = float(w[rg["q"] < 1.3].sum())
    rh = np.linalg.norm(rg["r0"], axis=1)
    m = w > 0
    o = np.argsort(rh[m])
    cw = np.cumsum(w[m][o])
    out["r_helio"] = {p: float(rh[m][o][np.searchsorted(cw, f)]) for p, f in
                      (("p2.5", 0.025), ("p16", 0.16), ("p50", 0.5), ("p84", 0.84), ("p97.5", 0.975))}
    return out


# ---------------------------------------------------------------- thermal
#
# W3 and W4 are the same exposures, so their flux ratio is free of the
# asteroid's rotation and of its size and distance from us: it is the
# colour of its thermal emission, which mostly depends on its distance from
# the Sun. The model is NEATM (Harris 1998): a sphere in instantaneous
# equilibrium, no night-side emission, subsolar temperature
#     T_ss = [(1 - A) S / (eta eps sigma r^2)]^(1/4),
# seen at phase angle alpha. The beaming parameter eta is unknown per object;
# it is marginalized over a log-normal prior centred on Mainzer et al.'s
# (2011, NEOWISE NEOs) eta = 0.79 + 0.011 alpha[deg], width 0.25 in ln eta.
# Monochromatic fluxes at the bands' wavelengths for red (thermal) sources:
# W3 11.56 um, W4 22.8 um (Wright et al. 2010; Brown et al. 2014 for W4),
# plus a THERMAL_SYS_FRAC calibration allowance on the ratio until it is
# calibrated on catalogued asteroids (``ratio_scale``).

W3_UM, W4_UM = 11.56, 22.8
F0_JY = {"3": 31.674, "4": 8.363}  # Vega zero-magnitude flux densities
BOND_A, EMISSIVITY = 0.03, 0.9
T1AU = (1361.0 / 5.670374e-8) ** 0.25  # 393.6 K
# Catalogue fluxes of sources with rising mid-IR spectra are high by ~8% in
# W3 and low by ~8% in W4 (Wright et al. 2010, the red-blue calibration
# discrepancy): their ratio, F3/F4, comes out x 0.92 / 1.08. Checked on 5
# catalogued main-belt asteroids in one visit (r226.623-24.978 20100210):
# measured / NEATM = 0.80-0.97 without it.
RED_SOURCE = 0.92 / 1.08
THERMAL_SYS_FRAC = 0.10
ETA_SIG_LN = 0.25
_NEATM = None


def _planck_nu(lam_um, T):
    """B_nu up to a constant, for wavelength(s) in microns and temperature(s) K."""
    x = 14387.77 / (lam_um * np.maximum(T, 1e-3))
    with np.errstate(over="ignore"):
        return np.where(T > 0, 1.0 / (lam_um ** 3 * np.expm1(np.minimum(x, 700.0))), 0.0)


def _neatm_table():
    """ln(F_W3/F_W4) on a grid of ln T_ss x phase angle."""
    global _NEATM
    if _NEATM is None:
        lnT = np.linspace(math.log(60.0), math.log(900.0), 90)
        alph = np.radians(np.linspace(0.0, 150.0, 31))
        th = np.radians(np.linspace(0.75, 179.25, 120))  # colatitude from the subsolar point
        ph = np.radians(np.linspace(1.5, 358.5, 120))
        TH, PH = np.meshgrid(th, ph, indexing="ij")
        n = np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], -1)
        dA = np.sin(TH)
        cos_sun = np.clip(n[..., 2], 0.0, None)
        out = np.empty((len(lnT), len(alph)))
        for j, a in enumerate(alph):
            o = np.array([math.sin(a), 0.0, math.cos(a)])
            mu = np.clip(n @ o, 0.0, None) * dA * (cos_sun > 0)
            for k, lt in enumerate(lnT):
                T = math.exp(lt) * cos_sun ** 0.25
                out[k, j] = math.log((_planck_nu(W3_UM, T) * mu).sum() / (_planck_nu(W4_UM, T) * mu).sum())
        from scipy.interpolate import RegularGridInterpolator
        _NEATM = RegularGridInterpolator((lnT, alph), out, bounds_error=False, fill_value=None)
    return _NEATM


def thermal_ratio(r_au, alpha_rad, eta):
    """Model F_nu(W3) / F_nu(W4) (NEATM)."""
    T = T1AU * ((1 - BOND_A) / (np.asarray(eta) * EMISSIVITY)) ** 0.25 / np.sqrt(np.asarray(r_au))
    lt = np.log(T)
    a = np.broadcast_to(alpha_rad, np.shape(lt))
    return np.exp(_neatm_table()(np.stack([lt, a], -1)))


def to_jy(mag, band) -> float:
    return F0_JY[str(band).lstrip("Ww")] * 10 ** (-0.4 * mag)


def thermal_likelihood(rg: dict, w3: tuple, w4: tuple, ratio_scale: float = 1.0) -> np.ndarray:
    """Likelihood per ranging node of the W4 flux given the W3 flux.
    ``w3``, ``w4``: (flux, error) in Jy. The W4 flux is compared in linear
    units (so a faint or undetected W4 counts properly), with the W3
    error and the calibration allowance carried into the model's spread."""
    f3, e3 = w3
    f4, e4 = w4
    O0 = rg["obs0"]
    r = rg["r0"]
    rn = np.linalg.norm(r, axis=1)
    to_obs = O0[None] - r
    cosa = (-r * to_obs).sum(1) / (rn * np.linalg.norm(to_obs, axis=1))
    alpha = np.arccos(np.clip(cosa, -1, 1))
    eta_med = 0.79 + 0.011 * np.degrees(alpha)
    zs = np.linspace(-2.5, 2.5, 11)
    pz = np.exp(-zs ** 2 / 2)
    pz /= pz.sum()
    L = np.zeros(len(rn))
    rel = math.hypot(e3 / f3 if f3 > 0 else 1.0, THERMAL_SYS_FRAC)
    for z, p in zip(zs, pz):
        eta = eta_med * math.exp(ETA_SIG_LN * z)
        m4 = f3 / (ratio_scale * RED_SOURCE * thermal_ratio(rn, alpha, eta))
        var = e4 ** 2 + (m4 * rel) ** 2
        L += p * np.exp(-(f4 - m4) ** 2 / (2 * var)) / np.sqrt(var)
    return L


def apply_likelihood(rg: dict, L: np.ndarray) -> dict:
    """Weights times an extra likelihood per node (renormalized)."""
    w = rg["w"] * L
    s = w.sum()
    return {**rg, "w": w / s if s > 0 else rg["w"]}


# ------------------------------------------------------------------ truth

def jpl_elements(key, cache: Optional[dict] = None) -> Optional[dict]:
    """Catalogued osculating a, e, i, q (and epoch) from JPL's Small-Body
    Database; sends only the number or designation."""
    key = str(key).strip()
    if cache is not None and key in cache:
        return cache[key]
    try:
        url = f"{SBDB}?{urllib.parse.urlencode({'sstr': key})}"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "NEOfind"}),
                                    timeout=30) as r:
            doc = json.loads(r.read().decode())
        orb = doc["orbit"]
        el = {e["name"]: e["value"] for e in orb["elements"]}
        info = {"a": float(el["a"]), "e": float(el["e"]), "i": float(el["i"]), "q": float(el["q"]),
                "epoch": orb.get("epoch"), "class": (doc["object"].get("orbit_class") or {}).get("code"),
                "name": doc["object"]["fullname"]}
    except Exception:
        return None
    if cache is not None:
        cache[key] = info
    return info


# --------------------------------------------------------------- per visit

PRIOR_NAME = "orbit_prior.json"


def load_prior(path) -> Optional["PopulationPrior"]:
    """The population prior from ``orbit_prior.json`` ({"orbits": [[a, e,
    i_deg], ...]}), or None."""
    p = Path(path) if path else None
    if p is None or not p.exists():
        return None
    o = np.array(json.loads(p.read_text())["orbits"], float)
    return PopulationPrior(o[:, 0], o[:, 1], o[:, 2]) if len(o) >= 50 else None


def _round(x, nd=4):
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    return round(x, nd) if isinstance(x, float) else x


def fit_detection(d: dict, astrometry: list, frames_meta: list, prior=None, ratio_scale: float = 1.0) -> dict:
    """Orbit summaries of one detection from its saved astrometry: "flat"
    (uniform in distance and radial speed), "population" (with ``prior``),
    each also "+thermal" when the W4 flux is known. Also the W3/W4 fluxes
    used (Jy)."""
    return fit_obs(d, [{**o, "obs": frames_meta[o["frame"]]["sun2sc"]} for o in astrometry], prior, ratio_scale)


def fit_obs(d: dict, obs: list, prior=None, ratio_scale: float = 1.0) -> dict:
    """:func:`fit_detection` on positions with their spacecraft positions
    (``obs``) already attached; ``d`` gives the W3/W4 fluxes."""
    rg = ranging(obs)
    out = {"n_obs": len(obs), "chi2_min": round(rg["chi2_min"], 2), "dof": rg["dof"],
           "arc_h": round((max(o["mjd"] for o in obs) - min(o["mjd"] for o in obs)) * 24, 2),
           "t0_tdb": round(rg["t0_tdb"], 6), "flat": _round(summarize(rg)), "samples": {"flat": samples(rg)}}
    variants = {"flat": rg}
    if prior is not None:
        variants["population"] = reweight(rg, prior)
        out["population"] = _round(summarize(variants["population"]))
        out["samples"]["population"] = samples(variants["population"])
    p4 = d.get("w4_phot") or {}
    if d.get("mag") is not None and p4.get("flux") and p4.get("flux_err") and p4.get("magzp") is not None:
        f3 = to_jy(d["mag"], "3")
        e3 = f3 * (d.get("flux_err") / d["flux"] if d.get("flux_err") and d.get("flux") else 0.1)
        jy_per_dn = F0_JY["4"] * 10 ** (-0.4 * p4["magzp"])
        f4, e4 = p4["flux"] * jy_per_dn, p4["flux_err"] * jy_per_dn
        out["thermal"] = {"w3_jy": round(f3, 5), "w3_err_jy": round(e3, 5), "w4_jy": round(f4, 5),
                          "w4_err_jy": round(e4, 5), "ratio_scale": ratio_scale}
        L = thermal_likelihood(rg, (f3, e3), (f4, e4), ratio_scale)
        for k, v in list(variants.items()):
            vt = apply_likelihood(v, L)
            out[k + "+thermal"] = _round(summarize(vt))
            out["samples"][k + "+thermal"] = samples(vt)
    return out


def orbit_visit(visit_dir, prior=None, min_obs: int = 4, log=print) -> dict:
    """Save what orbit determination needs before the visit's FITS go, and
    fit orbits: in ``detections.json``, each frame's spacecraft position
    (``sun2sc``, ``erth2sc``: AU, equatorial; from the header), each
    detected track's per-frame ``astrometry`` (kept if the FITS are already
    gone), and an ``orbit`` summary (:func:`fit_detection`) for each with
    >= ``min_obs`` positions -- catalogued ones too, as a running check of
    the fits and of the thermal model against their known orbits. Counts."""
    path = Path(visit_dir) / "detections.json"
    doc = json.loads(path.read_text())
    meta = doc["frames"]
    cache = {}
    n = {"measured": 0, "fitted": 0, "thermal": 0, "failed": 0}
    for k, fm in enumerate(meta):
        if "sun2sc" in fm:
            continue
        p = _local(visit_dir, fm["path"])
        if p is None:
            continue
        from astropy.io import fits
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            h = fits.getheader(p)
        if "SUN2SCX" in h:
            fm["sun2sc"] = [float(h["SUN2SCX"]), float(h["SUN2SCY"]), float(h["SUN2SCZ"])]
            fm["erth2sc"] = [float(h["ERTH2SCX"]), float(h["ERTH2SCY"]), float(h["ERTH2SCZ"])]
    for i, d in enumerate(doc["detections"]):
        if not d.get("detected"):
            continue
        try:
            if not d.get("astrometry"):
                a = measure(visit_dir, d, frames=cache)
                if a:
                    d["astrometry"] = [_round({kk: o[kk] for kk in ("frame", "mjd", "ra", "dec", "sig", "snr")}, 8)
                                       for o in a]
                    n["measured"] += 1
            ast = d.get("astrometry") or []
            if len(ast) < min_obs or any("sun2sc" not in meta[o["frame"]] for o in ast):
                continue
            d["orbit"] = fit_detection(d, ast, meta, prior)
            d.pop("orbit_single", None)  # a repeats fit is made again after (``orbit_group``)
            n["fitted"] += 1
            n["thermal"] += "thermal" in d["orbit"]
        except Exception as e:  # one track's failure costs only its orbit
            n["failed"] += 1
            log(f"orbit: detection {i}: {e!r}")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(path)
    log(f"orbit on {visit_dir}: {n}")
    return n



def exposure_key(path: str) -> str:
    """The WISE exposure a frame file is ("06345b135" from
    "06345b135-w3-int-1b.fits.gz"): neighbouring visits share exposures."""
    return Path(path).name.split("-")[0]


def group_key(fit: dict) -> Optional[str]:
    """The same for every member's copy of one repeats fit; None for a fit of one."""
    g = (fit or {}).get("group")
    return f"{g['members'][0][0]}#{g['members'][0][1]}" if g else None


def orbit_group(members, prior=None, min_obs: int = 4, log=print) -> Optional[dict]:
    """One orbit from every detection of one object (``members``: [(visit
    dir, detection index)], the repeats of :mod:`neowise.repeats`), written
    into each member's ``detections.json`` as its ``orbit`` (its own fit
    kept as ``orbit_single``). A position measured on an exposure two
    visits share counts once (the one with the smaller error). The fluxes
    for the thermal constraint are the strongest member's. The fit, or
    None when the members add nothing to a fit of one (fewer than two of
    them with positions, or too few positions)."""
    docs, best, by_exp, used = {}, None, {}, []
    for vd, i in members:
        vd = str(vd)
        try:
            doc = docs.get(vd) or json.loads((Path(vd) / "detections.json").read_text())
        except (OSError, ValueError):
            continue
        docs[vd] = doc
        if i >= len(doc["detections"]):
            continue
        d, meta = doc["detections"][i], doc["frames"]
        ast = [o for o in d.get("astrometry") or [] if o["frame"] < len(meta) and "sun2sc" in meta[o["frame"]]]
        if not ast:
            continue
        used.append((vd, i))
        if best is None or d["score"] > best["score"]:
            best = d
        for o in ast:
            key = exposure_key(meta[o["frame"]]["path"])
            if key not in by_exp or o["sig"] < by_exp[key]["sig"]:
                by_exp[key] = {**o, "obs": meta[o["frame"]]["sun2sc"]}
    if len(used) < 2 or len(by_exp) < min_obs:
        return None
    obs = sorted(by_exp.values(), key=lambda o: o["mjd"])
    fit = fit_obs(best, obs, prior)
    fit["group"] = {"members": [[vd, i] for vd, i in used], "n_exposures": len(obs),
                    "n_positions": sum(len(docs[vd]["detections"][i].get("astrometry") or []) for vd, i in used)}
    for vd, doc in docs.items():
        mine = [i for v, i in used if v == vd]
        for i in mine:
            d = doc["detections"][i]
            if d.get("orbit") and "group" not in d["orbit"]:
                d["orbit_single"] = d["orbit"]
            d["orbit"] = fit
        if mine:
            path = Path(vd) / "detections.json"
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(doc, indent=1))
            tmp.replace(path)
    log(f"orbit of {len(used)} repeats: {len(obs)} exposures over {fit['arc_h']} h, chi2/dof "
        f"{fit['chi2_min']}/{fit['dof']}")
    return fit

ELEMENTS_CACHE = "orbit_elements_cache.json"


def build_prior(out, max_new: Optional[int] = None, pause: float = 0.5, log=print) -> int:
    """Write ``orbit_prior.json`` in campaign directory ``out``: the
    catalogued (a, e, i) of every catalogued asteroid the campaign has
    detected, from JPL's Small-Body Database (only numbers or designations
    are sent; answers cached in ``orbit_elements_cache.json``). At most
    ``max_new`` new queries. Number of orbits written."""
    import time
    out = Path(out)
    cpath = out / ELEMENTS_CACHE
    cache = json.loads(cpath.read_text()) if cpath.exists() else {}
    ids = set()
    for p in sorted((out / "data").glob("*/*/detections.json")):
        try:
            ids |= {str(d["known_id"]) for d in json.loads(p.read_text())["detections"]
                    if d.get("detected") and d.get("known_id") is not None}
        except (OSError, ValueError, KeyError):
            continue
    new = 0
    for i in sorted(ids - set(cache)):
        if max_new is not None and new >= max_new:
            break
        if jpl_elements(i, cache) is not None:
            new += 1
        time.sleep(pause)
        if new % 50 == 0:
            cpath.write_text(json.dumps(cache))
    cpath.write_text(json.dumps(cache))
    orbits = [[v["a"], v["e"], v["i"]] for k, v in cache.items() if k in ids and v]
    doc = {"source": "JPL Small-Body Database osculating elements of the catalogued asteroids this "
                     "campaign detected", "made": time.strftime("%Y-%m-%d %H:%M"), "orbits": orbits}
    tmp = out / (PRIOR_NAME + ".tmp")
    tmp.write_text(json.dumps(doc))
    tmp.replace(out / PRIOR_NAME)
    log(f"orbit prior: {len(orbits)} orbits ({new} newly fetched) -> {out / PRIOR_NAME}")
    return len(orbits)


def check_known(out, log=print) -> dict:
    """How the campaign's orbits of catalogued asteroids compare with their
    catalogued ones (``orbit_elements_cache.json``, from ``orbit-prior``),
    per variant: median |median - truth| of a, e, i and the share of truths
    inside the 68% and 95% ranges; P(NEO) of non-NEOs. And the thermal
    model's calibration: measured W3/W4 ratio over the NEATM ratio at the
    asteroid's true distance (SkyBoT's), the median of which is the
    ``ratio_scale`` to use."""
    out = Path(out)
    cpath = out / ELEMENTS_CACHE
    truth = json.loads(cpath.read_text()) if cpath.exists() else {}
    rows, ratios, seen = [], [], set()
    for p in sorted((out / "data").glob("*/*/detections.json")):
        try:
            doc = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        kn = None
        for d in doc["detections"]:
            t = truth.get(str(d.get("known_id")))
            o = d.get("orbit")
            if not (d.get("detected") and t and o):
                continue
            g = group_key(o)
            if g is not None and g in seen:  # one fit of repeats: counted once
                continue
            seen.add(g)
            rows.append((t, o))
            th = o.get("thermal")
            if th and th["w4_jy"] > 3 * th["w4_err_jy"]:
                if kn is None:
                    kp = p.parent / "known.json"
                    kn = {str(a["id"]): a for a in json.loads(kp.read_text())["asteroids"]} if kp.exists() else {}
                a = kn.get(str(d["known_id"]))
                ast = d.get("astrometry") or []
                fm = doc["frames"]
                if not a or not a.get("dist_au") or not ast or "sun2sc" not in fm[ast[0]["frame"]]:
                    continue
                O = np.array(fm[ast[len(ast) // 2]["frame"]]["sun2sc"])
                u = _unit(ast[len(ast) // 2]["ra"], ast[len(ast) // 2]["dec"])
                r = O + a["dist_au"] * u
                rn = float(np.linalg.norm(r))
                alpha = math.acos(float(-r @ (O - r)) / (rn * float(np.linalg.norm(O - r))))
                model = RED_SOURCE * float(np.ravel(thermal_ratio(np.array([rn]), alpha,
                                                                  0.79 + 0.011 * math.degrees(alpha)))[0])
                ratios.append((th["w3_jy"] / th["w4_jy"]) / model)
    res = {"n": len(rows)}
    for v in ("flat", "flat+thermal", "population", "population+thermal"):
        R = [(t, o[v]) for t, o in rows if "a" in (o.get(v) or {})]
        if not R:
            continue
        q = {"n": len(R)}
        for k in ("a", "e", "i"):
            q[k] = {"median_err": float(np.median([abs(s[k]["p50"] - t[k]) for t, s in R])),
                    "in68": float(np.mean([s[k]["p16"] <= t[k] <= s[k]["p84"] for t, s in R])),
                    "in95": float(np.mean([s[k]["p2.5"] <= t[k] <= s[k]["p97.5"] for t, s in R]))}
        non = [s["p_neo"] for t, s in R if t["q"] >= 1.3]
        q["non_neo_p_neo_gt_0.5"] = float(np.mean([x > 0.5 for x in non])) if non else None
        q["neos"] = [(t["name"], round(s["p_neo"], 2)) for t, s in R if t["q"] < 1.3]
        res[v] = q
    if ratios:
        res["thermal_ratio_scale"] = {"n": len(ratios), "median": float(np.median(ratios)),
                                      "p16": float(np.percentile(ratios, 16)), "p84": float(np.percentile(ratios, 84))}
    log(json.dumps(res, indent=1))
    return res
