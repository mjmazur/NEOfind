"""End-to-end pipeline: register -> static-sky subtraction -> two seeding
paths (detection linking; shift-and-stack) -> triage -> exact robust track
fit -> vetting -> detections."""

import math
import time
from dataclasses import asdict, dataclass, field, replace
from typing import List, Optional

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

from .io import (Sequence, default_aperture_correction, default_aperture_ee, default_thresholds,
                 default_centroid_offset, default_skip_crowded, world2pix)
from .linking import link
from .preprocess import Preprocessed, preprocess
from .register import Registered, _static_sky, register
from .shiftstack import shift_and_stack
from .sources import find_sources
from .photometry import aperture_correction
from .parallel import parallel_map
from .trackfit import Track, TrackEvaluator, TrackScore, robust_combine


CPU_STACK_RATE_MAX = 0.25  # deg/day
GPU_STACK_RATE_MAX = 3.0


@dataclass
class DetectorConfig:
    # Sky region (ra_deg, dec_deg, size_deg) to search; None = union of frames.
    region: Optional[tuple] = None
    ref_frame: Optional[int] = None  # grid orientation/zero point; None = middle frame

    # Linking path: single-frame peaks >= peak_threshold, rates in deg/day.
    link: bool = True
    peak_threshold: float = 4.0
    max_peaks_per_frame: int = 3000
    link_rate_max: float = 10.0
    min_detections: int = 3
    link_sigma_pos_px: float = 0.5

    # Shift-and-stack path (the expensive one; rates in deg/day).
    stack: bool = True
    stack_rate_min: float = 0.0
    # None: the backend's default -- GPU_STACK_RATE_MAX on the CuPy (GPU)
    # backend, CPU_STACK_RATE_MAX otherwise. The grid grows with the square
    # of the rate (3 deg/day: ~150x the velocities of 0.25), which only a GPU
    # makes routine; faster movers are otherwise found by linking alone,
    # which needs a >= peak_threshold peak in >= 3 frames.
    stack_rate_max: Optional[float] = None
    stack_threshold: float = 6.0
    stack_zclip: float = 4.0
    stack_step_px: float = 1.0
    backend: str = "auto"

    # Track fit and vetting.
    n_refine: int = 2000  # seeds refined, best first (crowded real fields exceed 400)
    min_frames: int = 3
    clip_sigma: float = 4.0
    frac_tol: float = 0.35  # max fractional flux variation between frames (~0.3 mag)
    stationary_fwhm: float = 2.0  # search no slower than this many PSF FWHM over the span
    # Reject candidates whose path moves less than this many FWHM over the
    # visit (largest separation of its positions at the frame times, so a
    # curved path can't pass on its speed at t_ref). On real NEOWISE the top
    # scrambled-copy false tracks after the artifact veto were slow tracks on
    # bright-star residuals moving 2.9-3.7 FWHM over a 33 h visit (0.003-0.005
    # deg/day); the slowest of 87 known asteroids in those visits moved 0.084.
    min_path_fwhm: float = 4.0
    min_consistency_p: float = 1e-3  # reject tracks whose per-frame fluxes disagree
    # Reject tracks lying on bright-star subtraction residuals in every frame
    # they use: each used frame's flux error > star_noise_factor x the frame's
    # blank-sky error, with more extra variance than the track's own photon
    # noise could add (> star_noise_k x flux, grid flux units; a bright
    # asteroid's own noise is ~0.4 x flux on WISE W1). On real NEOWISE this
    # removed 24% of scrambled-copy and 28% of other false tracks >= 9 and
    # none of 679 injected-asteroid detections, nor Oceana or Lachesis (whose
    # own noise makes them 2.6x the blank-sky error); a v012 false track
    # (W1 12.5 from three star residuals) had 7.7x. 0 = off.
    star_noise_factor: float = 2.0
    star_noise_k: float = 2.0
    # Reject tracks whose score rests on one frame: without the strongest
    # frame less than single_frame_max_frac of the score is left and that
    # rest is below single_frame_min_rest (a single-frame event plus frames
    # of little weight, e.g. on bright stars: a 17.9 4-frame null on real
    # NEOWISE kept 6.2). Real asteroids keep 0.66-0.97 (n equal frames:
    # sqrt((n-1)/n)); on real_v1 + real_v2 this removed 30% of false tracks
    # >= 9 and none of 680 injected-asteroid detections. 0 = off.
    single_frame_max_frac: float = 0.6
    single_frame_min_rest: float = 8.0
    # Reject tracks with >= static_source_frac of their used frames on a
    # static source (the frames' median sky above static_source_z x the
    # single-frame noise within 1 px): in crowded fields slow false tracks
    # thread faint, partly variable stars. Held out over 30 real NEOWISE
    # visits (per-visit thresholds, recalibrated): false rate unchanged
    # (0.067 per copy), completeness at W1 15.5-16 0.65 -> 0.77 off the
    # Galactic plane and 0.15 -> 0.24 in it; 2 of 586 injected asteroids
    # lost (dense plane fields, where most positions lie on some star).
    # 0 = off.
    static_source_frac: float = 0.75
    static_source_z: float = 3.0
    # Crowded fields: when >= crowded_frac of the covered sky lies within
    # 1 px of a static source (as above), the visit is flagged ``crowded``
    # in the stats, and with skip_crowded the search is skipped. Over 30
    # real NEOWISE visits the fraction was <= 0.34 wherever injected W1
    # 14.5-15.5 asteroids were found reliably and >= 0.54 in the five
    # Galactic bulge/plane fields where null levels reached 9.4-14.8 and
    # completeness collapsed. 0 = off. skip_crowded None = the instrument's
    # default (``io.default_skip_crowded``: on for real WISE, where a
    # crowded visit took 1.5-3.5 h per run and found almost nothing).
    # Joint matched filter with a companion band of the same exposures
    # (``attach_companion``): "auto" = the instrument's (W4 for real W3,
    # ``io.REAL_WISE_CAL``), "" = off, or a band ("4"); joint_ratio overrides
    # the companion/primary flux ratio c (grid units).
    joint_band: str = "auto"
    joint_ratio: Optional[float] = None
    crowded_frac: float = 0.45
    skip_crowded: Optional[bool] = None
    # Reject extended tracks: the frame-combined flux fitted with a Gaussian
    # extended_k x the PSF sigma, over the PSF-fit flux, above extended_max
    # (a point source gives 2k^2/(1+k^2) = 1.6 for a Gaussian PSF, ~1.7 for
    # WISE's). Bright-star ghosts and halos drift slowly through dense
    # fields and set the top false tracks there (17.0 on a Cassiopeia
    # copy). Measured offline on 150 real NEOWISE runs (M4h detections):
    # 1012 injected/known asteroid tracks <= 2.11, while 53% of
    # scrambled-copy tracks >= 9 were above 2.2. Full rerun (M4m), held
    # out over 30 visits with static-source vetting: false rate unchanged
    # (0.067 per copy), completeness at W1 16 0.31 -> 0.41 off the plane
    # and 0.02 -> 0.07 in it; real_v3 (11 plane fields) no false tracks in
    # 45 copies (4 before); simulated sweeps identical. 0 = off.
    extended_max: float = 2.2
    extended_k: float = 2.0
    # Frames where a candidate passes within this many PSF FWHM of a stronger
    # candidate are released (``_release_shared_frames``). 2 px covered-only
    # (M2-M4) left 1/3 of the unmatched detections in real_v1/real_v2
    # injected runs; 1.5 FWHM removed them at no completeness cost.
    release_fwhm: float = 1.5
    # Path curvature fitted in refinement, bound per axis by
    # max(accel_max, accel_per_rate * rate, accel_per_rate2 * rate^2) in
    # arcsec/day^2 (rate in deg/day;
    # accel_max 0 = straight tracks). Seen from Earth, curvature comes mostly
    # from the observer's acceleration toward the Sun divided by the distance,
    # as the rate does from relative velocity: main-belt asteroids show
    # ~15"/day^2 at ~0.2 deg/day, |a|/rate 40-120 (``trackfit``).
    accel_max_arcsec_day2: float = 60.0
    accel_per_rate: float = 150.0
    # Close objects: the rate itself changes as the distance does, curving
    # the path by ~2 (v_r / v_perp) rate^2 -- up to ~1000"/day^2 at 1.7
    # deg/day for injected NEOs at 0.2 AU closing at 30 km/s. With v_r /
    # v_perp up to ~4 that is <= accel_per_rate2 * rate^2 (rate in deg/day).
    accel_per_rate2: float = 500.0
    # Tracks using fewer frames are fitted straight: with 3 frames the six
    # path parameters pass through any 3 points, and curved 3-frame chance
    # alignments of artifacts set the M4 false-alarm tail on simulations
    # (9 of 11 null candidates >= 9, all with 85-1270"/day^2). Over 3
    # consecutive frames real curvature is ~1 px (a 1.7 deg/day NEO: 38.2
    # straight vs 40.3 curved).
    accel_min_frames: int = 4
    # Linker: allow for close-object curvature when matching to a pair's
    # chord and seed 3-4-detection tracklets curved (``linking``), only
    # between detections of z >= link_curve_min_z. Without that gate it
    # raised scrambled-copy false tracks (fast, curved chance alignments of
    # faint peaks: 8.6 -> 11.4 in v012) and netted nothing once the fast
    # class's thresholds were raised to compensate; with it (and the
    # path-aware tracklet dedupe in ``link``), on 15 scrambled copies and 15
    # real_v2 injected runs: no extra false tracks, fast movers 49 -> 51 of
    # 97, nothing lost.
    link_curvature: bool = True
    link_curve_min_z: float = 7.0
    # Straight refit of < accel_min_frames tracks: also try it on the curved
    # fit's own frames, and keep the better consistent fit (a W1 14.1
    # 1.06 deg/day mover on 3 frames failed consistency on a 4th frame the
    # straight line reached; no change on scrambled copies).
    straight_refit_fixed_frames: bool = True
    # ... unless every straight refit fails consistency and the curved fit
    # is strong and physical: every used frame z >= keep_curved_min_z,
    # curvature within the linker's bound (accel_per_rate2 x rate^2), and
    # consistent fluxes. NEOs a few tenths of an AU away curve by several
    # arcsec over three frames from WISE's orbital parallax (a W1 13.7
    # 1.02 deg/day mover at 0.29 AU: 4" off a straight line, z 42-44 on 3
    # frames, curved score 77, straight p = 0, so it was dropped).
    keep_strong_curved: bool = True
    # On M4l, kept curved tracks matching injected asteroids had their
    # weakest frame at z 8.2-43.6, the four in scrambled copies at 7.1-8.3
    # (fast curved chance alignments of three peaks): z >= 9 keeps 7 of the
    # 10 recoveries and none of the false tracks.
    keep_curved_min_z: float = 9.0

    # Repeat the cosmic-ray tests with the static sky subtracted (``register``):
    # a hit on a star is as broad as the star in the first pass.
    sharp_second_pass: bool = True
    # In the same pass, mask long thin features (scattered-light streaks from
    # bright stars beyond a cutout edge, satellite trails; ``cosmics.streak_mask``).
    mask_streaks: bool = True

    # Deflate weights where a frame's local SNR scatter exceeds the noise
    # model (scattered light, crowded-field edges; ``preprocess``); 0 = off.
    local_noise_px: int = 31

    # Photometry: scale Gaussian-fit fluxes to total flux using stars (see
    # ``photometry``); aperture_ee None = instrument default (io).
    aperture_correction: bool = True
    aperture_ee: Optional[float] = None
    # Astrometry: (dx, dy) native px subtracted from Gaussian-fit positions
    # in every frame; None = instrument default (``io.default_centroid_offset``).
    centroid_offset: Optional[tuple] = None

    # Coherent-score thresholds: the operating point, by how many frames a
    # track uses. Short tracks need more: three or four single-frame artifacts
    # (cosmic rays that look PSF-like) align by chance far more often than
    # five or more. Calibrate on asteroid-free runs with ``neodetect
    # evaluate``. Candidates above ``report_threshold`` are kept for diagnostics.
    # Defaults: simulated WISE W1 (sims/sweeps/wise_v1, final M4 detector,
    # 72 null runs, 0.04 false per run). With ``instrument_thresholds`` an
    # instrument's own calibration replaces them (``io.default_thresholds``:
    # real NEOWISE W1 10.0 / 9.25 / 10.25).
    detect_threshold: float = 8.75  # tracks using >= 5 frames
    detect_threshold_4: float = 9.25
    detect_threshold_3: float = 9.0
    instrument_thresholds: bool = True
    report_threshold: float = 5.0

    threads: int = 0  # 0 = all cores

    def threshold_for(self, n_frames: int) -> float:
        if n_frames <= 3:
            return self.detect_threshold_3
        if n_frames == 4:
            return self.detect_threshold_4
        return self.detect_threshold

    def to_dict(self):
        return asdict(self)


@dataclass
class DetectionResult:
    detections: List[dict]
    config: dict
    stats: dict
    reg: Optional[Registered] = field(default=None, repr=False)
    pre: Optional[Preprocessed] = field(default=None, repr=False)
    evaluator: Optional[TrackEvaluator] = field(default=None, repr=False)
    t_ref: float = 0.0
    extended: List[dict] = field(default_factory=list)  # tracks the extended cut dropped (``_extended_list``)

    def to_dict(self):
        return {"config": self.config, "stats": self.stats, "detections": self.detections,
                "extended": self.extended}


def attach_companion(seq: Sequence, cfg: "DetectorConfig", log=None):
    """Set ``seq.companion`` (the same exposures in the joint band) if the
    joint filter applies and it isn't set; returns (companion, c) or None."""
    from .io import band_calibration
    log = log or (lambda *a: None)
    rule = (band_calibration(seq.frames[0]) or {}).get("joint") if seq.frames else None
    band = rule["band"] if cfg.joint_band == "auto" and rule else (cfg.joint_band or None)
    if band in (None, "auto") or band == "":
        return None
    ratio = cfg.joint_ratio if cfg.joint_ratio is not None else (rule or {}).get("ratio")
    if ratio is None:
        return None
    if seq.companion is None and seq.source:
        from .confirm import companion_dir
        from .io import load_sequence
        d = companion_dir(seq.source, str(band))
        if d is None:
            log(f"joint W{band}: no companion visit for {seq.source}")
            return None
        comp = load_sequence(str(d))
        # The same exposures: keep the companion's frames at this band's times
        # (a separately fetched visit can hold an extra exposure).
        keep = [f for f in comp.frames if np.min(np.abs(seq.times - f.mjd)) < 1e-5]
        if len(keep) != seq.n_frames:
            log(f"joint W{band}: {d} lacks {seq.n_frames - len(keep)} of this band's exposures; single band")
            return None
        from dataclasses import replace as _replace
        seq.companion = _replace(comp, frames=keep)
    return (seq.companion, float(ratio)) if seq.companion is not None else None


def resolved_stack_rate_max(cfg: "DetectorConfig") -> float:
    """``cfg.stack_rate_max``, or the backend's default when None."""
    if cfg.stack_rate_max is not None:
        return cfg.stack_rate_max
    from .backend import resolve
    return GPU_STACK_RATE_MAX if resolve(cfg.backend) == "cupy" else CPU_STACK_RATE_MAX


def deg_day_to_px(rate_deg_day: float, scale_arcsec: float) -> float:
    return rate_deg_day * 3600.0 / scale_arcsec


def _accel_bound_px(cfg: DetectorConfig, speed_px_day: float, scale_arcsec: float) -> float:
    """Largest path curvature (px/day^2 per axis) to fit for a track this fast."""
    if cfg.accel_max_arcsec_day2 <= 0:
        return 0.0
    rate = speed_px_day * scale_arcsec / 3600.0
    return max(cfg.accel_max_arcsec_day2, cfg.accel_per_rate * rate,
               cfg.accel_per_rate2 * rate * rate) / scale_arcsec


def _blank_sky_flux_err(pre) -> np.ndarray:
    """Per frame, the median PSF-fit flux error over usable positions
    (grid flux units): mostly blank sky."""
    out = np.full(pre.n, np.nan)
    for k in range(pre.n):
        f = pre.phi[k][::4, ::4]
        f = f[f > 0]
        if f.size:
            out[k] = float(np.median(1.0 / np.sqrt(f)))
    return out


def _on_star_residuals(r: TrackScore, ref_err, cfg) -> bool:
    """True if every used frame's flux error is > ``star_noise_factor`` x
    its blank-sky error with more extra variance than the track's own photon
    noise explains (``DetectorConfig.star_noise_*``)."""
    used = np.flatnonzero(r.used)
    if not used.size:
        return False
    err = r.frame_flux_err[used]
    flux = r.frame_flux[used]
    ref = ref_err[used]
    noisy = (err > cfg.star_noise_factor * ref) & (err ** 2 - ref ** 2 > cfg.star_noise_k * np.maximum(flux, 0.0))
    return bool(np.all(noisy & np.isfinite(ref)))


def _static_significance(reg: Registered) -> np.ndarray:
    """Per grid pixel, the frames' median sky over the single-frame noise."""
    import warnings
    static = _static_sky(reg.data, reg.valid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        noise = np.sqrt(np.nanmedian(np.where(reg.valid, reg.var, np.nan), axis=0))
        z = static / noise
    return np.nan_to_num(z).astype(np.float32)


def _extendedness(r: TrackScore, pre: Preprocessed, times, k: float) -> Optional[float]:
    """Frame-combined Gaussian-fit flux at ``k`` x the PSF sigma over the
    PSF-fit flux, on the residual maps at the track's used frames (None if
    no frame can be measured or the PSF flux isn't positive)."""
    xs, ys = r.track.position(times)
    acc = np.zeros(4)
    h, w = pre.resid.shape[1:]
    for kf in np.flatnonzero(r.used):
        sig = float(pre.psf_sigma_px[kf])
        rad = int(math.ceil(4 * sig * k))
        x, y = float(xs[kf]), float(ys[kf])
        xi, yi = int(round(x)), int(round(y))
        if not (rad <= xi < w - rad and rad <= yi < h - rad):
            continue
        gy, gx = np.mgrid[yi - rad:yi + rad + 1, xi - rad:xi + rad + 1]
        d2 = (gx - x) ** 2 + (gy - y) ** 2
        ww = pre.weight[kf, yi - rad:yi + rad + 1, xi - rad:xi + rad + 1]
        rr = pre.resid[kf, yi - rad:yi + rad + 1, xi - rad:xi + rad + 1]
        for j, s in enumerate((sig, sig * k)):
            g = np.exp(-d2 / (2 * s * s))
            g /= g.sum()
            acc[2 * j] += float((g * ww * rr).sum())
            acc[2 * j + 1] += float((g * g * ww).sum())
    if acc[1] <= 0 or acc[3] <= 0 or acc[0] <= 0:
        return None
    return (acc[2] / acc[3]) / (acc[0] / acc[1])


def _confusion_frac(static_z: np.ndarray, covered: np.ndarray, z: float) -> float:
    """Fraction of the covered grid within 1 px of a static source above ``z``."""
    from scipy import ndimage
    if not covered.any():
        return 0.0
    return float(np.mean(ndimage.maximum_filter(static_z, 3)[covered] > z))


def _on_static_sources(r: TrackScore, static_z: np.ndarray, times, cfg) -> bool:
    """True if >= ``static_source_frac`` of the used frames put the track
    within 1 px of a static source above ``static_source_z``."""
    used = np.flatnonzero(r.used)
    if not used.size:
        return False
    xs, ys = r.track.position(times[used])
    h, w = static_z.shape
    on = []
    for x, y in zip(xs, ys):
        xi, yi = int(round(float(x))), int(round(float(y)))
        if 1 <= yi < h - 1 and 1 <= xi < w - 1:
            on.append(static_z[yi - 1:yi + 2, xi - 1:xi + 2].max() > cfg.static_source_z)
    return bool(on) and float(np.mean(on)) >= cfg.static_source_frac


def _single_frame_dominated(r: TrackScore, cfg) -> bool:
    """True if, without its strongest used frame, the track keeps less than
    ``single_frame_max_frac`` of its score and that rest is below
    ``single_frame_min_rest`` (``DetectorConfig.single_frame_*``)."""
    used = np.flatnonzero(r.used)
    if used.size < 2:
        return False
    num, den = r.num[used], r.den[used]
    s = num.sum() / math.sqrt(den.sum())
    keep = np.ones(used.size, bool)
    keep[int(np.argmax(num))] = False
    rest = num[keep].sum() / math.sqrt(den[keep].sum())
    return bool(rest < cfg.single_frame_max_frac * s and rest < cfg.single_frame_min_rest)


def _path_extent(track: Track, times) -> float:
    """Largest separation (grid px) between the path's positions at ``times``."""
    x, y = track.position(np.asarray(times))
    return float(np.max(np.hypot(x[:, None] - x[None], y[:, None] - y[None])))


def _strong_curved(r: TrackScore, cfg: DetectorConfig, scale_arcsec: float) -> bool:
    """A curved short track worth keeping (``DetectorConfig.keep_strong_curved``)."""
    u = r.used
    z = r.num[u] / np.sqrt(np.maximum(r.den[u], 1e-30))
    accel = math.hypot(r.track.ax, r.track.ay)
    return bool(u.any() and np.all(z >= cfg.keep_curved_min_z)
                and accel <= _curve_bound_px(cfg, r.track.speed, scale_arcsec)
                and r.consistency_p(cfg.frac_tol) >= cfg.min_consistency_p)


def _curve_bound_px(cfg: DetectorConfig, speed_px_day: float, scale_arcsec: float) -> float:
    """Curvature (px/day^2) the linker allows for: the close-object term of
    the bound only (``accel_per_rate2`` x rate^2), which matters above
    ~0.5 deg/day; over a visit main-belt curvature is < 1 px."""
    rate = speed_px_day * scale_arcsec / 3600.0
    return cfg.accel_per_rate2 * rate * rate / scale_arcsec


def _straight(track: Track, times) -> Track:
    """The straight track through ``track``'s positions at ``times`` (least
    squares): dropping the acceleration alone would move a track far from
    its frames when they lie far from ``t_ref``."""
    xs, ys = track.position(times)
    dt = np.asarray(times) - track.t_ref
    A = np.column_stack([np.ones_like(dt), dt])
    (x0, vx), (y0, vy) = (np.linalg.lstsq(A, v, rcond=None)[0] for v in (xs, ys))
    return Track(float(x0), float(y0), float(vx), float(vy), track.t_ref)


def same_track(a: Track, b: Track, times, tol_px: float = 2.0) -> bool:
    xa, ya = a.position(times)
    xb, yb = b.position(times)
    return bool(np.median(np.hypot(xa - xb, ya - yb)) < tol_px)


def detect(seq: Sequence, cfg: DetectorConfig = None, log=None) -> DetectionResult:
    cfg = cfg or DetectorConfig()
    log = log or (lambda *a: None)
    if cfg.instrument_thresholds and seq.frames:
        t = default_thresholds(seq.frames[0])
        if t is not None:
            cfg = replace(cfg, detect_threshold_3=t[0], detect_threshold_4=t[1],
                          detect_threshold=t[2])
    if cfg.skip_crowded is None:
        cfg = replace(cfg, skip_crowded=bool(seq.frames) and default_skip_crowded(seq.frames[0]))
    from .xp import use_gpu
    gpu = use_gpu(cfg.backend)  # registration and preprocessing where the stack runs
    timing = {}
    t = time.time()
    reg = register(seq, ref=cfg.ref_frame, region=cfg.region,
                   second_pass=cfg.sharp_second_pass, streaks=cfg.mask_streaks, gpu=gpu)
    timing["register_s"] = time.time() - t
    log(f"registered {reg.n} frames onto a {reg.shape[1]}x{reg.shape[0]} grid "
        f"({timing['register_s']:.1f}s), outlier px masked per frame: {reg.n_outlier_px}")

    t = time.time()
    pre = preprocess(reg, log=log, local_noise_px=cfg.local_noise_px, gpu=gpu)
    pre_band = pre  # this band alone: photometry
    companions, stats_joint = [], None
    comp = attach_companion(seq, cfg, log)
    if comp is not None:
        cseq, c = comp
        reg_c = register(cseq, ref=cfg.ref_frame, region=cfg.region, second_pass=cfg.sharp_second_pass,
                         streaks=cfg.mask_streaks, grid=reg.wcs, gpu=gpu)
        pre_c = preprocess(reg_c, local_noise_px=cfg.local_noise_px, gpu=gpu)
        pre = replace(pre, psi=pre.psi + c * pre_c.psi, phi=pre.phi + c * c * pre_c.phi)
        companions = [(pre_c, c)]
        stats_joint = {"band": f"W{cseq.frames[0].band}", "ratio": c}
        log(f"joint matched filter with {stats_joint['band']}: c = {c}")
    elif cfg.instrument_thresholds and seq.frames:  # no companion: the single-band calibration
        from .io import band_calibration
        single = band_calibration(seq.frames[0], joint=False)
        if single is not None and single.get("fixed"):
            t3, t4, t5 = single["fixed"]
            cfg = replace(cfg, detect_threshold_3=t3, detect_threshold_4=t4, detect_threshold=t5)
    timing["preprocess_s"] = time.time() - t

    apc = {"apcorr": 1.0}
    if cfg.aperture_correction:
        ee = cfg.aperture_ee if cfg.aperture_ee is not None else default_aperture_ee(seq.frames[0])
        apc = aperture_correction(pre.template, pre.coverage >= min(3, reg.n),
                                  float(np.median(pre.psf_sigma_px)), ee,
                                  fallback=default_aperture_correction(seq.frames[0]), log=log)

    times = pre.times
    t_ref = 0.5 * (times[0] + times[-1])
    span = times[-1] - times[0]
    scale = reg.pixel_scale_arcsec
    fwhm_px = float(np.median(pre.psf_sigma_px)) * 2.3548
    v_stationary = cfg.stationary_fwhm * fwhm_px / max(span, 1e-6)
    min_path = cfg.min_path_fwhm * fwhm_px
    stats = {"grid_shape": list(reg.shape), "pixel_scale_arcsec": scale,
             "time_span_h": span * 24.0, "t_ref_mjd": t_ref,
             "noise_alpha": pre.alpha.tolist(), "noise_beta": pre.beta,
             "snr_calibration": pre.calib.tolist(), "n_outlier_px": reg.n_outlier_px,
             "v_stationary_px_day": v_stationary, "aperture_correction": apc}

    static_z = _static_significance(reg)
    stats["confusion_frac"] = conf = _confusion_frac(static_z, pre.coverage >= min(3, reg.n),
                                                     cfg.static_source_z)
    stats["crowded"] = crowded = bool(cfg.crowded_frac and conf >= cfg.crowded_frac)
    if crowded:
        log(f"crowded field: {conf:.0%} of the sky lies on static sources (flag at "
            f"{cfg.crowded_frac:.0%}): " + ("skipping the search" if cfg.skip_crowded else
                                           "candidates are unreliable, completeness low"))
        if cfg.skip_crowded:
            stats.update(skipped="crowded", timing=timing)
            evaluator = TrackEvaluator(pre, companions=companions, clip=cfg.clip_sigma, frac_tol=cfg.frac_tol,
                                       min_frames=cfg.min_frames)
            return DetectionResult(detections=[], config=cfg.to_dict(), stats=stats, reg=reg,
                                   pre=pre, evaluator=evaluator, t_ref=t_ref)

    seeds: List[Track] = []
    if cfg.link:
        t = time.time()
        dets = find_sources(pre, cfg.peak_threshold, cfg.max_peaks_per_frame)
        tracklets = link(dets, times, t_ref, v_stationary,
                         deg_day_to_px(cfg.link_rate_max, scale),
                         min_detections=cfg.min_detections, sigma_pos=cfg.link_sigma_pos_px,
                         accel_bound=lambda v: _accel_bound_px(cfg, v, scale),
                         curve_bound=(lambda v: _curve_bound_px(cfg, v, scale))
                         if cfg.link_curvature else None,
                         curve_min_z=cfg.link_curve_min_z, log=log)
        seeds += [tl.track for tl in tracklets]
        timing["link_s"] = time.time() - t
        stats.update(n_sources=[len(d) for d in dets], n_tracklets=len(tracklets))

    if cfg.stack:
        t = time.time()
        rate_max = resolved_stack_rate_max(cfg)
        stats["stack_rate_max"] = rate_max
        sc = shift_and_stack(pre, t_ref, max(deg_day_to_px(cfg.stack_rate_min, scale), v_stationary),
                             deg_day_to_px(rate_max, scale), cfg.stack_threshold,
                             zclip=cfg.stack_zclip, step_px=cfg.stack_step_px,
                             min_frames=cfg.min_frames, backend=cfg.backend,
                             threads=cfg.threads, log=log)
        seeds += [c.track for c in sc]
        timing["stack_s"] = time.time() - t
        stats.update(n_stack_candidates=len(sc))

    # Triage every seed with the fast bilinear approximation.
    t = time.time()
    evaluator = TrackEvaluator(pre, companions=companions, clip=cfg.clip_sigma, frac_tol=cfg.frac_tol,
                               min_frames=cfg.min_frames)
    chosen: List[Track] = []
    if seeds:
        p = np.array([s.params() for s in seeds])
        num, den = evaluator.bilinear_sums(p[:, 0], p[:, 1], p[:, 2], p[:, 3], t_ref,
                                           p[:, 4], p[:, 5])
        quick = np.array([robust_combine(num[i], den[i], cfg.clip_sigma, cfg.frac_tol,
                                         cfg.min_frames)[0] for i in range(len(seeds))])
        # The bilinear coverage test is stricter than the exact one near
        # masked pixels: a seed it sees on too few frames gets the exact
        # score instead (a 1.7 deg/day mover on 3 frames, exact score 38,
        # was dropped here).
        for i in np.flatnonzero(~np.isfinite(quick)):
            ex = evaluator.score(seeds[i])
            quick[i] = ex.score if ex is not None else -math.inf
        for i in np.argsort(-quick):
            if len(chosen) >= cfg.n_refine or not math.isfinite(quick[i]):
                break
            if quick[i] < cfg.report_threshold - 1.5:
                break
            if not any(same_track(c, seeds[i], times) for c in chosen):
                chosen.append(seeds[i])
    timing["triage_s"] = time.time() - t

    t = time.time()
    ref_err = _blank_sky_flux_err(pre)
    if not cfg.static_source_frac:
        static_z = None

    def refine_seed(tr):
        """(refined track or None, why it was dropped or None, kept as strong curved); dropped as
        extended: ((the track, its extendedness), "extended", ...), for ``_extended_list``."""
        r = evaluator.refine(tr, accel_max=_accel_bound_px(cfg, tr.speed, scale))
        kept = False
        if r is not None and r.n_used < cfg.accel_min_frames and (r.track.ax or r.track.ay):
            # Refit straight with frames re-selected, and on the curved fit's
            # frames only: a straight line through a curved path's frames can
            # reach frames the object never visits, whose zero flux then fails
            # the consistency test (re-selection can also find a better set).
            # Keep the better, consistent one first.
            curved = r
            s0 = _straight(r.track, times[r.used])
            tries = [evaluator.refine(s0, accel_max=0.0)]
            if cfg.straight_refit_fixed_frames:
                tries.append(evaluator.refine(s0, accel_max=0.0, frames=r.used))
            fits = [f for f in tries if f is not None]
            r = max(fits, key=lambda f: (f.consistency_p(cfg.frac_tol) >= cfg.min_consistency_p,
                                         f.score)) if fits else None
            if (cfg.keep_strong_curved
                    and (r is None or r.consistency_p(cfg.frac_tol) < cfg.min_consistency_p)
                    and _strong_curved(curved, cfg, scale)):
                r = curved
                kept = True
        if r is None or r.score < cfg.report_threshold:
            return None, None, kept
        if _path_extent(r.track, times) < min_path or r.n_used < cfg.min_frames:
            return None, None, kept
        if r.consistency_p(cfg.frac_tol) < cfg.min_consistency_p:
            return None, "inconsistent", kept
        if cfg.star_noise_factor and _on_star_residuals(r, ref_err, cfg):
            return None, "star_noise", kept
        if cfg.single_frame_max_frac and _single_frame_dominated(r, cfg):
            return None, "single_frame", kept
        if static_z is not None and _on_static_sources(r, static_z, times, cfg):
            return None, "static", kept
        if cfg.extended_max:
            ext = _extendedness(r, pre, times, cfg.extended_k)
            if ext is not None and ext > cfg.extended_max:
                return (r, ext), "extended", kept  # not a detection; kept aside (an active comet is extended)
        return r, None, kept

    # Each seed is refined independently: spread them over the cores (the
    # results, in order, are the same as one after another).
    refined: List[TrackScore] = []
    extended_rejects: list = []  # (track, extendedness) of the tracks the extended cut dropped
    kept_curved = set()
    why = {"inconsistent": 0, "star_noise": 0, "single_frame": 0, "static": 0, "extended": 0}
    n_kept_curved = 0
    for r, reason, kept in parallel_map(refine_seed, chosen, cfg.threads):
        n_kept_curved += kept
        if reason is not None:
            why[reason] += 1
        if reason == "extended":
            extended_rejects.append(r)
            r = None
        if r is not None:
            refined.append(r)
            if kept:
                kept_curved.add(id(r))
    n_inconsistent, n_star_noise, n_single_frame = why["inconsistent"], why["star_noise"], why["single_frame"]
    n_static, n_extended = why["static"], why["extended"]
    # Curved short tracks kept by keep_strong_curved come last, so they
    # can't take frames from a regular track (on real_v3 v001 one, made of
    # an injected asteroid's frame and two unrelated peaks, took that
    # frame and the asteroid's own 3-frame track was lost).
    refined.sort(key=lambda r: (id(r) in kept_curved, -r.score))
    final: List[TrackScore] = []
    for r in refined:
        if any(same_track(f.track, r.track, times[r.used]) for f in final):
            continue
        r = _release_shared_frames(r, final, evaluator, times,
                                   tol_px=cfg.release_fwhm * fwhm_px)
        if r is not None and r.score >= cfg.report_threshold:
            final.append(r)
    # Final paths from fully covered frames only (``refit_geometry``).
    final = parallel_map(lambda r: evaluator.refit_geometry(
        r, accel_max=_accel_bound_px(cfg, r.track.speed, scale) if r.n_used >= cfg.accel_min_frames else 0.0),
        final, cfg.threads)
    final = [r for r in final if r.score >= cfg.report_threshold]
    final.sort(key=lambda r: -r.score)
    # The re-fit can bring two tracks that were apart onto one path (a
    # bright asteroid as two detections 0.4" apart on the same frames):
    # keep the stronger.
    kept: List[TrackScore] = []
    for r in final:
        if not any(same_track(f.track, r.track, times[r.used | f.used]) for f in kept):
            kept.append(r)
    stats["n_merged_after_refit"] = len(final) - len(kept)
    final = kept
    timing["refine_s"] = time.time() - t
    log(f"triage + refine: {len(seeds)} seeds -> {len(chosen)} refined -> "
        f"{len(final)} candidates >= {cfg.report_threshold} "
        f"({timing['triage_s'] + timing['refine_s']:.1f}s)")

    stats.update(n_seeds=len(seeds), n_refined=len(chosen), n_inconsistent=n_inconsistent,
                 n_star_noise=n_star_noise, n_single_frame=n_single_frame, n_static=n_static,
                 n_kept_curved=n_kept_curved, n_extended=n_extended,
                 flux_err_ref=ref_err.tolist(),
                 timing=timing,
                 max_score=max((r.score for r in refined), default=None))
    offsets = [tuple(cfg.centroid_offset) if cfg.centroid_offset is not None
               else default_centroid_offset(f) for f in seq.frames]
    stats["centroid_offset_px"] = [list(o) for o in offsets]
    if companions:  # magnitudes from this band alone (the joint flux assumes the colour c)
        ev_band = TrackEvaluator(pre_band, clip=cfg.clip_sigma, frac_tol=cfg.frac_tol, min_frames=1)
        phot = [ev_band.score(r.track, used=r.used) for r in final]
        stats["joint"] = stats_joint
    else:
        phot = [None] * len(final)
    detections = [to_detection(r, reg, pre, cfg, apc["apcorr"], offsets, phot=p) for r, p in zip(final, phot)]
    for r, d in zip(final, detections):  # how extended each one is (the cut is at cfg.extended_max)
        ext = _extendedness(r, pre, times, cfg.extended_k)
        d["extendedness"] = None if ext is None else round(float(ext), 3)
    return DetectionResult(detections=detections, config=cfg.to_dict(), stats=stats,
                           reg=reg, pre=pre, evaluator=evaluator, t_ref=t_ref,
                           extended=_extended_list(extended_rejects, reg, pre, cfg, apc["apcorr"], offsets, times))


def _release_shared_frames(r: TrackScore, accepted: List[TrackScore], evaluator: TrackEvaluator,
                           times, tol_px: float = 2.0) -> Optional[TrackScore]:
    """Drop frames where ``r`` passes within ``tol_px`` of a stronger accepted
    track (the same source can't belong to two objects) and rescore without
    them. Every frame counts, not only those the stronger track covers: an
    asteroid's position can be too masked for its own fit yet leave signal a
    few px away (on real NEOWISE, injected asteroids lent such frames to
    false tracks 1.4-6.8" from their paths)."""
    if not accepted:
        return r
    xs, ys = r.track.position(times)
    shared = np.zeros(len(times), bool)
    for f in accepted:
        fx, fy = f.track.position(times)
        shared |= np.hypot(xs - fx, ys - fy) < tol_px
    if not (shared & r.used).any():
        return r
    return evaluator.score(r.track, used=r.used & ~shared)


EXTENDED_KEEP = 100  # extended rejects kept per visit, strongest first


def _extended_list(rejects, reg, pre, cfg, apcorr, offsets, times) -> List[dict]:
    """The tracks the extended-source cut dropped, one per object
    (strongest first, at most ``EXTENDED_KEEP``), in brief: position at
    the reference time, motion, score, flux, frames used and how extended
    (an active comet is extended: these are where one would be)."""
    out, kept = [], []
    for r, ext in sorted(rejects, key=lambda x: -x[0].score):
        if any(same_track(k.track, r.track, times[r.used | k.used]) for k in kept):
            continue
        kept.append(r)
        d = to_detection(r, reg, pre, cfg, apcorr, offsets)
        out.append({k: d.get(k) for k in ("ra_deg", "dec_deg", "t_ref_mjd", "rate_deg_day", "rate_arcsec_hr",
                                          "pa_deg", "score", "flux", "mag", "n_frames_used")}
                   | {"extendedness": round(float(ext), 3)})
        if len(out) >= EXTENDED_KEEP:
            break
    return out


def to_detection(r: TrackScore, reg: Registered, pre: Preprocessed,
                 cfg: DetectorConfig, apcorr: float = 1.0, offsets=None, phot=None) -> dict:
    """Detection record; fluxes are scaled to total flux by ``apcorr``, and
    each frame's position moved by ``-offsets[k]`` native px (the centroid
    convention; the reference position by their mean sky shift)."""
    tr = r.track
    xs, ys = tr.position(pre.times)
    ra, dec = reg.wcs.all_pix2world(xs, ys, 0)
    ra0, dec0 = reg.wcs.all_pix2world([tr.x0], [tr.y0], 0)
    if offsets is not None and np.any(offsets):
        shifts = []
        for k in range(pre.n):
            fx, fy = world2pix(reg.frame_wcs[k], [ra[k]], [dec[k]])
            r2, d2 = reg.frame_wcs[k].all_pix2world(fx - offsets[k][0], fy - offsets[k][1], 0)
            shifts.append((float(r2[0]) - ra[k], float(d2[0]) - dec[k]))
            ra[k], dec[k] = float(r2[0]), float(d2[0])
        dra, ddec = np.median(np.array(shifts), axis=0)
        ra0, dec0 = ra0 + dra, dec0 + ddec
    dt = 0.01
    (xa, xb), (ya, yb) = tr.position([tr.t_ref - dt, tr.t_ref + dt])
    (raa, rab), (deca, decb) = reg.wcs.all_pix2world([xa, xb], [ya, yb], 0)
    c1 = SkyCoord(raa * u.deg, deca * u.deg)
    c2 = SkyCoord(rab * u.deg, decb * u.deg)
    rate = float(c1.separation(c2).deg) / (2 * dt)
    pa = float(c1.position_angle(c2).deg)
    flux = (phot.flux if phot is not None else r.flux) * apcorr
    mag = reg.magzp - 2.5 * math.log10(flux) if (reg.magzp is not None and flux > 0) else None
    frames = []
    z, ff, fe = r.z, r.frame_flux * apcorr, r.frame_flux_err * apcorr
    for k in range(pre.n):
        fx, fy = world2pix(reg.frame_wcs[k], [ra[k]], [dec[k]])
        fh, fw = reg.frame_shapes[k]
        frames.append({
            "frame": k, "mjd": float(pre.times[k]), "ra_deg": float(ra[k]),
            "dec_deg": float(dec[k]), "x_frame": float(fx[0]), "y_frame": float(fy[0]),
            "in_frame": bool(-0.5 <= fx[0] < fw - 0.5 and -0.5 <= fy[0] < fh - 0.5),
            "covered": bool(r.covered[k]), "used": bool(r.used[k]),
            "z": None if not r.covered[k] else float(z[k]),
            "flux": None if not r.covered[k] else float(ff[k]),
            "flux_err": None if not r.covered[k] else float(fe[k]),
        })
    return {
        "score": float(r.score), "score_all_frames": float(r.score_all),
        "detected": bool(r.score >= cfg.threshold_for(r.n_used)),
        "n_frames_used": r.n_used, "n_frames_covered": int(r.covered.sum()),
        "consistency_p": r.consistency_p(cfg.frac_tol),
        "t_ref_mjd": tr.t_ref, "ra_deg": float(ra0[0]), "dec_deg": float(dec0[0]),
        "rate_deg_day": rate, "rate_arcsec_hr": rate * 150.0, "pa_deg": pa,
        "flux": flux, "mag": mag,
        "grid_track": {"x0": tr.x0, "y0": tr.y0, "vx_px_day": tr.vx, "vy_px_day": tr.vy,
                       "ax_px_day2": tr.ax, "ay_px_day2": tr.ay},
        "accel_arcsec_day2": [tr.ax * reg.pixel_scale_arcsec, tr.ay * reg.pixel_scale_arcsec],
        "frames": frames,
    }
