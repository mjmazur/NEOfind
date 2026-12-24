# NEOfind

Find moving objects (asteroids) in sequences of astronomical images, with
first-class support for WISE/NEOWISE single-exposure frames. See `PLAN.md` for
the full design and milestones. Status: **milestones 1 (simulator), 2
(detector on simulated WISE data) and 3 (real NEOWISE data) done; 4
(robustness and reporting) in progress**.

## Simulator (`neosim`)

```bash
pip install -r requirements.txt
python simulate.py                        # WISE W1-like visit, 10 random asteroids
python simulate.py --preset ground        # ground-based survey visits
python simulate.py --no-asteroids         # null run (false-alarm calibration)
python simulate.py --help                 # every option
python -m pytest                          # tests (~3 s)
```

Output goes to `./sims/YYYYMMDD_HHMMSS/` (or `-o DIR`):

| file | contents |
|---|---|
| `frame_NNNN-int.fits.fz` | image, DN (RICE-compressed; `--no-compress` for plain `.fits`) |
| `frame_NNNN-unc.fits.fz` | 1-sigma uncertainty, DN |
| `frame_NNNN-msk.fits.fz` | bit mask: 1 hot pixel, 2 bad column, 4 saturated, 8 cosmic ray (flagged ones) |
| `frame_NNNN.png`, `blink.gif` | quick looks; the GIF is resampled onto the reference frame's grid |
| `overlay.png` | median of all frames on the reference grid with the true tracks drawn |
| `metadata.json` | every parameter, the seed, derived calibration, per-frame conditions |
| `truth.json` | per asteroid: motion, light curve and, per frame, RA/Dec, pixel x/y, in-frame flag, magnitude, flux and expected matched-filter SNR; every cosmic ray and hot pixel |

Each FITS header carries a TAN WCS plus `MJD-OBS` (exposure start),
`MJD-MID`, `EXPTIME`, `MAGZP` (m = MAGZP − 2.5 log10 DN), `GAIN`, `RDNOISE`,
`SATURATE`, `PSFFWHM` and the true `SKYLEVEL`. Pixel coordinates in
`truth.json` are 0-based with pixel centers on integers (astropy `origin=0`).

### Presets

| | `wise-w1` (default) | `wise-w2` | `ground` |
|---|---|---|---|
| array, scale | 1016², 2.757"/px | same | 1024², 1.2"/px |
| PSF FWHM | 6.1" | 6.4" | 2.0" ± 15% |
| exposure | 7.7 s | 7.7 s | 60 s |
| 5σ depth / saturation | 15.3 / 8.0 | 14.5 / 6.7 | 20.0 / 11.5 |
| cadence | 12 orbits, 95 min apart (5% dropped) | same | 4 visits × 3 frames, 30 min apart |
| pointing | WISE scan geometry | same | 10" dither |
| cosmic rays | 5 /cm²/s (~130 per frame) | same | 0.03 /cm²/s |

### Model notes

- **Photometry.** `--limiting-mag` is the 5σ depth of an optimal PSF-fit
  measurement in a nominal frame:
  `SNR = F / sqrt(F + NEA·(sky + RN²))`, with `NEA = 4π(σ² + 1/12)`. This sets the zero point.
  `test_matched_filter_snr_and_uncertainty_match_prediction` checks the
  per-frame `snr` values in `truth.json` against measurements in the images.
- **WISE geometry.** Image +y lies along ecliptic north (the scan direction).
  Successive orbits' frames step 3.9' in ecliptic longitude, and land at a
  random along-scan offset, so frames overlap only partly and an asteroid
  can leave the field partway through. The span is ~17 h for 12 frames.
- **Motion.** Each asteroid moves on a quadratic path in the tangent plane about the target
  (`--accel` for ad hoc curvature), or with `--motion orbit` on a heliocentric
  two-body orbit seen from Earth, set up from the same drawn position, rate and
  direction (distance from the rate, as for injections into real data): paths
  then curve as real ones do (~12"/day² for main-belt distances, ~250"/day² at
  0.4 AU). Rates are log-uniform between `--rate-min` and
  `--rate-max` deg/day. Trailing within an exposure is integrated, so it
  shows up only when physically significant (fast movers from the ground).
  Brightness includes a double-peaked rotational light curve.
- **Per-frame variation.** PSF width, sky level and transparency vary
  between frames. The per-frame `MAGZP` reflects the transparency.
- **Artifacts.** Hot pixels and dead columns are fixed in detector
  coordinates, so they move on the sky between dithered or scanned frames,
  just as in real data. Cosmic rays are short log-normal-charge tracks; by
  default none are flagged (`--cosmic-flag-frac`).
- **Stars.** Synthetic stars, not a catalog. Cumulative counts are quadratic in magnitude per band
  (V; W1/W2), scaled by galactic latitude at the target. They are static
  and rendered through each frame's WCS.
- **Not yet modeled.** WISE's real PSF wings and diffraction features,
  latents, ghosts, galaxies, variable stars, and WISE's orbital parallax for
  very close NEOs.

## Detector (`neodetect`)

```bash
python -m neodetect detect sims/<run> --plot          # -> detections.json / .png
python -m neodetect detect frame_*-int.fits.fz         # any FITS frames with WCS + time
python -m neodetect detect DIR --region 150.1 12.3 0.5 # search one 0.5 deg square
python -m neodetect detect DIR --ades obs.psv --gifs cutouts/  # MPC report + vetting GIFs
python -m neodetect detect pngs/                       # PNG/TIFF/JPEG + times.csv (no WCS)
python -m neodetect review DIR                         # inspect + confirm suspected unknowns
python -m neodetect review DIR --ades new.psv          # ... confirmed ones as ADES
python -m neodetect validate sims/<null-run>           # noise whitening self-check
python sweep.py -o sims/sweeps/wise_v1 --runs 24 --nulls 24
python -m neodetect evaluate sims/sweeps/wise_v1       # completeness / false alarms
python -m pytest                                       # tests (~15 s)
```

Inputs are FITS images with a celestial WCS and an observation time
(`MJD-MID`, `MJD_OBS`, `MJD-OBS` or `DATE-OBS` + `EXPTIME`). Optional
companions `X-unc*`/`X-msk*` next to `X-int*` provide uncertainties and a
bad-pixel mask; `MAGZP` and `PSFFWHM` are used when present.

Raster images (PNG, TIFF, JPEG; 8/16-bit, colour converted to luminance)
are read when a directory holds no FITS. Times come from a `times.csv`
(`file,time`, ISO UTC or MJD) or a `<image>.json` (`{"time": ...}`) per
image. A WCS is built by star matching (`starmatch.py`): stars detected in
each frame are matched to the middle frame's (phase correlation for the
shift, then RANSAC for an affine transform), and each frame gets the
reference frame's linear TAN WCS composed with its affine map. An optional
`sequence.json` gives `pixel_scale_arcsec`, `ra_deg`/`dec_deg`,
`exptime_s`, `fwhm_arcsec`, `magzp`; without them positions and rates are
in nominal units (1"/px about (0, 0)) and the PSF FWHM is measured from
the stars. Pixels at the format's maximum are saturated; with no
uncertainty image the noise model is estimated from the data (bright
sources' own photon noise is then missing, so their scores run high).
Phase correlation tolerates small field rotations only (a few degrees).
On a simulated ground sequence converted to 16-bit PNG without WCS, all 8
asteroids were found as from the FITS, within 0.01–0.05 px and with the
same rates.

Pipeline:

1. **Native-frame cleanup** (`cosmics.py`, `register.py`): subtract a smooth
   sky; mask cosmic rays and hot pixels with three tests bounded by what the
   PSF can produce: peak vs opposite-neighbor pairs, 2×2 box vs ring, and a
   PSF-vs-sharp-profile χ² comparison (catches ~91% of simulated WISE hits,
   masks no asteroids). The ratio limits come from each frame's own bright
   stars when they are sharper than the nominal Gaussian, as real WISE
   cores are (frames with too few stars use the visit's median). Masked
   neighbours are left out of the comparisons. With Gaussian limits the
   tests masked parts of the bright asteroid (120) Lachesis in 4 of 12
   frames. A second pass repeats the tests with the static sky (per-pixel
   median of the registered frames, mapped back to native pixels)
   subtracted: a cosmic ray on a star is as broad as the star in the first
   pass, and these hits set the top of the simulated false-alarm tail.
   The same pass masks long thin features (`cosmics.streak_mask`):
   scattered-light streaks from bright stars beyond a cutout edge, and
   satellite trails. Significance clipped at ±1.5 is averaged along 41-px
   lines in 16 directions; a line is masked where its mean is ≥ 0.8 and
   ≥ 6× the frame's own scatter in that direction (real WISE noise is
   correlated along rows), and low across it. Compact sources (≤ 100 px
   above 5σ, grown 6 px) are left out and never masked, so asteroids
   stay; on simulations nothing is masked.
2. **Registration** (`register.py`): resample every frame (cubic spline)
   onto one TAN grid covering the union of footprints, scaled to a common
   zero point; per-frame validity tracks partial coverage. Masked pixels are
   filled from their neighbors and cost only the grid samples nearest them
   (strictly masked only on sources), which matters for real WISE masks.
3. **Static sky** (`preprocess.py`): subtract a leave-one-out, outlier-clipped
   inverse-variance template (an asteroid never subtracts itself); noise
   model `alpha_k·(var + var_template) + beta·T²`; PSF matched-filter maps
   `psi = P⋆(w r)`, `phi = P²⋆w`, with weights rescaled so the SNR map is
   N(0, 1) on blank sky (absorbs interpolation-correlated noise). A
   *local* noise map (SNR scatter in 31-px windows) then deflates the
   weights wherever a frame is noisier than the model says: scattered light
   from bright stars outside the field, crowded-field frame edges
   (`local_noise_px`, 0 = off). Compact sources (asteroids, star
   residuals, an asteroid's imprints in other frames' templates) are left
   out of the estimate, so a bright asteroid doesn't down-weight itself.
4. **Seeding**, two paths:
   - *Linking* (`sources.py`, `linking.py`): single-frame peaks ≥ 4σ;
     every pair at a plausible rate (up to 10 deg/day) is propagated to
     the other frames with error-scaled tolerances; ≥ 3 supporting
     detections make a tracklet. Between strong peaks (z ≥ 7) the
     tolerance allows for close-object curvature (500 × rate² "/day²) and
     3–4 detections give a curved seed: a fast NEO's third detection can sit
     2–7 px off the chord through the other two. A tracklet sharing two
     detections with a stronger one is dropped only if it is the same path.
   - *Shift-and-stack* (`shiftstack.py`, `backend.py`): every velocity on a
     grid up to 0.25 deg/day, per-frame contributions clipped at 4σ so no
     single frame can carry a hypothesis. Backends (`--backend`): numba
     (parallel CPU, cache-blocked), cupy (NVIDIA GPU: a CUDA kernel, one
     thread per grid pixel over chunks of 512 velocities) and a numpy
     reference. `auto` uses the GPU when CuPy finds one and the kernel
     passes a self-test against the numpy reference (once per process),
     else numba. The kernel reads each frame's psi and phi interleaved
     (one `float2` load), keeps the chunk's per-frame offsets in shared
     memory as `short2`, and skips frames whose footprint doesn't cover the
     shifted pixel using a per-(frame, row) span of covered columns: on a
     real visit (16 frames, 796 × 796 grid, 161,636 velocities) 61 s →
     19 s, with bit-identical results. Offsets beyond the 16-bit range raise
     an error instead of wrapping. Its logic is also tested through a
     line-by-line Python transliteration.
5. **Track fit** (`trackfit.py`): exact PSF-stamp matched filter per frame,
   robust combination (frames far *above* the median flux are dropped, e.g.
   a cosmic ray on the track; low frames are kept as evidence against),
   Nelder–Mead refinement of position, velocity and a bounded acceleration.
   Seeds are refined independently, on all CPU cores (`parallel.py`: a
   fork-context process pool, `--threads`; workers reset SIGTERM/SIGINT so
   a stopping campaign can't hang them): ~160 s → 17 s on a real visit,
   the same 141 detections. Seen from Earth or WISE, asteroid paths curve: the observer accelerates
   toward the Sun, so a main-belt asteroid's path bends ~15"/day² and
   strays up to 3" (1 WISE px) from a straight line over a visit. The bound
   is max(60, 150 × rate, 500 × rate²) "/day² (rate in deg/day). The rate²
   term is for close objects, whose rate changes with their distance.
   Tracks using fewer than 4 frames are fitted straight: with 3 frames a
   curved path fits any 3 points. The straight fit is tried both with
   frames re-selected and on the curved fit's own frames (a straight line
   through a curved path can reach frames the object never visits).
   The curved fit is kept instead when every straight fit fails flux
   consistency and the curved fit is strong and physical: z ≥ 9 on every
   used frame, curvature within 500 × rate² "/day², consistent fluxes.
   NEOs a few tenths of an AU away curve by several arcsec over three
   frames (WISE's orbital parallax): a W1 13.7, 1.02 deg/day mover at
   0.29 AU sat 4" off a straight line and was dropped before.
   A final track's path is re-fitted on its fully covered frames (≥ 90%
   of the PSF on valid pixels). Otherwise the fit can bend the path toward
   valid pixels to keep a partly masked frame; that put Lachesis's
   positions 0.8″ off.
6. **Vetting** (`detector.py`): paths moving less than 4 PSF FWHM over the
   visit are rejected (the largest separation of the path's positions, so
   curvature counts; 0.005 deg/day over a 33 h NEOWISE visit, while the
   slowest of 87 known asteroids in our visits moves 0.084); tracks on
   bright-star residuals in every frame they use are rejected (each used
   frame's flux error > 2× its blank-sky error, with more extra variance
   than the track's own photon noise explains; bright asteroids like
   Oceana are 2.6× from their own noise and stay); tracks whose score rests
   on one frame are rejected (without it < 0.6 of the score and < 8 left;
   real asteroids keep 0.66–0.97); tracks with ≥ 75% of their frames on a
   static source (the frames' median sky > 3× the single-frame noise
   within 1 px) are rejected -- in crowded fields slow false tracks thread
   faint, partly variable stars; extended tracks are rejected (the
   frame-combined flux fitted with a Gaussian twice the PSF width, over
   the PSF-fit flux, above 2.2; a point source gives ~1.7, 1012
   injected and known asteroid tracks ≤ 2.11) -- bright-star ghosts and halos drift slowly
   through dense fields and set the top false tracks there; per-frame
   fluxes must be consistent with one source (χ² p ≥ 1e-3, allowing 35%
   variability); a frame already claimed by a stronger track is released.
   Detection thresholds depend on how many frames a track uses (short
   tracks need more: chance alignments of PSF-like cosmic-ray residuals).
   On real WISE frames they are set per visit (below).
7. **Photometry** (`photometry.py`): Gaussian-fit fluxes are scaled to
   total flux with an aperture correction measured on the visit's own
   bright isolated stars (≥ 8 needed; ~1.15 on NEOWISE W1, the fallback in
   crowded fields; ~1.00 on simulations).
8. **Astrometry**: on real WISE W1, Gaussian-fit positions sit (+0.147,
   +0.085) native px from the NEOWISE catalog's PSF-fit positions, the
   convention the frame WCS is calibrated in. That's 0.45″ and constant to
   ~0.01 px over the detector and over 8 visits at every orientation; the
   real PSF is slightly asymmetric. Reported positions are corrected per frame
   (`centroid_offset`, default from `io.default_centroid_offset`). Oceana
   then agrees with the catalog to 0.02″ along and 0.06″ across its track
   (0.46″ before). Injections draw their stamps at the same offset.
   On cryogenic W3 the offset is (−0.060, −0.113) px (3 Dec 2026: 2,041
   isolated stars in 40 visits against the All-Sky single-exposure
   catalog, `allsky_4band_p1bs_psd`; the same to ~0.01 px in every scan
   orientation, across the detector and at every S/N), corrected from
   4 Dec 2026. W4 had too few stars to measure and stays uncorrected.

**Thresholds on real WISE** (`nullcal.py`, `io.default_thresholds`).
`detect` runs the detector on one time-scrambled copy of the visit
(`--null-scrambles N`, default 1 on real WISE frames, 0 = off). Its *null
level* (5th-highest candidate score, at least 6.5) sets the visit's thresholds,
level × 1.80 / 1.38 / 1.25 for 3 / 4 / ≥ 5-frame tracks (`--null-ratio`),
and the copy gives an **artifact veto**: a candidate within 60″ (at the
reference time) of a scrambled-copy candidate scoring ≥ 1.2× the null
level is rejected, as something that recurs whatever the frame order isn't
moving. Catalogued asteroids (`known.json`) are masked in the scrambled
copy (2.5 PSF FWHM around each predicted position, or twice the ephemeris
uncertainty, up to 15 px), as in `neowise scramble`: scrambling destroys
their motion but not their images, and where asteroids are dense, as in
W3, chance alignments of those images set the null tail.

The false-alarm tail varies by ~2× across the sky: null levels are
6.5–8 along the ecliptic and at high latitude, 9–12 in the Galactic plane
and 11–16 toward the bulge. The factors are calibrated on 30 visits
(`sims/real_v1` + `sims/real_v3`, 11 in the plane). Held out one visit at
a time (calibrated on the other 29), on the detector's own output (full
reruns M4l, M4m; earlier rows from saved results):

| scheme | false per null copy | W1 15–15.5 / 15.5–16 / 16–16.5, off plane | in plane |
|---|---|---|---|
| per-visit, 1 copy, static-source + extendedness vetting (default, M4m) | 0.067 | 0.94 / 0.80 / 0.41 | 0.76 / 0.30 / 0.07 |
| per-visit, 1 copy, static-source vetting only (M4l) | 0.067 | 0.94 / 0.76 / 0.31 | 0.67 / 0.24 / 0.02 |
| per-visit, 1 copy, neither | 0.067 | 0.92 / 0.65 / 0.11 | 0.61 / 0.15 / 0.00 |
| per-visit, 2 copies | 0.078 | 0.92 / 0.63 / 0.10 | 0.59 / 0.12 / 0.00 |
| global thresholds | 0.122 | 0.80 / 0.35 / 0.00 | 0.57 / 0.03 / 0.00 |
| guard (global, raised for noisy visits) | 0.011 | 0.80 / 0.35 / 0.00 | 0.53 / 0.03 / 0.00 |

Global thresholds calibrated across such a sky are set by the plane and
cost completeness everywhere else. (On the 15 ecliptic visits of
`real_v1` alone the opposite seemed true -- per-visit thresholds gained
nothing there -- because those visits are alike.) In the bulge (null
levels up to 15.7) the thresholds reach 20–26 and practically nothing is
detected. Without scrambled copies (`--null-scrambles 0`) real WISE uses
fixed thresholds 9.75 / 9.25 / 9.25 calibrated on the 22 quiet visits:
valid away from the plane only. `--null-mode guard` keeps those fixed
thresholds and raises them only above the null level `GUARD_LEVEL` (8.8).

**Crowded fields.** After registration the detector measures the fraction
of covered sky within 1 px of a static source (z > 3, the static-source
vetting's map). From `crowded_frac` = 0.45 on, the visit is flagged
`crowded` in the stats and the listing. Over 30 real NEOWISE visits the
fraction was ≤ 0.34 wherever injected W1 14.5–15.5 asteroids were found
reliably, and ≥ 0.54 in the five bulge and plane fields, where null levels
reached 9.4–14.8 and completeness collapsed. On real WISE frames the
search then stops (12 s on a bulge visit, instead of 1.5–3.5 h per run),
with no candidates and no null calibration; `--no-skip-crowded` searches
anyway, and `--skip-crowded` turns skipping on for other instruments.

**W3/W4 calibration** (`io.REAL_WISE_CAL`, per band: per-visit ratios,
fixed thresholds, minimum thresholds). Calibrated like W1 on the 2010
cryogenic visits of the same 30 positions (`sims/real_w3_*`,
`real_w4_*`), catalogued asteroids masked in the null copies, 25
uncrowded visits, held out one at a time:

| band | ratios 3 / 4 / ≥ 5 | fixed (no copies) | false per copy | 50% completeness, off / in plane |
|---|---|---|---|---|
| W1 (NEOWISE) | 1.80 / 1.38 / 1.25 | 9.75 / 9.25 / 9.25 | 0.080* | 16.1 / 15.7 |
| W3 + W4 joint (2010, default) | 1.21 / 1.30 / 1.19, 3-frame ≥ 20 unless W4 confirms | 20 (9.0 confirmed) / 9.25 / 8.5 | 0.080 | 11.2 / 10.8 |
| W3 alone (2010, no W4 twin) | 1.67 / 1.64 / 1.24, 3-frame ≥ 20 unless W4 confirms | 20 (11.75 confirmed) / 8.75 / 8.25 | 0.067 | 11.1 / 10.7 |
| W4 (2010) | 1.32 / 1.27 / 1.24 | 9.0 / 8.5 / 8.25 | 0.067 | 7.6 / 7.4 |

(*W1 on these 25 positions; 0.067 on all 30.) In W3, a few exposures in
dense fields carry single-frame, star-shaped transients -- not latents
(2 of 20 had a bright source at the same detector pixel 1-3 exposures
earlier, vs 3 of 200 random pixels), not star residuals, not catalogued
asteroids, not parts of found movers -- which chain into 3-frame tracks
scoring up to ~21; 3-frame W3 tracks therefore need ≥ 20 (0.133 false per
copy without it, and requiring 4 frames instead lost bright fast movers).
W3 finds half the catalogued asteroids at V 20 and some to V 22; W1 almost
none fainter than V 17. W2 uses W1's values (not calibrated).

**W4 confirmation** (`confirm.py`): along a W3 track, in the W4 frames of
the same exposures, the detector's track score was > 3 for 94% of 205
catalogued asteroids detected in W3 and for none of 101 null-copy 3-frame
W3 candidates scoring 9-20 (median 0.12). So a 3-frame W3 track below the
minimum of 20 but above the per-visit 3-frame threshold counts when its
W4 score is >= 3 (``confirm_score`` on the detection and the review sheet).

**Joint W3+W4 matched filter** (`detector.attach_companion`, default for
real W3 when the W4 twin is fetched): W4 is registered onto the W3 grid,
the search runs on psi = psi3 + c psi4, phi = phi3 + c^2 phi4, and the
exact score adds W4's per-frame sums with its own PSF; c = 0.56 is the
median W4/W3 flux ratio of 217 catalogued asteroids in the detector's grid
units (90% within 0.39-0.78; W4's 5.5" pixels resampled onto the 2.75"
grid are not flux-rescaled, so this is 4x the DN ratio). Magnitudes come
from W3 alone. The scrambled copy permutes and masks both bands alike.
Held out over the 25 uncrowded visits (with W4 confirmation of short
tracks; the joint filter alone let W3's transient chains through, 0.133
false per copy): completeness at W3 10 / 10.5 / 11 / 11.5 0.99 / 0.83 /
0.44 / 0.11 off the plane (W3 alone 0.88 / 0.80 / 0.40 / 0.07), catalogued
asteroids found at V 20 / 21 / 22 57 / 54 / 52 (52 / 48 / 42). Without a
matching W4 visit the W3-alone calibration applies.

**Reporting** (`report.py`): `--ades FILE` writes ADES PSV for the MPC,
one row per frame a detection uses: the track position at that frame's
time, uncertainties from the centroid error plus a 0.25" floor, and the
per-frame magnitude (uncertainty floor 0.03 mag). For WISE the station is C51 and each row carries the
spacecraft position from `ERTH2SC`. Known objects get their designation.
The submitter/observer names are placeholders. Check the WISE `mode` and
`astCat` values against the MPC's documentation before a real submission.
`--gifs DIR` writes an animated cutout per detection: registered image and
static-sky residual with the predicted position marked.

**Suspected unknown asteroids** (`review.py`). Each detection that passes
its threshold gets a status:
- `known`: it matches a catalogued object in `known.json` (written by
  `neowise fetch` from SkyBoT; truth.json for simulations) to within 2 px.
- `near-known`: no match, but a catalogued object at a similar rate (within
  30%) lies within 60", or 3× its ephemeris uncertainty if that's larger.
  It's probably that object with a poor orbit; worth a look.
- `suspect`: nothing catalogued nearby, a suspected unknown asteroid.
- `unchecked`: there's no catalogue to check against.

`detect` lists the suspects to review. `neodetect review DIR` then
classifies the detections again (`--skybot` first rebuilds `known.json`
from SkyBoT: at C51 via the spacecraft offsets for WISE, else at
`--station` or the headers' `MPCCODE`; raster input needs `ra_deg`,
`dec_deg` and `pixel_scale_arcsec` in `sequence.json`). It writes a cutout
sheet per suspect to `DIR/review/` (`index.html` shows them all):
- upper row: each frame around the track, resampled north up, east left,
  so the stars shift between frames and the mover stays at the crosshair;
- lower row: the same with the median of the other frames subtracted,
  which removes the stars;
- an orange border marks frames the score didn't use, dark blue marks
  masked or off-frame pixels;
- a green-bordered **stack** panel averages the used frames along the
  track (a shift-and-stack): near the limit a mover is invisible in any
  one frame (z 2-4 each) but plain in the stack. It is weighted by each
  frame's noise, clipped per pixel at 3σ (a cosmic ray or star residual on
  one frame drops out), smoothed with a Gaussian the PSF's width (a
  matched filter: a source shows at its detection significance rather
  than ~1σ per pixel) and stretched by the noise measured on the stack
  itself (the stacked differences share reference frames, so σ/√n
  understates it);
- two blue-bordered **half-stacks**, the even and the odd used frames
  apart (with 4 or more frames). Smoothing makes noise and artefacts look
  like sources too: a real mover sits on the crosshair in both halves,
  while a blob from one or two frames shows in one half only, or off the
  crosshair. On faint detections at the score floor (~8), confirmed
  catalogued asteroids show in both halves and a discarded detection
  in one;
- on a second sheet of the campaign's (`detNNN_w4.png`, since
  2026-12-19, when the W4 twin's images are still there), the same three
  stacks in W4 with purple borders, from the W4 exposures of the frames
  used. The reviewer shows it only off the blind tabs (To review, All),
  once the detection has a verdict, so the first look is W3 alone and W4
  can settle likely against confirmed. W4 is a separate
  detector, so a W3 artefact doesn't show there; its PSF is twice W3's
  and noisier, so a faint mover may not either. Visits searched before
  then get them from `neowise w4-backfill OUT [--verdicts confirmed,likely]
  [--jobs 3]` (neowise/w4backfill.py): the W4 frames (and the W3 ones if
  gone) downloaded again, every detection's blind sheet in the visit
  redrawn, both sheets, the FITS deleted again (visits whose blind sheets
  got W4 drawn in, before it had a sheet of its own, go first);
  `OUT/w4_backfill.json` says when each visit was done. Resumable. Under the last panel: the
  object's name, discovery date and site (JPL Small-Body Database, cached
  in `review/discovery.json`; `--all` makes sheets for known objects too)
  and V magnitude, or "not catalogued".

It then asks for a verdict on each unreviewed suspect: `c` confirm, `r`
reject, `s` skip, `q` quit, optionally followed by a note. Without a
terminal, use `--confirm N ...` / `--reject N ...` with `--note`. Verdicts
go to `DIR/review.json` with the track's positions. They're matched to
detections by position (median separation < 2 px), not by index, so they
carry over when the visit is searched again; `detect` shows them in its
listing. `--ades FILE` writes the confirmed detections as ADES (trkSub
only, no designation). Before submitting to the MPC, note that a new
designation needs observations on two or more nights.

Output per detection: score, frames used/covered, RA/Dec and rate/PA at
`t_ref`, mean flux and magnitude, and per frame the MJD, RA/Dec, native
pixel position, flux, flux error and SNR.

`evaluate` matches detections to the truth (median separation < 2 px),
calibrates the three thresholds on the asteroid-free runs (splitting the
false-alarm budget), and reports completeness by magnitude, rate and ideal
SNR, plus astrometric/photometric accuracy. On real-data sweeps (several
scrambled copies per visit) it also calibrates the per-visit factors,
holding out each copy, and reports completeness with per-visit thresholds.

### Measured performance (simulated WISE W1)

`sims/sweeps/wise_v1`: 24 runs with 12 asteroids each (W1 13.5–16.5,
0.05–3 deg/day; 286 covered by ≥ 3 frames) and 72 null runs, default
`wise-w1` preset (5σ single-frame depth 15.3, ~130 unflagged cosmic rays
per frame). `sims/sweeps/wise_v2` is the same runs (same seeds) with
asteroids on two-body orbits (`--motion orbit`), so their paths curve as
real ones do; it shares the null runs. The calibrated thresholds (3 / 4 /
≥5 frames: 9.0 / 9.25 / 8.75) are the defaults. They give 0.04 false
detections per null run. Final M4 detector:

| W1 mag | 13.5–15.0 | 15.0–15.5 | 15.5–16.0 | 16.0–16.5 |
|---|---|---|---|---|
| completeness, straight paths (`wise_v1`) | 1.00 | 0.88 | 0.40 | 0.02 |
| completeness, orbits (`wise_v2`) | 0.98 | 0.90 | 0.33 | 0.02 |
| median ideal stacked SNR | 22–48 | 13.2 | 8.6 | 5.6 |

So the 50% point is at W1 ≈ 15.6, a stacked SNR of about 9: the search
goes about as deep as the single-frame limit while using many frames. By
rate, completeness is 0.65–0.9 up to 2 deg/day and 0.5–0.55 at 2–5
deg/day (fast movers cross the field in fewer frames).

Accuracy on orbit paths (`wise_v2`): 0.29″ median, 0.47″ rms in position,
0.6% in rate, 0.20° in position angle, 0.08 mag rms. Fitting curvature is
what makes that possible: on the 189 asteroids found by both, a straight
fit gives 0.99″ rms (1.67″ for paths > 1.5″ from a line) against 0.45″.
On the straight `wise_v1` paths the fit only costs (0.45″ rms against
0.37″ in M2), which is why `wise_v2` is the reference. Per 12-frame
sequence, the linker takes seconds; the shift-and-stack up to 0.25
deg/day takes ~40 s on 32 cores; the full evaluation (96 runs, `-j 4`)
takes ~1.5 h. On the CuPy (GPU) backend the stack goes to 3 deg/day by
default (`stack_rate_max`; ~150x the velocities), where the CPU stays at
0.25 and faster movers rely on linking (a >= 4 sigma peak in >= 3 frames);
thresholds at 3 deg/day are not calibrated yet.

### Measured performance (simulated ground preset)

`sims/sweeps/ground_v1`: 24 runs with 12 asteroids (V 17–21, 0.05–2
deg/day) and 24 null runs, `ground` preset (1.2"/px, 2" seeing, 60 s
exposures, single-frame 5σ depth V = 20). Calibrated thresholds 11.75 /
11.5 / 9.75 (the instrument default for this preset, `io.default_thresholds`):
higher than for WISE, because frames close in time give fast chance
alignments (up to the 10 deg/day linking limit) more room. Completeness is
1.00 to V = 20, 0.77 at V 20–20.5 and 0.06 at 20.5–21; 0.85–0.91 at every
rate. Position 0.11" rms, rate 0.4%; magnitudes +0.05 biased, 0.15 rms.

### Measured performance (real NEOWISE W1)

`sims/real_v1`: 15 NEOWISE-R visits along the ecliptic (0.5° cutouts,
11–18 frames each, 2014–2015). Each visit has 2 injected copies (20
asteroids each, W1 13.5–17, 0.05–3 deg/day; 489 covered by ≥ 3 frames) and
3 time-scrambled copies (45 null runs). `sims/real_v2` injects on two-body
orbits seen from WISE (curved paths, 491 covered) and shares the null
runs. The detector runs with its default settings; the thresholds below
are calibrated on the scrambled nulls. Final M4 detector
(`evaluation_m4h.json`):

| | simulated (`wise_v1`) | real (`real_v1`) | real, orbits (`real_v2`) |
|---|---|---|---|
| global thresholds 3 / 4 / ≥5 frames | 9.0 / 9.25 / 8.75 | 10.25 / 9.25 / 10.25 | same |
| false detections per null run | 0.04 | 0.00 | 0.00 |
| unmatched detections per injected run | 0.04 | 0.13 | 0.07 |
| completeness W1 14.5–15.0 | 1.00 | 1.00 | 0.95 |
| completeness W1 15.0–15.5 | 0.88 | 0.95 | 0.96 |
| completeness W1 15.5–16.0 | 0.40 | 0.66 | 0.73 |
| completeness W1 16.0–16.5 | 0.02 | 0.16 | 0.30 |
| median ideal SNR at W1 15.5–16.0 | 8.6 | 14.4 | 15.1 |

The 50% point is W1 ≈ 15.9 on real data, against 15.6 simulated: real
frames are deeper than the `wise-w1` preset (~1.7× the SNR at a given
magnitude), and with the artifact handling below the real thresholds are
only ~1.1× the simulated ones. At M3 they were ~2× (20 / 16.75 / 13.75)
and the real 50% point was W1 ≈ 15.4.

- **What set the real thresholds, and what fixed it:** scattered-light
  streaks from a bright star just past a cutout edge in the bulge visit
  v012, which line up into slow tracks in every scrambled copy (streak
  mask, artifact veto); slow tracks on bright-star residuals (stationary
  test on the path's extent, star-residual vetting); and tracks resting on
  one frame (single-frame vetting). Each check removes none of the 680
  injected-asteroid detections tested.
- **Unmatched detections in injected runs** were 0.10–0.17 per visit,
  above the 0.05 target met on the held-out scrambled copies. Most
  borrowed one frame from an injected asteroid that frame release missed;
  releasing frames within 1.5 FWHM of any stronger track (`release_fwhm`)
  brings it to 0.07–0.13 at no completeness cost (confirmed in a full
  rerun). What
  remains is one event in the real frame order (v012, a 10.9 3-frame track
  on two bright-star wings and one faint source), which no scrambled copy
  reproduces by position, plus an asteroid seen in one frame only.
- **New sky** (`sims/real_v3`): 15 more visits -- 11 in the Galactic plane
  (on and off the ecliptic, including two bulge fields), plus high-latitude
  and ecliptic controls. Off the plane they behave like `real_v1`; in the
  plane the null tails are much heavier (above), mostly slow tracks
  threading faint, partly variable stars, plus a few frames with 10× the
  usual number of peaks (5% of frames, 12% of false-track frames). The
  numbers in the table above are for these ecliptic visits; see the
  threshold section for the 30-visit, held-out comparison.
- **Curved injections** (`real_v2`) are found as well as straight ones at
  W1 ≥ 15; the bright, fast ones (W1 14–15) at 0.95–1.00 (0.93–0.96
  before curved linking, which recovered 5 movers of 1.1–2.3 deg/day;
  2–5 deg/day completeness 0.33 → 0.43): close, fast movers cross a
  cutout in few frames.
- **Known asteroids:** (224) Oceana and (120) Lachesis (W1 ≈ 11.7–11.8) are
  found in every copy at score 236–264, within 0.1–0.2 px of the
  parallax-corrected SkyBoT ephemeris. (2882), at a stacked SNR of 12, is
  now found too (11.3); M3 lost it to an edge-pixel outlier.
- **Accuracy:** 0.27″ median / 0.39″ rms in position on `real_v1`, 0.32″ /
  0.60″ on the curved `real_v2`; 0.3–0.6% in rate; 0.17–0.28° in position
  angle; magnitudes −0.01 mag biased, 0.05–0.07 mag rms (aperture
  correction; M3 was 0.14 mag faint).
- **Cost:** ~3–6 min per visit on 32 cores, plus one run for the guard's
  scrambled copy. The full sweep (75 runs, `-j 4`) takes
  ~5 h.

## WISE/NEOWISE data (`neowise`)

```bash
python -m neowise visits 152.09 11.47                 # visits covering a position
python -m neowise fetch 152.09 11.47 --visit 2        # 0.5 deg cutouts + known.json
python -m neowise fetch 152.09 11.47 --band 3 --size 0.6   # W3 (12 um), cryogenic 2010
python -m neodetect detect data/neowise/<pos>/<date>  # search; labels known objects
python -m neowise inject <visit> -o OUT --n 20        # synthetic asteroids in real frames
python -m neowise scramble <visit> -o OUT             # null test: frame times permuted
python -m neowise sweep data/neowise/*/* -o sims/real_v1
python -m neodetect evaluate sims/real_v1             # completeness / false alarms on real data
python -m neowise survey sims/survey_w3_v1            # fetch + search + review many visits (W3, resumable)
python -m neowise campaign run OUT --max-visits 200   # unattended W3 + W4 campaign, 10-17 h (test batch)
python -m neowise campaign status OUT                 # progress and projected time to finish
python -m neowise campaign pause OUT                  # free the GPU now; `resume` to continue
python -m neowise reviewer OUT                        # web page: blind review of every detection
python -m neowise skymap OUT [--uncatalogued]         # sky map PNG of the confirmed and likely asteroids
python -m neowise plots OUT                           # result and check plots (PNGs) in OUT/plots
python -m neowise report OUT                          # PDF report of the results and findings (OUT/report.pdf)
python -m neowise orbit <visit> [--prior FILE]        # astrometry, spacecraft positions, ranging orbits (a campaign step)
python -m neowise orbit-prior OUT                     # population prior for orbits from JPL SBDB (OUT/orbit_prior.json)
python -m neowise orbit-check OUT                     # campaign orbits of catalogued asteroids vs their real orbits
python -m neowise repeats OUT [--no-orbits]           # group detections of one object, one orbit from all of them
python -m neowise precovery OUT                       # catalogued asteroids seen before the MPC's first record of them
python -m neowise digest2 OUT                         # digest2 NEO scores (H from W3), compared with P(NEO) in the
                                                      # report and paper (needs the digest2 package and model)
python -m neowise wise-lists OUT                      # from IRSA: WISE's own known-asteroid detections per frame, and
                                                      # NEOWISE's diameters (for the "What it's worth" plots)
python scripts/paper_outline.py OUT [--journal mnras|aastex] # outline with the campaign's current numbers: Markdown,
                                                      # and LaTeX for Overleaf (OUT/paper/overleaf/main.tex + media/)
```

**Survey** (`survey.py`): `neowise survey OUT` takes fields (`--fields
FILE`, lines `ra dec`) or an ecliptic grid (`--lon-step`, `--lats`), and
for each fetches its visits in the band (W3 by default, with the W4 twin
for confirmation and the joint filter), runs `detect` (real-WISE defaults)
and `review --list` (cutout sheets of suspects). Fetching waits out IRSA
outages and skips frames the archive lacks; searches run as subprocesses,
`--jobs` at a time. State is in `OUT/survey.json`, so it resumes;
`OUT/suspects.txt` lists each suspect with its sheet as found. A first
batch, 120 ecliptic fields every 3 deg (146 visits, January-July 2010, W3
alone for most): 1600 detections, 1593 catalogued asteroids, 6 suspects --
3 strong (16 / 10 / 15 frames, W4 track scores 6.0 / 4.2 / 8.2, no
catalogued object or known comet matching) and 3 doubtful (just above
threshold, W4 <= 2.3: noise, and tracks through catalogued asteroids).

**Campaign** (`campaign.py`, `reviewer.py`): the survey made unattended,
for all of the 2010 W3 + W4 data. `neowise campaign run OUT` tiles
|ecliptic latitude| <= `--lat-max` (default 10; 90 = whole sky) with
0.6 deg fields, worked in a fixed random order so a first batch
(`--max-visits N`) is a fair sample; `campaign status` then projects the
time for the rest. A larger `--lat-max` later adds fields after those done.
`--wide-share 0.25` also adds the fields beyond `--lat-max` (up to
`--wide-lat-max`, default 90: the poles), in their own random order, and
gives them 25% of the search time: each next visit comes from the band
behind on its share of the seconds searched since the mix began (time,
not visits: far from the ecliptic WISE saw each field many more times).
Searches take fetched visits first in, first out; `campaign status` shows
each band's progress and the share so far, and projects the time left for
the near band at its 75%.
Each visit: fetch W3 and its W4 twin, `detect` (joint W3 + W4; W3 alone
without W4), `review --list` (catalogue match), the **W4 gate**, the
**orbit step** (`neowise orbit`, below) and blind cutout sheets of every
detection (`neowise sheets`). The gate scores each track in the W4 frames:
a suspect passes with >= 3 (`--w4-min`). It also saves each track's W4
photometry (`w4_phot` in `detections.json`: total flux and error in native
DN, aperture-corrected as the detector does, Vega magnitude, per-frame
fluxes; `confirm.forced_photometry`), whose ratio to the W3 flux is the
thermal colour the orbits use. The search keeps the calibrated weighting
(W3 + 0.56 W4: W4 is the noisier band), and the W4 score is shown at
review. `--stack-rate-max` is 0.25 deg/day: at 3 deg/day the three test
fields took 15-20x longer and found nothing more.

- **Fetching:** `--fetchers 3` threads download visits at once, each
  visit's two bands together (2 connections per band, so 12 to IRSA in
  all). Fetchers claim a visit and its field in memory so no two take the
  same one; a visit interrupted mid-download stays queued. SkyBoT is asked
  once per exposure epoch and the answer shared by W3 and W4 (each band
  works out its own pixel positions), at most 4 queries at once in the
  whole campaign. Downloads were the bottleneck: with one fetcher the
  campaign did ~13 visits an hour; with three, ~31 (sustained over 22 h,
  12-13 Nov 2026), with the searches still idle 30% of the time waiting
  for data.
- **Request limiter** (`query.Limiter`, `query.IRSA`): IRSA answers HTTP
  503 at once (~0.2 s) when too many requests arrive together: a front-end
  limit, not slow cutouts (a successful 0.6 deg cutout takes ~1.5 s, a full
  frame ~3 s and 3x the bytes, and both get the same 503s). With
  exponential backoff (3-48 s, then 2 min before retrying the visit) a
  fetcher spent ~6 min per visit, of which ~1 min was transfer. Now every
  request to IRSA in the process takes a slot from one shared limiter whose
  size adapts: each success adds 0.2/limit, each 503 cuts it by 30% (at
  most once per 2 s), between 1 and 12 (the 12 connections approved),
  starting at 6. A refused request is retried after a short jittered pause
  (1 s growing to 15 s, or the server's Retry-After, up to 60 s), up to 60
  times, without failing the visit. Other failures (timeouts, other 5xx)
  keep the exponential backoff. Each fetched visit logs its time and the
  limiter's totals (requests, refused, limit, in flight). In a test while
  the old-code campaign was also downloading, two visits (210 files)
  arrived in 152 s, ~76 s each.

- **Automate:** `--automate` runs around the observatory's detection
  runs instead of by the clock (`automate.py`, the SLAVEMSG protocol of
  IDS_tools' `automate_night.py`, UDP 17633 from 10.24.8.10): searches stop
  on SLAVEMSG_DETBEG and start `--resume-delay` (30 min) after
  SLAVEMSG_DETEND. It waits for a DETEND before starting; `--automate-now`
  starts at once. `neowise slavemsg detbeg|detend` sends one by hand.
- **Hours:** without `--automate`, works only within `--hours` in the `--tz` time zone (default 10-17 America/Toronto; the machine clock is UTC); a search
  running at the end of the window is stopped and redone the next day.
- **Pause:** `campaign pause OUT` (or the review page's button) kills the
  running searches within seconds, which frees the GPU; `campaign resume`
  continues. The campaign also pauses itself while another program holds
  >= 300 MiB of GPU memory (`--yield-min-mib`; RustDesk's ~140 MiB encoder
  context is ignored, `--yield-ignore`).
- **GPU share:** searches run with `NEOFIND_GPU_LIMIT` = `--gpu-limit`
  (0.8): the CUDA kernel idles after each launch (nvidia-smi reads ~77%) and
  CuPy's memory pool is capped at 80% of the card.
- **Registration and preprocessing on the GPU** (`neodetect/xp.py`): with
  the CuPy stack backend, `register` and `preprocess` run on the GPU too
  (`NEOFIND_PREP_GPU=0` keeps them on the CPU). The same code serves both:
  CuPy arrays go through NumPy's functions, and only the `ndimage` filters
  and array creation name their module; the GPU filters sum in double, as
  SciPy does. On real visits the registered frames and masks are identical,
  the SNR maps agree to ~5e-5 and the detections are the same (scores
  within 1e-4). The frames' sky, star sharpness and connected-region shapes
  stay on the CPU. Pixel maps between a frame and the grid (`pixel_map`)
  are computed exactly every 16 px and interpolated with a bicubic spline
  (within 2e-6 px of astropy's iterative SIP inverse; any cell whose
  midpoint misses by over 1e-4 px is computed exactly), on the CPU and GPU
  paths alike. Together, registration and preprocessing went from ~30 s to
  ~8 s on a W3+W4 visit; as each visit is searched twice (the real search
  and its null calibration's scrambled copy), ~40 s of a visit's ~3 min.
  Run elsewhere (the confirm step, the daily ranking), they stay on the CPU.
- **Resuming:** all state is in `OUT/campaign.sqlite`, updated as each step
  finishes; after a crash `campaign run OUT` requeues the interrupted
  searches and kills any it left running. `scripts/neofind-campaign.service`
  and `scripts/neofind-reviewer.service` (systemd user units) start the
  campaign and the review page at boot and after a crash; see `scripts/SERVICE.md`.
- **Archive failures:** a visit whose downloads fail 3 times in a row (2 min
  apart) goes back in the queue for an hour and the next visit is fetched,
  so one stuck visit doesn't hold up the rest; after 12 such tries it is
  failed (`campaign retry-failed OUT` requeues it). When 3 visits in a row
  fail, the archive is taken to be down and fetching waits 10 min.
- **Disk:** a searched visit's W4 FITS files are deleted at once, its W3
  ones (~20 MB) when nothing in it is uncatalogued, or once every
  uncatalogued detection has a verdict and none is confirmed or likely
  (`--keep-fits` keeps all); detections, logs and sheets stay. Everything
  the orbits need (per-frame positions, spacecraft positions, W4 fluxes)
  is saved in `detections.json` before the files go.
- **Backfill:** `campaign backfill-sheets OUT` queues visits searched
  before the review was blind to be fetched again for their blind sheets
  (no new search; they go first and don't count against `--max-visits`).

`neowise reviewer OUT` serves http://127.0.0.1:8765, a **blind** review:
every detection, catalogued asteroid or not, in a random order, with its
cutout sheet (no catalogue name on it), W4 score and track; Confirm (C) /
Likely (L) / Discard (D) / Skip (S) / Undo (U), with a note. The catalogue
match (the asteroid's name and number, or "not catalogued") is hidden in
"To review" and "All" and shown once a detection has a verdict: under Confirmed,
Likely, Not catalogued (confirmed or likely, no catalogued asteroid
there: the possible discoveries), Discarded and Results (the verdicts
against the catalogue). Likely on a catalogued asteroid is recorded as
confirmed (the catalogue settles that it's real; the page still says
"Likely", so the review stays blind), and so is a likely detection that a
catalogued asteroid is later matched to. Verdicts go to the database and to the visit's
`review.json`; `OUT/confirmed.csv` (the final list: confirmed and likely,
with the catalogue match) is rewritten after each.

**Several reviewers** can share the page, together or in turn, even on
one computer and login: each browser tab asks for the reviewer's initials
(kept for that tab only; Switch changes them) and every verdict is
stored with them in the `reviews` table, in `review.json` and in the
`reviewers` column of `confirmed.csv` and the MPC export's list. The first
verdict on a detection takes it off everyone's list. A detection open in
one tab is held for 10 minutes (`CLAIM_S`), so another tab skips past it.
If two verdicts land anyway, a confirmation wins and the detection goes
to **Disputed**. Undo takes back only your own verdict. **Judged by**
filters the result tabs and the sky map to one reviewer. **Reviewers**
shows each one's counts, possible discoveries, test-card accuracy,
points and the last 30 days, and how often two reviewers agreed.
Verdicts from before there were initials were given to one reviewer with
`neowise reviewer OUT --attribute MJM` (run once, with the page stopped).

**P(real)** (`neowise rank OUT`, `neowise/rank.py`) ranks the
uncatalogued detections by how likely they are real, beyond the track
score (which hardly tells them apart once past the threshold: AUC 0.54 on
the reviewed ones). It uses how the signal is spread over the frames: the
frames in the stack, the best frame's share, the agreement of per-frame
and half-stack fluxes, the frame-to-frame spread of the noise along the
track; never the score or the motion. A regularised logistic regression
learns real from catalogued asteroids and confirmations, false from
time-scrambled copies of the visits (false by construction) and discards;
cross-validated AUC on the reviewed ones 0.89. The prior comes from the
review until scrambled copies of past visits (`--past N`) give at least 20
false detections passing their search's thresholds. Phase 2
(`neowise/rankimg.py`, `--images`) measures each detection on its W3
images (PSF fit and size of the stack, the two half-stacks' positions,
the score off the track's velocity, the static sky); its model is used
only where it beats the frames' model on the same reviewed detections
(so far it doesn't: 0.89 against 0.91). P(real) is shown on the result
tabs (Not catalogued is sorted by it), never in To review or All;
`neofind-rank.timer` updates it daily (`scripts/SERVICE.md`).

Only ~3% of the detections aren't catalogued, so reviewing everything
means ~30 catalogued asteroids for each possible discovery. **To review**
holds every detection not catalogued that is still waiting and 2
catalogued ones still waiting for each (`KNOWN_PER_UNKNOWN`), plus every possible
precovery (a catalogued asteroid seen before its first observation, from
`precovery.json`: these need a verdict to be reported), in the same
random order.
The catalogued ones are picked by a fixed hash of their id (`_pick`) that
is unrelated to the queue order, so they are spread evenly through it and
a card's position says nothing. That is enough to keep the review blind
and to measure the reviewer's accuracy on them (Score & reveal). As the
uncatalogued ones get verdicts, catalogued ones drop out of To review, the
last-picked first; once no uncatalogued detection waits, it is empty.
Catalogued detections with a track score above 50 (`AUTO_CONFIRM_SCORE`)
are confirmed as soon as the reviewer sees them, with no reviewer named and
the note "auto: catalogued, score > 50"; they never reach To review.
**All** holds every detection still waiting, catalogued or not, in the
same blind order: the ones To review leaves out are reviewed there if at
all. Their verdicts aren't needed for the possible discoveries; for the
plots and precoveries, confirming a catalogued asteroid adds it to the
confirmed set.

**Include not reviewed** (a header checkbox, remembered by the browser)
puts every detection not discarded into the sky map, the plots and the
PDF report (`all=1`; `plots.ALL`, `plots.chosen`). A detection not
reviewed is drawn as what it most likely is: a catalogued one as
confirmed (so it joins the heatmaps), any other as likely (a ring).
Tooltips and tables say "not reviewed", and clicking one opens it in All.
Discovery dates aren't looked up for the detections not reviewed (that
would be thousands of JPL queries), so "Before discovery" counts them as
still to look up. The report then also lists the ~400 uncatalogued
detections not reviewed, with their sheets: it takes 1–2 minutes and is
~45 MB. This shows which waiting detections are catalogued, so it gives
away the answer for those cards: keep it off while reviewing.

**Score & reveal** (`game.py`; the "Score & reveal" checkbox in the
header turns it off). Everything happens after the verdict, so the review
stays blind:

- **Reveal.** Above the next card, what the last one was: the catalogued
  asteroid, a precovery (how many years before the MPC's first
  observation, and whether it improves the orbit, from `precovery.json`),
  near a catalogued one, or nothing catalogued (a possible discovery), and
  whether other searches found it too.
- **Test cards and accuracy.** Catalogued asteroids in the queue are
  test cards whose right answer is "real" (confirm or likely). The 12th
  card, then every 20th, is a **decoy**: a catalogued asteroid's track
  with its motion reversed (mirrored through its middle-epoch position),
  cut from that visit's images, with the real detection's score, rate and
  frame z values on it but nothing moving along the track. The right
  answer is "discard". Frames where the reversed track is off the image
  are left out, as the search does; a decoy keeps at least 5. The header
  shows "Real ones kept" and "Decoys caught": the reviewer's measured
  accuracy (hover for the last 50 of each). Decoys test whether the
  verdict comes from the images rather than the numbers. They are cleaner
  than the artefacts a real search finds (stars, cosmic rays, latents), so
  "Decoys caught" is an upper bound.
- **Points**, by what the card was worth to the search, whatever the
  verdict: catalogued 1, near a catalogued one 2, nothing catalogued 5;
  +1 for each other search that found it; +10 for a precovery that
  improves the orbit (+3 if barely); +1 for a catalogued test kept, +3 for
  a decoy caught. Only a first verdict scores; undo takes the points back.
- **WISE's own discoveries.** The header also counts the catalogued
  asteroids confirmed or called likely (each once) that WISE itself
  discovered in its 2010–11 survey, as a share of those with a credited
  discovery (the numbered ones). It uses the discovery records the
  Plots tab already looks up in JPL's Small-Body Database
  (`discovery_cache.json`): credited to WISE and dated before 2 Feb 2011,
  so NEOWISE's later discoveries don't count. A test card that was one
  says so in its reveal. It counts every verdict, including those given
  before Score & reveal existed (184 of 6,431, 2.9%, on 17 Nov 2026). The
  MPC's numbered-asteroid list credits 10,077 discoveries to WISE in
  2010–11.

Values aren't shown before the verdict, and the queue isn't sorted by
them: either would reveal which cards are uncatalogued. Everything lives
in `OUT/game/` (`settings.json`, `game.sqlite`, the decoys' sheets).
Decoys never reach the campaign database, `review.json`, `confirmed.csv`
or the MPC export. With it off, no decoys come up and nothing is recorded;
the points so far are kept.

**Repeats** (`repeats.py`). Neighbouring fields overlap and their visits
share exposures (e.g. 7 of 17), so an asteroid in the overlap is found by
both searches, the visits' reference times ~13 h apart; a day or two
later the next scans may find it again. After each visit the campaign
groups such detections (`grp` in the `candidates` table) by position
and motion only, never by catalogue match, so the review stays blind.
Two detections are one object when, carried along one's motion to the
other's time, they are within 15" + 20"/day² × Δt², their motions agree
to 20% of the faster, and they are at most 3 days apart. On the
campaign's 157 pairs of detections of one catalogued asteroid within 3
days (13 Nov 2026) that matched all 157, and no two different asteroids
among 365,698 pairs within 3° and 3 days. Detections of one asteroid
weeks or months apart are separate observations and are not grouped.
"To review" shows one detection per object (its strongest); "Also found
in N other searches" opens the others' cutout sheets. A verdict (or undo)
applies to every detection of the object, and a repeat found after its
object was reviewed gets that verdict; each detection still counts in
the results and plots of detections. Each object gets **one orbit fit**
from all its detections' positions (`orbit.orbit_group`): a longer arc
than either visit's alone. A position measured on an exposure two visits
share counts once (the one with the smaller error); the thermal
constraint uses the strongest detection's fluxes. The fit replaces each
member's `orbit` in `detections.json` (with `group`: the members, the
exposures used), and its own is kept as `orbit_single`. The orbit plots,
tables and validation count each object once. `neowise repeats OUT`
groups and fits detections recorded before this existed. The MPC export
writes one tracklet per object (trkSub from its lowest detection id),
each exposure once.

The search itself also had a source of repeats: duplicate tracks were
removed before the final re-fit of each track's path, and the re-fit
could bring two tracks onto one path (Mimosa as two detections 0.4"
apart on the same 8 frames). Tracks are now compared again after the
re-fit and the weaker of two on one path dropped
(`n_merged_after_refit` in the search's stats).

"Export for MPC" asks for the submitter's name (and institution, measurers,
observers; kept in `OUT/mpc.json`) and writes
`OUT/mpc/neofind_C51_<time>.psv`, ADES PSV for submission to the MPC: the
confirmed detections not catalogued (optionally the likely ones too), one
tracklet each with trkSub `NF` + the detection's id in base 36 (the same
in every export), station C51 with WISE's geocentric position per frame,
astCat 2MASS, no magnitudes (W3/W4 aren't ADES bands); the `.csv` beside
it says which detection each trkSub is. Check the file with the MPC's
PSV test page before submitting it. Ticked, it also includes the
**precoveries** (below) under their permID or provID; their spacecraft
positions come from what the orbit step saved, so they need no FITS.
Positions are those **measured on each frame** (the orbit step's
per-frame PSF fits, `astrometry` in `detections.json`) where a detection
has at least 3, with rmsRA/rmsDec = hypot(1.23 x the fit's error, 0.38"):
calibrated against JPL Horizons (below). A detection with fewer (its FITS
deleted before the orbit step measured it, or too faint on most frames)
gets 3 positions on its fitted track, first, middle and last, at 1.0"
each. The track's positions all lie on one fitted path and share most of
their error: reported for every frame with each frame's own small error,
an orbit fit would count them as that many independent measurements and
trust the tracklet 2-4x too much. The `.csv` beside the file says which
each tracklet has (`positions`: measured or track). On the campaign's
data (16 Nov 2026): of the 96 confirmed detections not catalogued, 65
have measured positions and 31 the track's 3 (410 rows, against 877 when
every frame's track position was reported); of the 41 precoveries that
improve an orbit, 32 and 9 (196 rows, against 469). `neodetect review
--ades` still reports the track on every frame.

**Astrometry checked against JPL Horizons** (16 Nov 2026). 300 numbered
asteroids with precise orbits (Horizons' 1 sigma < 0.2"), one per visit,
2,648 frames, against Horizons from WISE (`500@-163`) at each frame time:

| | along the motion | across | per-object offset (along / across) | within an object |
|---|---|---|---|---|
| track positions (2,648 frames) | +0.02" | -0.22" | 0.45" / 0.75" | 0.25" / 0.31" |
| measured positions (1,067 frames, 146 objects) | +0.02" | -0.15" | 0.54" / 0.71" | 0.50" / 0.56" |

(offsets: mean; spreads: robust standard deviations.) No timing bias. Most
of a track's error is one offset shared by all its frames, so a tracklet's
mean position is good to ~0.6" per axis (rms) however many frames it has.
Measured positions scatter more frame to frame but are independent
measurements; their fitted errors were 1.5x too small (normalized
residuals 1.51), and hypot(1.23 x error, 0.38") brings them to 1.01.

The offset across the motion is a northward offset in Dec (+0.23" track,
+0.21" measured, on the same frames), larger for slow movers (+0.53" /
+0.40" below 0.15 deg/day; +0.07" at 0.2-0.25 deg/day) and in no
particular part of the detector. Since the positions measured on each
frame show it as well as the search's track, it isn't the search: it is
in the frames' own astrometry (WISE's L1b WCS, tied to 2MASS) or in what
they are compared with. It isn't corrected: a correction to submitted
positions needs its cause. Re-fitting each frame's WCS to Gaia DR3 at the
2010 epoch would test the first.

**The W3 centroid offset** (3 Dec 2026). The catalogued detections'
offsets from SkyBoT, per frame, showed two lobes: one offset fixed in the
detector's frame, (−0.08, −0.19) px, seen on the sky in WISE's two scan
directions (+y toward PA ~345° or ~165°). Field stars show most of it,
(−0.060, −0.113) px against the WISE catalog, so it is the Gaussian fit's
centroid convention (item 8 above), not the asteroids or SkyBoT. New
detections are corrected in the detector. The ones found before are
corrected in the astrometry plot and statistics only (`plots._centroid_fix`:
each frame's pixel-to-sky matrix fitted to SkyBoT's x, y and sky positions
on it); their stored positions, `detections.json` and MPC exports are not.
The lobes merge into one; ~0.2″ in y remains for asteroids alone. The
Horizons check above predates the correction.

**Precoveries** (`precovery.py`, `neowise precovery OUT`). Is a 2010
detection of an asteroid "discovered" years later worth reporting? Mostly
not, as it turned out (13 Nov 2026):

- Of the 212 confirmed detections whose asteroid was credited as
  discovered after 2010 (JPL), all have well-determined orbits (condition
  code 0, arcs of 9+ years) that put the 2010 position to ~0.06" (1
  sigma), far better than one WISE track; adding ours changes the
  uncertainty in a by 0.5% (median, at most 8%). 175 of them have
  observations from 2010 or earlier on record already, often WISE's own,
  reported in 2010 and linked to the later discovery since.
- Of the ~13,600 catalogued asteroids detected, 14 have poor orbits
  (condition code 3-9). Seven are WISE's own 2010 discoveries, never seen
  again: the MPC's record of each is WISE's observations of the same days,
  and most of our tracks' frames are already in it (56 of 67).
- JPL's orbit can lag the MPC's record: 2025 EF12 had a 17-day JPL arc
  (condition code 7; Horizons' 2010 3 sigma 15 deg) but MPC observations
  from 2019-2026, and SkyBoT's prediction, from the longer arc, matched our
  track to 1.6". Likewise 2015 JZ29, 2025 NO202 and 2026 RX146.

`neowise precovery OUT` finds those worth reporting. One bulk query to
JPL's Small-Body Database (no designations sent) lists every asteroid
first observed after WISE began or with condition code >= 3, with its
record's first and last observation; the catalogued detections of those
asteroids made before their first observation, or of a poor orbit, are
checked further (273 detections of 272 asteroids). So are detections
*near* a catalogued asteroid's prediction but off it (`near-known`), under
that asteroid's name: an uncertain 2010 prediction puts the asteroid off
it. 2026 AW11 (first observed 2016, three oppositions) was 5.6" from its
prediction, inside JPL's 2010 3 sigma of 26" by 6.3": verified, a sixth
year added to its arc, and only checked once near-known detections were. For each, the MPC's
observations of it (`get-obs`, the designation only): are any of the
track's exposures already reported (C51 within 2 s), and does the record
start after it? And JPL Horizons from WISE (`500@-163`) at each frame time
(designation and times only): the predicted position and its 3 sigma. The
identification is *verified* when the 3 sigma is under 60" and the track
within max(3 sigma, 5"), *inconsistent* beyond that, and otherwise rests on
SkyBoT's match alone (*SkyBoT-only*: JPL's 2010 position too uncertain to
check, or no covariance). The answers are kept in `OUT/precovery.json`
(`--recheck` asks again; `--refresh-jpl` repeats the bulk query).

First run: 263 of the 273 detections are earlier than the MPC's record
and none of their exposures are in it (by a median 3.3 years; a median
27% longer arc); 267 identifications verified, 6 SkyBoT-only, none
inconsistent. On the 213 whose 2010 position Horizons knows to < 1" (3
sigma), our track positions are off by 1.25" (median; 95% within 2.7"):
per frame +0.07" along the motion (no timing bias) with a 0.74" scatter,
-0.27" across it with 0.99" (40 detections, 423 frames). A track places
the asteroid to ~0.6" (its frames share most of their error; the larger
check above), which adds little where Horizons' 1 sigma is already below
0.5"; that was the case for 222 of them. Precoveries that improve an orbit (3 sigma >= 1.5"): 41, among
them 2021 GO146 (5 years -> 16), 2021 UZ133 (confirmed; 11 -> 16), 2015
AY310, 2021 QT28 and 2020 BW180 (3 sigma 10-48"). For 2021 GO146, the
covariance mapped to 2010 (two-body, linear) shrinks sigma(a) about 30x
with our track added.

A precovery is exported when it was confirmed (or likely, with that
box) at review, it is earlier than the MPC's record and in none of its
exposures, the identification is verified (SkyBoT-only ones with their
own box), the orbit step saved its frames' spacecraft positions, and it
improves the orbit (all of them with their own box). The visits of the
useful ones without spacecraft positions were queued to be fetched
again for the orbit step. Nothing is sent to the MPC: the export writes
a file to check and submit by hand. Our orbit fits (above) can't join a
2010 track to a 2025 orbit (that takes a fit over years with the planets'
perturbations); that happens at the MPC and JPL once the observations
are submitted.

The Sky map tab (or `neowise skymap OUT`, a PNG; `--uncatalogued`,
`--confirmed-only`, `-o FILE`) shows where the confirmed and likely
detections are: Hammer-Aitoff, equatorial, RA increasing to the left;
orange where no catalogued asteroid is, blue where one is, rings for
likely; the fields searched in grey, the ecliptic and the band's edges.
"Only not catalogued" keeps the possible discoveries; hovering a dot
names it, clicking opens it in its tab; "Download PNG" saves the map.

**Crowded plots as heatmaps** (`heat.py`; the page's `heatCells`). Where a
plot has more than 500 points of one kind, they are drawn as a heatmap
instead: the number per cell, on a log scale, in viridis (purple: few;
yellow: many). That is the confirmed catalogued detections on the sky map,
the motion plots and the astrometry plots (and, in the astrometry PNG,
every observation), and the confirmed main-belt asteroids on the
solar-system plot. Backgrounds of catalogued asteroids stay grey, light to
dark (the solar-system plot's, the orbit plots', and the page's astrometry
observations under its detections), so they don't compete with a viridis
layer. The detections not catalogued (filled: confirmed; rings: likely)
and the likely catalogued ones (rings, with a white halo to show on the
heatmap) stay points, on top. The
legend shows the shaded key and the count per cell it runs to; on the
page, hovering a cell gives its count and up to three of its asteroids.
With 500 or fewer, the plots show every point as before.

**PDF report.** The review page's "PDF report" button (or `neowise report
OUT [-o FILE] [--confirmed-only] [--no-lookup]`, `report.py`) makes a PDF of
the results in about 10 seconds. Page 1 has a summary and the significant
findings, worked out from the plots' numbers:
- the detections not catalogued, with the ones moving unlike a main-belt
  asteroid first;
- the asteroids WISE saw before their discovery;
- the detection limit;
- the astrometric offset;
- how many unreviewed detections are expected to be real;
- warnings about false tracks near the galactic plane and about
  suspiciously bright detections.

After that come a table of the detections not catalogued (with the orbit
type of any catalogued asteroid near one), the sky map (all detections,
then those not catalogued), every plot with a caption, the orbit fits of
the detections not catalogued with the tables of how such fits do on
catalogued asteroids (see Orbits below), the list of asteroids seen before
discovery with each one's orbit type (SkyBoT's class), and how the results
were made. The cutout sheets of the detections not catalogued come last,
after every plot and table, as they do on the Plots tab.

**Arc and time span.** Each detection also has its arc: the angular
distance from the first to the last frame its track was measured on
(`arc_arcsec`), and the time between them (`span_hours`). They are shown
next to rate and PA in the detail view, the tooltips, the gallery, the
report and `confirmed.csv`.

The Plots tab (or `neowise plots OUT`, PNGs in `OUT/plots`; `-o DIR`,
`--only NAME...`, `--confirmed-only`) has the results (`plots.py`):

- **Completeness**: of the catalogued asteroids that crossed a searched
  field on at least 3 frames, the fraction found, against the signal the
  detector measures on the asteroid's predicted track (what a perfect
  search would score), then, for those with a signal of 10 or more, by
  rate and by orbit class. This is the search's detection limit.
- **Motion**: each confirmed or likely detection's motion along and
  across the ecliptic (deg/day). Catalogued main-belt asteroids form a
  clump; a detection not catalogued far outside it (σ: its distance in
  units of the clump's robust spread) doesn't move like a main-belt
  asteroid, the first sign of an NEO.
- **Orbits**: the orbit fits of the detections not catalogued (see
  *Orbits from single-visit arcs* below). Left, from ecliptic north, each
  one's most probable orbit (dashed when the fit is only fair or poor) and
  where its 30 sample orbits put it at the time; those that are likely NEOs
  under both priors drawn thicker and labelled. Right, e and i against a,
  medians with 68% ranges, over the catalogued asteroids' orbits, with the
  q = 1.3 AU line. Under it: the table of fits (quality, prior shown,
  a, e, i, q, distance from the Sun, P(NEO) with the prior and with the
  flat one), and the validation tables (fits of catalogued asteroids
  against their catalogued orbits; distance from the Sun with and without
  the thermal colour; fit quality; the thermal model check). Validation
  rows with fewer than 20 asteroids aren't shown.
- **Astrometry**: the catalogued detections' positions minus the
  catalogue's (SkyBoT, shifted to the spacecraft), per frame and per
  detection, against track score: what the MPC submission's positions
  are worth. Ephemerides worse than 2" are left out.
- **Before discovery**: a histogram, per catalogued asteroid confirmed (or
  likely), of its discovery date minus the date of the earliest WISE image
  it was found on; right of zero, WISE saw it before it was discovered.
  Numbered asteroids use their credited discovery date from JPL's
  Small-Body Database (only the number is sent, one query at a time;
  cached in `OUT/discovery_cache.json`, looked up in the background by the
  review page and up front by `neowise plots`). Unnumbered asteroids have
  no credited discovery, so the date their provisional designation encodes
  (the middle of its half month) stands in, shaded separately. The table
  under the chart lists those seen before discovery.

then what the search is worth (`value.py`; drawn on the server, PNGs at
print size, 7 inches wide, with a sentence of the current numbers each):

- **Stacking against single frames**: each detection's track score
  against its strongest single frame (the detector's z on each frame used;
  score ~ sqrt(sum z^2)), and how many frames reach 5σ. Below 5σ on every
  frame, or on fewer than 5 frames (what WISE's moving-object pipeline
  needed), only stacking finds it.
- **Recovery**: of the catalogued asteroids on a searched field, the
  fraction found by predicted V and by absolute magnitude H (from V, the
  distances and the phase angle, H-G with G = 0.15), by orbit group, with
  the diameter at albedo 0.1 on a second axis.
- **Against WISE's catalogue**: the same asteroids (on 5+ frames) found
  here, against those WISE's single-exposure catalogue detected on 5+
  frames (IRSA's Known Solar System Object Possible Association List,
  `allsky_4band_p1ba_mch` and the 3-band one, fetched per frame by
  `neowise wise-lists OUT` into `OUT/wise_assoc.json`: one connection,
  ten visits a query, ~1 h for 3,700 visits). Only asteroids known when
  WISE's list was made (2012) can be compared.
- **Orbit gain**: JPL condition codes of the catalogued asteroids found,
  and for those found before their first observation on record, the arc
  on record against the arc with the detection (JPL's record from
  `precovery_jpl.json`, Horizons' 3 sigma from `precovery.json`).
- **Sizes**: NEATM diameters from the W3 flux (beaming 0.79 + 0.011 per
  degree of phase), against NEOWISE's (`neowisesbpropv2`, one query, in
  `OUT/neowise_diameters.json`), and against distance from the Sun; the
  detections not catalogued at their orbit fits' distances. This search's
  W3 magnitudes read ~0.6 mag fainter than WISE's catalogue for the same
  asteroids on the same frames (measured from WISE's list, `w3_offset`),
  so they are put on its scale first; after that the diameters agree with
  NEOWISE's to ~10% (scatter ~14%). The offset itself is not explained yet.
- **Funnel**: frames, trial tracks, refined tracks, detections, catalogued
  or not, reviewed, judged real, precoveries.
- **Yield**: cumulative detections against visits searched, and per field
  by ecliptic latitude, projected over every field of the sky.
- **Review reliability**: from the game's blind record, by track score:
  catalogued test cards called real, decoys discarded, and cards not
  catalogued called real.
- **Real share** (`purity.py`): how many of the uncatalogued detections
  are real, by verdict, by track score and by number of frames. The
  catalogued test cards show how a real object of each score and frame
  count is answered; the uncatalogued cards in the same cell are fitted
  as a mixture of such real objects and false ones (answered with one mix
  of their own in every cell). 95% intervals from a bootstrap, with how
  often a false one is confirmed (which the data hardly constrain) drawn
  from its likelihood; the fit by score alone is kept for comparison.
  Two checks independent of the review: chance alignments in
  time-scrambled copies of past visits, and detections found again in
  another visit more than a day later against what catalogued asteroids
  of the same score show. Cached in `OUT/purity.json`, refitted after
  100 new blind answers or 12 hours (about a minute).

The review page computes the plots' data at most once a minute, or again
when its own verdicts or the lookups' files change.

and checks on the search:

- **Scores**: detections by track score and verdict, and per score the
  fraction of those reviewed judged real. The review order is random, so
  this estimates how many of the detections not yet reviewed are real.
- **Brightness**: W3 magnitudes, catalogued (a histogram) against not
  catalogued (each one).
- **Galactic latitude**: detections per visit by the field's galactic
  latitude; crowded fields near the plane make false tracks.
- **Along the ecliptic**: each visit by ecliptic longitude (catalogued
  asteroids on the field, found, and detections not catalogued), the
  galactic plane's crossings shaded.
- **Solar system**: where the catalogued asteroids found were, seen from
  ecliptic north, by orbit class, from their catalogued distances; grey,
  every catalogued asteroid on a searched field; the Earth's path.
- **Progress**: visits searched and detections over time, from
  `campaign.log`, the times the campaign wasn't searching shaded (outside
  the hours, a detection run, paused, not running).

and, last on the tab, after every plot and table:

- **Cutout sheets**: the cutout sheets of the detections not catalogued,
  the most unusual motion first.

Hovering a point says what it is; clicking a detection opens it. What
each visit contributes is read once from its `detections.json` and
`known.json` and kept in `OUT/plots_cache.json`.

### Orbits from single-visit arcs (`orbit.py`)

A WISE visit sees a mover for about a day: the confirmed and likely
detections span ~22 h on ~9 frames, moving ~0.2-0.3 deg/day. Over that arc
the path barely curves, so Gauss's and Laplace's methods (which need the
curvature to find the distance) fail or give precise-looking nonsense. The
orbits are instead found by **systematic ranging**, the method of JPL's
Scout and of Find_Orb for short arcs, with two constraints specific to
these data: the spacecraft's measured position, and the W3/W4 thermal
colour.

**Inputs, saved by the campaign before the FITS are deleted** (`neowise
orbit`, the step after the W4 gate; `orbit.orbit_visit`):

- *Per-frame astrometry* (`astrometry` in `detections.json`): on each
  frame the detection used, a Gaussian PSF (FWHM 6.5" in W3) plus a
  constant background is fitted by weighted least squares (weights from the
  `unc` map, masked pixels left out) within 4 px of the track's position.
  The position's error comes from the fit's covariance, inflated by the
  reduced chi-square when that exceeds 1, plus a 0.25" floor in quadrature;
  RA and Dec come through the frame's own WCS (with its distortion terms).
  Frames below SNR 3 are dropped.
- *The spacecraft's position* (`sun2sc` and `erth2sc` per frame: AU,
  equatorial J2000, from the header's `SUN2SC*`/`ERTH2SC*`). `MJD_OBS` is
  UTC: `SUN2SC − ERTH2SC` matches ERFA's heliocentric Earth to ~1800 km
  only at UTC, the 66 s TT−UTC offset at 30 km/s. Times are converted to
  TDB for the dynamics.
- *W3 and W4 fluxes*: the detection's W3-only flux (the detector's
  band-only photometry) and the W4 gate's forced photometry along the same
  track on the same exposures (`w4_phot`), converted to Jy with the Vega
  zero points (W3 31.674 Jy, W4 8.363 Jy).

**Ranging.** At the arc's mean time t0 a grid of topocentric distance ρ
(200 steps, logarithmic, 0.003-8 AU) and radial speed ρ̇ (81 steps,
±0.03 AU/day) is tried. At each node the other four quantities (RA, Dec
and their rates at t0) are fitted to the per-frame positions by
Gauss-Newton (4 iterations, vectorized over all 16,200 nodes). Each node is
then a complete heliocentric state: the observer's position and velocity at
t0 (a quadratic through the per-frame `SUN2SC`) plus ρ along the line of
sight. The object is propagated by two-body motion about the Sun (RK4,
0.05-day steps, both directions from t0) to each frame's time, with light
time, and compared with the measured position in that position's tangent
plane. Planetary perturbations over a day are far below the astrometric
noise except at close Earth approaches; stellar aberration cancels against
the star-referenced WCS. Every node gets its chi-square, and nodes that are
not bound to the Sun (e ≥ 1) are excluded. If the best fit is worse than
the stated errors allow (χ²_min/ν > 1), the chi-squares are scaled by
that factor. The weights exp(−Δχ²/2) times the prior make a cloud of
possible orbits, summarized as weighted medians, 68% and 95% ranges of a, e,
i, q, ρ and heliocentric distance, and P(NEO) = the weight with
q < 1.3 AU. 30 sample orbits (the most probable first, the rest drawn by
weight) are kept with their full orientation (a, e, i, Ω, ω, ν at t0) for
the plots.

**Priors.**
- *Flat*: uniform in ρ and ρ̇. It keeps every orbit the data allow, but
  ρ̇ is almost unconstrained by a day's arc, so a uniform ρ̇ favours
  eccentric orbits.
- *Population* (`orbit_prior.json`, `neowise orbit-prior`): a Gaussian
  kernel density over (ln a, e, sin i) of the catalogued orbits (JPL's
  Small-Body Database, osculating elements; only numbers are sent, answers
  cached in `orbit_elements_cache.json`) of the catalogued asteroids the
  campaign has detected, mixed with a 5% flat share so that an orbit unlike
  the catalogue is unlikely but not excluded. A density over elements is
  turned into weights per grid cell with the Jacobian |∂(ln a, e)/∂(ρ, ρ̇)|,
  taken numerically on the grid.

**Thermal colour.** W3 and W4 are the same exposures, so their flux ratio
doesn't depend on the asteroid's size, distance from us or rotation. It is
the colour of the asteroid's thermal emission, set mostly by its distance
from the Sun r. The model is NEATM (Harris 1998): a sphere in instantaneous
equilibrium with no night-side emission, subsolar temperature
T_ss = [(1 − A) S / (η ε σ r²)]^¼ (A = 0.03, ε = 0.9), integrated over
the visible day side at the node's phase angle α. Monochromatic fluxes are
taken at W3 11.56 µm and W4 22.8 µm (Wright et al. 2010; Brown et al. 2014
for W4), and the ratio of the integrals is tabulated over T_ss and α. The
catalogue fluxes of red sources are ~8% high in W3 and ~8% low in W4
(Wright et al.'s red-blue discrepancy), so the model ratio is multiplied by
0.92/1.08. The beaming parameter η is unknown per object; it is
marginalized over a log-normal prior centred on η = 0.79 + 0.011 α[deg]
(Mainzer et al. 2011, NEOWISE NEOs), 0.25 wide in ln η. The likelihood
compares the measured W4 flux with the W3 flux divided by the model ratio,
in linear flux (so a faint W4 measurement counts properly), with the W3
error and a 10% calibration allowance in the model's spread. It multiplies
the node weights ("+thermal" variants).

Each fit is stored in four variants (`orbit` in `detections.json`):
`flat`, `population`, `flat+thermal` and `population+thermal`. The
best-informed variant's a, e, i, heliocentric distance and P(NEO), and
P(NEO) under the flat prior, also go in the `candidates` table (`orb_*`,
`p_neo`, `p_neo_flat`). Catalogued detections are fitted too, so the
campaign keeps checking the method against real orbits (`neowise
orbit-check OUT`). A fit's **quality** is *good* with χ²/ν ≤ 3 on 5 or
more frames, *fair* with χ²/ν ≤ 10, otherwise *poor*. When a population
fit's median e is above 0.6, the prior can't place the orbit (nothing like
it in the catalogue at that distance) and its medians mean little; the
plots and tables then show the flat-prior fit instead (marked *).

**Validation on catalogued asteroids** (13 Nov 2026). The fits of
catalogued detections, compared with their catalogued orbits:

- *Astrometry*: per frame, measured minus SkyBoT (spacecraft-corrected),
  robust scatter 0.63" in RA and 0.87" in Dec (2.75" pixels), including
  SkyBoT's own ephemeris errors. Systematic offset +0.25" in RA and +0.12"
  in Dec. The stated errors (median 0.62") match the scatter within
  tracklets (0.57"), and the median χ²/ν of catalogued fits is 0.77.
- *First check*: one asteroid (1903 Adzhimushkaj, 13 frames): positions
  0.1" rms from SkyBoT; ranging alone put it at 2.6-3.2 AU, true 2.95 AU;
  i = 10.7° (true 11.0°).
- *Two-fold cross-validated test*: 1,410 detections with a catalogued
  orbit. The population prior was built from one half of the asteroids
  and tested on the other half, and then the other way round:

  | | flat prior | population prior |
  |---|---|---|
  | median error in a | 0.99 AU | 0.18 AU |
  | median a within 0.3 AU | 10% | 72% |
  | median error in e | 0.57 | 0.07 |
  | median error in i | 0.76° | 0.15° |
  | truth in 68% / 95% range: a | 95% / 99% | 79% / 99% |
  | truth in 68% / 95% range: e | 5% / 40% | 53% / 80% |
  | truth in 68% / 95% range: i | 89% / 98% | 81% / 98% |
  | non-NEOs with P(NEO) > 50% | 86% | 1% |

  The live check over all 1,477 fitted catalogued asteroids gives the same
  numbers (a 0.17 AU, e 0.067, i 0.14°; 1.2% false NEOs) but isn't
  cross-validated. Its prior includes the asteroids it tests on, though
  that affects less than 1 in 1,800 orbits each.
  So a day's arc pins down **distance and inclination**. **a, e and
  P(NEO)** come mostly from the prior: with the flat prior they are nearly
  uninformative. With the population prior they are useful, but the e
  ranges are too narrow, and the prior pulls unusual orbits toward the main
  belt. Of the 3 NEOs in the sample, (2010 FG81) and (267221) 2001 AD2 got
  P(NEO) 1.0 and 0.91 in the cross-validated test, but 1685 Toro only
  0.23 (0.75 with the flat prior).
- *Thermal colour*: on the 156 catalogued asteroids with a W4 flux (above
  3σ), the heliocentric distance's median error drops from 19% (flat
  prior) to 8% (flat+thermal), and its 68% range from 49% to 28% of the
  distance. The truth is inside the 68% range 79% of the time and inside
  the 95% range 99% of the time. The measured W3/W4 ratio over the model's
  at the catalogued distance has median 0.77 (68% between 0.63 and 1.03).
  Building that factor into the model made no measurable difference on 51
  asteroids (the 10% allowance and the η marginalization already cover
  it), so the model is uncalibrated. Its spread is larger than the 10%
  allowance: some is flux noise, some real variation in η and albedo.
  On one visit (r226.623-24.978, 2010-02-10) the population+thermal medians
  of 5 main-belt asteroids were within 0.03-0.19 AU of the catalogued a
  and 0.3° of i.

**The detections not catalogued** (13 Nov 2026): 37 of the confirmed or
likely ones have fits; 58 more were searched before orbits existed, and
their images were already deleted. The median χ²/ν is 1.57 against 0.77 for
catalogued fits: they are fainter, with a median of 5 frames, against 7.
Seventeen fits are good, 19 fair and 1 poor. None has a thermal fit yet
(their W4 images were deleted before W4 fluxes were saved). Four come out
as NEO-like under both priors (P(NEO) above 50%):

| # | verdict | rate (°/day) | frames | χ²/ν | from the Sun (AU, 68%) | P(NEO) pop. / flat |
|---|---|---|---|---|---|---|
| 18 | confirmed | 1.59 | 4 | 1.1 | 1.04-1.15 | 1.00 / 1.00 |
| 8312 | likely | 0.44 | 4 | 3.2 | 1.02-1.66 | 0.89 / 0.87 |
| 7225 | likely | 0.66 | 4 | 6.5 | 1.04-1.61 | 0.80 / 0.83 |
| 8050 | likely | 0.75 | 5 | 83.9 | 1.07-1.54 | 0.58 / 0.87 |

\#18 (r027.912+11.473, 2010-07-21) is the strongest: a fast mover whose
positions fit well, 0.2-0.5 AU from WISE. All four are short (4-5 frames),
and #8050's fit is poor (some positions are probably contaminated), so these
are leads, not determinations. They could also be catalogued NEOs that
SkyBoT missed on some frames. Under the flat prior alone almost every
detection has P(NEO) above 50%, so that number means little by itself.

`testdata/` holds three fields with asteroids for trying things out: the
Oceana field in NEOWISE W1 (2015-05-12) and in W3 + W4 (2010-05-14, 13-15
catalogued asteroids), and the field of the first strong W3 candidate
(2010-07-19, W3 + W4). E.g. `python -m neodetect detect
testdata/neowise/r152.090+11.472_s0.6_w3/20100514` (finds the W4 twin
beside it).

- **Search** (`query.py`): IRSA IBE metadata tables for the cryogenic,
  post-cryo and NEOWISE-R phases (`--tables`; default `neowiser` for W1/W2,
  `allsky` for W3/W4). W3 (12 µm) and W4 (22 µm) exist only in the
  cryogenic mission: the 4-band survey, 2010-01-07 .. 2010-08-06, and for
  W3 the 3-band phase after it. There an asteroid's own thermal emission
  dominates, so they reach far fainter asteroids than W1: on one 2010 W3
  visit (the Oceana field, W1 thresholds) the detector found 13 catalogued
  asteroids, V 18.9-22.2, all with V <= 20 on >= 3 frames, where a
  NEOWISE W1 visit reaches V ~ 18. W4 frames are 2x2-binned (5.5"/px). A
  position near the ecliptic is seen on ~12-20 consecutive orbits every ~6
  months; such a run is a *visit*. One frame per orbit (the one centered
  nearest the target) and only frames covering ≥ 10% of the region are kept.
- **Download** (`download.py`): `int`/`unc`/`msk` cutouts (or `--full-frames`)
  with their IRSA names, so `neodetect` pairs them; cached; polite retries
  (IRSA answers 503 to bursts).
- **Mask bits** (`maskbits.py`): the Explanatory Supplement's L1b
  definitions. Bit 27 (temporal outlier in co-add stacking) is *not* treated
  as bad: moving objects are temporal outliers. Static bad pixels (~3%) are
  NaN in the images anyway.
- **Known objects** (`known.py`): SkyBoT cone search per frame epoch.
  SkyBoT is geocentric; WISE orbits ~6900 km from the geocenter (a 3.5"
  parallax at 2.7 AU), so positions are shifted to the spacecraft using
  each header's `ERTH2SC` vector — they then agree with detections to
  ~0.1-0.2 px. Magnitudes are predicted as W1 = V − 1.8 (rough: real
  colours vary by a magnitude); in W3/W4 they're left blank (thermal
  emission isn't predicted by V), and the catalogue isn't cut at V = 21
  there (`--max-v`). Where SkyBoT's comet ephemerides don't cover an epoch
  (early 2010) the query is repeated without comets. `detect` labels
  matching detections and lists the known objects it could have seen.
- **Empirical PSF** (`epsf.py`): effective PSF from ~300 stars per visit,
  4× oversampled. W1 FWHM ≈ 5.9", with wings the Gaussian model lacks.
- **Injection** (`inject.py`): synthetic asteroids rendered with the visit's
  ePSF through each frame's real WCS and `MAGZP`, plus a `truth.json` in
  the simulator's format (known real objects included, flagged `real`).
  Each asteroid follows a heliocentric two-body orbit
  (`neosim/orbit.py`), seen from the spacecraft with light-time
  correction, so paths curve as real ones do. It is set up from the sky
  rate and direction plus a distance drawn as Δ = (8–20 km/s) / rate and a
  radial velocity. With the right radial velocity this reproduces SkyBoT
  paths of known asteroids to ~0.1".
  **Scrambled** copies keep every artifact but no real linear motion, and
  stand in for asteroid-free nulls when calibrating false alarms.

## Benchmarking a node (`scripts/bench_node.py`)

How fast a machine searches visits on its CPUs, to compare nodes of a
cluster and project its throughput against the GPU campaign machine. The
time per visit is almost all `neodetect detect` (registration,
preprocessing, null calibration, shift-and-stack search); this times that
step on a fixed bundle of real W3 + W4 visits with the campaign's settings
(`--stack-rate-max 0.25`), on the numba (CPU) backend.

```
# on the campaign machine: the bundle (test data + the campaign's fetched visits), and a tarball
python scripts/bench_node.py bundle ~/neofind/bench_bundle --from ~/neofind/campaign_w3w4 --tar

# on each node, alone on it (the code from git, the bundle from the tarball)
python scripts/bench_node.py run BUNDLE --smoke         # one search: the setup works
python scripts/bench_node.py run BUNDLE --quick         # all cores, two layouts
python scripts/bench_node.py run BUNDLE --label node3   # full: scaling and five layouts

# one table for all nodes; checks that every node finds the same detections
python scripts/bench_node.py compare BUNDLE/results/*.json --campaign-rate 21.8
```

`run` warms up (numba compiles its kernels once), then times one visit at
1, 2, 4, ... threads up to all cores (`--min-threads` skips the slow
low counts), then keeps all cores busy as J concurrent searches of T threads
(1 x N, 2 x N/2, ... 12 x 2) over a queue of visits and reports visits per
hour for each; the best layout is the node's figure. Results go to
`BUNDLE/results/<host>[_label].json` after every search. Each search works
on hard-linked copies in `--scratch` (default `$TMPDIR`), so local disk is
best. The machine record includes the CPUs the job may use
(`sched_getaffinity`, as a scheduler sets it), sockets, NUMA nodes, memory
and library versions; a node that's busy at the start is warned about.
`--backend cupy` makes a GPU reference run on the campaign machine (only
while the campaign is paused).

## A chunk of the campaign on another machine (`neowise node`)

A second machine, without a GPU, can search part of the campaign on its
CPUs and send back a package of results (`neowise/node.py`). The main
campaign *assigns* it a set of fields that nobody has started (by default
off the ecliptic, beyond the near band, in the campaign's own random field
order) and marks them `node:<name>`, so it never takes them itself. The node
runs the ordinary campaign on just those fields, with the main campaign's
search settings (it can't change them), and *packs* what it has searched:
each visit's detections, blind review sheets and logs, the W3 FITS kept
for an ADES report, and its database rows. The main campaign *merges* the
pack: files under its `data/`, paths rewritten, visits and detections
added (`visits.node` says where they were searched), the node's finished
fields marked done, repeats regrouped. The database is backed up before
each merge, a verdict already given is never touched, and merging the same
pack twice is harmless. Packs are incremental: each holds the visits
searched since the last one.

```
# main machine: 500 fields beyond the near band, as a file to copy to the node
neowise node assign ~/neofind/campaign_w3w4 --name meteorwrong --fields 500 [--lat-min 10 --lat-max 90]

# the node
neowise node init ~/neofind/meteorwrong ASSIGNMENT.json    # again with a later assignment: adds its fields
scripts/node_run.sh ~/neofind/meteorwrong                  # around the clock, CPU only (JOBS=2 by default); restarts after a crash
neowise node pack ~/neofind/meteorwrong                    # -> packs/<name>_<time>_<n>visits.tar.gz
neowise node status ~/neofind/meteorwrong [--watch 300]    # percent done, visits per hour, time left

# main machine
neowise node merge ~/neofind/campaign_w3w4 PACK.tar.gz
neowise node release ~/neofind/campaign_w3w4 --name meteorwrong   # node retired: its unfinished fields back
```

`node_run.sh` watches for crashes: when the campaign dies (a segmentation
fault, or any exit but a clean one) it kills the searches the crashed run
left behind and starts it again after a minute (longer if it keeps crashing
soon after starting); the visits being searched are searched again. Ctrl+C
or `neowise campaign stop` ends it for good. Each crash, with its signal and
the Python stack at the crash (`PYTHONFAULTHANDLER`), goes in
`NODE_DIR/crashes.log`; all error output in `NODE_DIR/node_stderr.log`.

**Windows.** The code needs Linux (process groups, `fcntl` locks), so on
Windows it runs in WSL2, which is a real Ubuntu at close to native CPU
speed and simpler than a virtual machine:

1. In PowerShell as administrator: `wsl --install -d Ubuntu-24.04`, restart,
   and create the Ubuntu user when asked.
2. Optional, `C:\Users\<you>\.wslconfig`, then `wsl --shutdown`: WSL2 uses all
   the cores but only half the memory by default; for example
   `[wsl2]` / `memory=24GB` (each search needs a few GB).
3. In Ubuntu: `curl -fsSL https://raw.githubusercontent.com/mjmazur/NEOfind/main/scripts/node_setup.sh | bash`
   (`BRANCH=...` for a branch).
4. Keep the node directory in Ubuntu's own file system (`~/neofind/...`), not
   under `/mnt/c`, which is many times slower.
5. Run `scripts/node_run.sh` inside `tmux` and leave the Ubuntu window open
   (WSL can shut Ubuntu down once its last window closes), and set Windows
   not to sleep.
   After a restart (e.g. Windows Update) run it again: it resumes.
6. Files to and from Windows: `\\wsl$\Ubuntu-24.04\home\<user>` in Explorer,
   or `scp` from Ubuntu.

How fast a node is: `scripts/bench_node.py` (above), or the node's own
`neowise campaign status NODE_DIR` after a few visits.

## Origin

`neosim` reuses and adapts code from `~/source/Projects/MeteorSimulator`
(flux-conserving PSF stamping, photometric model, star field, gnomonic
helpers, config/CLI style); adapted modules say so in their docstrings.
