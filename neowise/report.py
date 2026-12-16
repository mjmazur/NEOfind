"""A PDF report of a campaign's results: ``neowise report OUT`` or the
review page's "PDF report" button.

Page 1 sums up the campaign and lists the significant findings, worked out
from the same numbers as the Plots tab (``plots.data``): the detections not
catalogued (those moving unlike a main-belt asteroid first), the catalogued
asteroids WISE saw before they were discovered, the search's detection
limit, the astrometry, what the review has left, and warnings (false tracks
near the galactic plane, suspiciously bright detections). Then a table of
the detections not catalogued, the sky map, the plots with what each shows
(the orbits with their tables), the asteroids seen before discovery and how
the results were made; last, the cutout sheets of the detections not
catalogued, so every plot and table comes before the images. Drawn with
matplotlib (no other PDF library needed).
"""

import json
import math
import tempfile
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import campaign as C
from . import plots as P
from . import value as V

A4 = (8.27, 11.69)  # inches
MARGIN = 0.7
INK, MUTE, RULE = "#0b0b0b", "#52514e", "#c9c8c1"
WRAP = 96  # characters per line of body text (9 pt)

CAPTIONS = {
    "completeness": "Of the catalogued asteroids that crossed a searched field on at least {min_frames} frames, the fraction "
                    "found: against the signal the detector measures on the asteroid's predicted track, then (signal at "
                    "least {snr_floor}) by rate and by orbit class. Bars: 68% interval. This is the search's detection limit.",
    "motion": "Each confirmed or likely detection's motion along and across the ecliptic. Catalogued main-belt asteroids "
              "form the clump (dashed: 5σ of it); a detection not catalogued far from it doesn't move like a main-belt "
              "asteroid, the first sign of a near-Earth object. Numbers: the 25 most unusual in each panel (the gallery lists them all).",
    "gallery": "The confirmed and likely detections with no catalogued asteroid there, the most unusual motion first, "
               "with their cutout sheets.",
    "orbits": "Orbits of the confirmed and likely detections not catalogued, from each one's ~1-day arc by systematic ranging "
              "(trial distances and radial speeds, each fitted to the per-frame positions), weighted by the catalogued asteroids' "
              "orbits (population prior) and, where W4 was measured, by the W3/W4 thermal colour. A day's arc pins down distance "
              "and inclination; a and e follow mostly from the prior. Where the prior can't place an orbit (median e above 0.6) "
              "the flat-prior fit is shown. Left: each one's most probable orbit (dashed: fair or poor fit) and its sample orbits' "
              "positions at the time, the likely NEOs (both priors) in bold purple and the 20 likeliest numbered; right: medians with 68% ranges over the catalogued asteroids found (grey). Inclination "
              "runs 0-180°: below 90° (dashed) prograde orbits, above it retrograde ones.",
    "astrometry": "The catalogued detections' measured positions minus the catalogue's (SkyBoT, shifted to the "
                  "spacecraft), per frame and per detection: what the positions in an MPC submission are worth. Corrected "
                  "for the W3 centroid offset (a Gaussian fit against WISE's PSF-fit convention, measured on field "
                  "stars), subtracted in each frame's detector coordinates.",
    "discovery": "For each catalogued asteroid confirmed or likely: its discovery date minus the date of the earliest WISE "
                 "image it was found on; right of zero, WISE saw it before it was discovered. Numbered asteroids: their "
                 "credited discovery (JPL's Small-Body Database). Unnumbered ones have none, so the date their provisional "
                 "designation encodes (to a half month) stands in.",
    "scores": "Detections by track score and verdict, and per score the fraction of those reviewed judged real. The "
              "review goes in a random order, so this estimates how many of those not yet reviewed are real.",
    "brightness": "W3 magnitudes of the confirmed and likely detections: the catalogued as bars, those not catalogued "
                  "as an orange outline over the same bins (log scale), the five brightest numbered.",
    "vmag": "The catalogued asteroids confirmed or likely, by their visible (V) magnitude at the time of the images as "
            "SkyBoT predicts it from their orbits and absolute magnitudes (not measured here; good to about 0.3-0.5 mag). "
            "Left: how many at each V; right: V against the W3 magnitude this search measured. The spread across is "
            "albedo and distance: a dark asteroid is faint in V but bright in W3, which is why a thermal-infrared search "
            "reaches V 22-23.",
    "single_frame": "The catalogued asteroids confirmed or likely, by their signal-to-noise z in their best single frame "
                    "(the matched filter's, along the track found; one image alone). Left: how many at each z; shaded: "
                    "below 5 on every frame, which a person or a single-frame search would not see on any one image, so "
                    "found only by stacking the frames; dotted: 7, nearer what the eye needs among stars and noise. "
                    "Right: the share found only by stacking, per 0.5 mag of predicted V. See also Stacking against "
                    "single frames, which shows this for every detection against its track score.",
    "galactic": "Detections per visit by the field's galactic latitude. Crowded star fields near the plane make false "
                "tracks: more detections not catalogued there, fewer catalogued ones found.",
    "ecliptic": "Each visit by its field's ecliptic longitude; shaded where the ecliptic is within 10° of the galactic plane.",
    "solar_system": "Where the catalogued asteroids found were, seen from ecliptic north, by orbit class; grey, every "
                    "catalogued asteroid on a searched field.",
    "progress": "Visits searched and their detections over time, from the campaign's log; shaded when the campaign "
                "wasn't searching.",
    "neo_methods": "Two ways to tell a near-Earth object from a ~1-day arc. P(NEO): the orbit step's ranging fit to "
                   "every frame, with the catalogued asteroids found here as a population prior and the W3/W4 colour. "
                   "digest2 (Keys et al. 2019), the MPC's short-arc classifier, from two of the tracklet's positions "
                   "and the Pan-STARRS synthetic population (official engine), with H from the W3 flux at albedos "
                   "0.06, 0.14 and 0.30, or from SkyBoT's predicted V as the MPC runs it. Left: on the confirmed "
                   "catalogued detections with both scores, the share of the NEAs each flags against the share of the "
                   "other asteroids, at every threshold (the main belt was scored as a sample and is weighted up to "
                   "all the confirmed catalogued detections). Right: both scores of each uncatalogued detection "
                   "confirmed or judged likely, over the catalogued ones.",
}
# What a detection's track score is (the report's "How the results were made" and the paper's method)
TRACK_SCORE = [
    "The track score. Each frame is whitened by its own noise and the stars are removed with the other frames' "
    "median. For a trial track, the PSF is placed at the track's position on every frame k, which gives two sums: "
    "the PSF-weighted signal, num_k, and the PSF's weight, den_k. Their ratio num_k / den_k is the source's PSF-fit "
    "flux on that frame and num_k / sqrt(den_k) its signal-to-noise ratio z_k, the z on the cutout sheets. The track "
    "score is S = sum num_k / sqrt(sum den_k), the signal-to-noise ratio of the optimally weighted stack of a source "
    "of constant brightness moving along the track: for frames of equal noise, the sum of the z_k over the square "
    "root of their number. In the joint search the W4 frames are added in the same way, weighted 0.56 to W3 (the "
    "median W4/W3 flux ratio of catalogued asteroids).",
    "Under noise alone S follows a standard normal distribution for any one trial track, but each visit tries "
    "millions of them, and real frames carry cosmic rays, latent images and star residuals. Frames whose flux "
    "exceeds the track's median by more than their noise plus a 35% allowance for rotation are left out of S first "
    "(artefacts add flux), and the threshold a detection must pass is set per visit from a copy of the visit with "
    "its frame times scrambled, in which nothing real moves along a straight track: the fifth-highest score in that "
    "copy (at least 6.5) times 1.80, 1.38 or 1.25 for tracks on 3, 4 or at least 5 frames. That gives thresholds of "
    "about 8-10 along the ecliptic and up to about 15 in the galactic plane. A score of 8 is a source invisible on "
    "any single frame (z of 2-3 on each of ten frames); a bright asteroid scores several hundred.",
]
TITLES = {"completeness": "Completeness", "motion": "Motion", "gallery": "Not catalogued: cutout sheets",
          "orbits": "Orbits of the detections not catalogued",
          "astrometry": "Astrometry", "discovery": "Seen before discovery", "scores": "Scores",
          "brightness": "Brightness", "vmag": "Visible magnitudes (predicted)",
          "single_frame": "Seen only by stacking", "galactic": "Galactic latitude", "ecliptic": "Along the ecliptic",
          "solar_system": "Solar system", "progress": "Progress",
          "neo_methods": "Near-Earth objects: P(NEO) and digest2"}
ORDER = ("completeness", "motion", "orbits", "neo_methods", "astrometry", "discovery", *V.NAMES,
         "scores", "brightness", "vmag", "single_frame", "galactic", "ecliptic", "solar_system", "progress")
TITLES.update(V.TITLES)
CAPTIONS.update({k: v.replace("{", "{{").replace("}", "}}") for k, v in V.DESCRIPTIONS.items()})


def _date(mjd) -> str:
    return datetime.fromtimestamp((float(mjd) - 40587) * 86400, timezone.utc).strftime("%Y-%m-%d %H:%M")


def _arc(a, h) -> str:
    if a is None:
        return "–"
    arc = f"{a / 60:.1f}′" if a >= 60 else f"{a:.1f}″"
    return f"{arc} / {h:.1f} h"


def _crossing(bins, level):
    """The signal at which the found fraction first reaches ``level``
    (linear in log signal between bins), or None."""
    prev = None
    for b in bins:
        if b["n"] >= 5 and b["frac"] >= level:
            if prev is None:
                return b["x"]
            f = (level - prev["frac"]) / max(b["frac"] - prev["frac"], 1e-9)
            return 10 ** (math.log10(prev["x"]) + f * (math.log10(b["x"]) - math.log10(prev["x"])))
        if b["n"] >= 5:
            prev = b
    return None


def findings(d: dict, st: dict, include_likely: bool) -> list:
    """The significant findings, most important first, as (heading, text)."""
    out = []
    which = P.which(include_likely).replace(" and ", " or ")
    mot = d["motion"]
    new = [o for o in mot["objects"] if o["catalogue"] == "not catalogued"]
    if new:
        odd = sorted((o for o in new if (o.get("sigma") or 0) > 5), key=lambda o: -o["sigma"])
        txt = (f"{len(new)} {which} detections have no catalogued asteroid there "
               f"({sum(o['verdict'] == 'confirmed' and not o.get('unreviewed') for o in new)} confirmed, "
               f"{sum(o['verdict'] == 'likely' and not o.get('unreviewed') for o in new)} likely"
               + (f", {sum(bool(o.get('unreviewed')) for o in new)} not reviewed" if include_likely == P.ALL else "") + ").")
        if odd:
            txt += (f" {len(odd)} move unlike a main-belt asteroid (more than 5σ from the catalogued main belt's motion), "
                    "the first sign of a near-Earth or other unusual object: " +
                    "; ".join(f"#{o['id']} at {o['rate']:.2f}°/day, {o['sigma']:.0f}σ"
                              + (f", arc {_arc(o.get('arc_arcsec'), o.get('span_hours'))}" if o.get("arc_arcsec") else "")
                              for o in odd[:8]) + (f"; and {len(odd) - 8} more" if len(odd) > 8 else "") + ".")
            weak = [o for o in odd if (o.get("score") or 99) < 12]
            if weak and len(weak) == len(odd):
                txt += (" All of them have track scores below 12, where false tracks are commonest: each is worth a "
                        "second look.")
            elif weak:
                named = ", ".join(f"#{o['id']}" for o in weak[:20]) + (f" and {len(weak) - 20} more" if len(weak) > 20 else "")
                txt += (f" Of these, {named} have track scores below 12, where false tracks are commonest: worth a "
                        "second look.")
        else:
            txt += " All move like main-belt asteroids."
        txt += (" These are 2010 images, so a real one can't be followed up directly; it could be linked to later "
                "observations, or reported to the MPC as unidentified tracklets.")
        out.append(("Detections not catalogued", txt))
    dl = d.get("discovery") or {}
    if dl.get("n"):
        objs = dl["objects"]
        txt = (f"{dl['before']} of the {dl['n']} catalogued asteroids found ({100 * dl['before'] / dl['n']:.0f}%) were seen by "
               f"WISE before their discovery")
        if objs:
            o = objs[0]
            txt += (f"; the earliest by {o['lag']:.1f} years ({o['known_name']}: WISE image {o['image']}, "
                    f"{'discovered' if o['source'] == 'discovery' else 'designated'} {o['discovered']})")
        txt += (f". {dl['before_designation']} of them are dated by their provisional designation (no credited discovery); "
                f"{dl.get('unsure', 0)} more were designated within the half month of their image, too close to tell.")
        if dl.get("by_wise"):
            txt += f" {dl['by_wise']} of the asteroids found were discovered by WISE itself."
        if dl.get("pending"):
            txt += f" ({dl['pending']} discovery dates weren't looked up yet.)"
        txt += (" WISE's own detections were reported to the MPC during the mission, so many of these observations may "
                "already be in its records: check before submitting them as precoveries.")
        out.append(("Seen before discovery", txt))
    vh = d.get("value_headlines") or {}
    for key, head in (("stacking", "Only stacking finds them"), ("wise_catalog", "Against WISE's own catalogue"),
                      ("orbit_gain", "Precoveries and orbits"), ("yield", "The whole 2010 sky")):
        if vh.get(key):
            out.append((head, vh[key]))
    c = d["completeness"]
    if c["n"]:
        s50, s90 = _crossing(c["by_snr"], 0.5), _crossing(c["by_snr"], 0.9)
        txt = (f"Of the {c['n']:,} catalogued asteroids that crossed a searched field on at least {c['min_frames']} frames, "
               f"{c['found']:,} were found ({100 * c['found'] / c['n']:.0f}%; most of the rest were too faint for any search).")
        if s50:
            txt += f" Half are found at a signal of {s50:.1f} on the predicted track"
            txt += f", 90% at {s90:.1f}." if s90 else "."
        top = [b for b in c["by_snr"] if b["lo"] is not None and b["lo"] >= 12 and b["n"] >= 20]
        if top:
            k, n = sum(b["found"] for b in top), sum(b["n"] for b in top)
            txt += f" Above a signal of 12: {100 * k / n:.0f}% of {n:,}."
        out.append(("Detection limit", txt))
    a = d["astrometry"].get("stats")
    if a:
        txt = (f"{a['n_obs']:,} positions of catalogued detections against the catalogue: 68% within {a['p68']}″, 95% within "
               f"{a['p95']}″ (a WISE pixel is {P.WISE_PIXEL}″), after correcting the W3 centroid offset "
               f"({d['astrometry']['centroid_offset_px'][0]:+.3f}, {d['astrometry']['centroid_offset_px'][1]:+.3f} px). Median offset ΔRA {a['median_dra']:+.2f}″, ΔDec {a['median_ddec']:+.2f}″")
        big = max(abs(a["median_dra"]), abs(a["median_ddec"]))
        txt += (", a systematic offset worth correcting before an MPC submission." if big >= 0.15 else ", no significant systematic offset.")
        out.append(("Astrometry", txt))
    sc = d["scores"]
    if sc.get("not_reviewed"):
        out.append(("Review", f"{sc['not_reviewed']:,} detections aren't reviewed yet; from the fraction of the reviewed judged "
                              f"real at each score, about {sc['expected_real']:,} of them are real."))
    gb = d["galactic"]["bins"]
    if gb:
        low = [b for b in gb if b["hi"] <= 5]
        rest = [b for b in gb if b["lo"] >= 5]
        if low and rest and sum(b["visits"] for b in low) >= 5:
            r_low = sum(b["n_new"] for b in low) / sum(b["visits"] for b in low)
            r_rest = sum(b["n_new"] for b in rest) / max(1, sum(b["visits"] for b in rest))
            if r_rest and r_low > 1.5 * r_rest:
                out.append(("Galactic plane", f"Within 5° of the galactic plane there are {r_low:.2f} detections not catalogued "
                                              f"per visit against {r_rest:.2f} elsewhere: crowded star fields make false "
                                              "tracks, so the ones there need the most scrutiny."))
    br = d["brightness"]
    if br.get("objects") and br.get("edges"):
        e, n = np.array(br["edges"]), np.array(br["catalogued"])
        if n.sum() >= 20:
            cum = np.cumsum(n) / n.sum()
            bright = e[1:][np.argmax(cum >= 0.01)]
            odd = [o for o in br["objects"] if o["mag"] is not None and o["mag"] < bright]
            if odd:
                out.append(("Bright detections not catalogued",
                            ", ".join(f"#{o['id']} (W3 {o['mag']:.1f})" for o in odd) +
                            f" {'is' if len(odd) == 1 else 'are'} brighter than 99% of the catalogued asteroids found "
                            f"(W3 {bright:.1f}): an asteroid that bright would almost surely be catalogued, so check "
                            "for a saturated star or an artefact."))
    return out


class _Doc:
    """Pages of text, tables and images, top to bottom."""

    def __init__(self, pdf, plt, title):
        self.pdf, self.plt, self.title, self.fig, self.page = pdf, plt, title, None, 0

    def new(self):
        self.close()
        self.page += 1
        self.fig = self.plt.figure(figsize=A4)
        self.y = A4[1] - MARGIN
        self.fig.text(MARGIN / A4[0], 0.4 / A4[1], self.title, fontsize=7, color=MUTE)
        self.fig.text(1 - MARGIN / A4[0], 0.4 / A4[1], str(self.page), fontsize=7, color=MUTE, ha="right")

    def close(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            self.plt.close(self.fig)
            self.fig = None

    def need(self, inches):
        if self.fig is None or self.y - inches < MARGIN:
            self.new()

    def text(self, s, size=9, color=INK, weight="normal", gap=0.06, indent=0.0, wrap=WRAP, family=None):
        lines = textwrap.wrap(s, int(wrap * 9 / size) - int(indent * 14)) or [""]
        h = size / 72 * 1.38
        for k, line in enumerate(lines):
            self.need(h)
            self.fig.text((MARGIN + indent) / A4[0], self.y / A4[1], line, fontsize=size, color=color,
                          weight=weight, va="top", family=family)
            self.y -= h
        self.y -= gap

    def rule(self):
        self.need(0.1)
        self.fig.add_artist(self.plt.Line2D([MARGIN / A4[0], 1 - MARGIN / A4[0]], [self.y / A4[1]] * 2,
                                            color=RULE, lw=0.6))
        self.y -= 0.1

    def table(self, head, rows, widths, size=7.5):
        h = size / 72 * 1.5
        xs = np.cumsum([0] + list(widths))
        scale = (A4[0] - 2 * MARGIN) / xs[-1]

        def row(vals, weight="normal", color=INK):
            self.need(h)
            for x, v in zip(xs, vals):
                self.fig.text((MARGIN + x * scale) / A4[0], self.y / A4[1], str(v), fontsize=size, va="top",
                              weight=weight, color=color)
            self.y -= h
        row(head, "bold")
        for r in rows:
            if self.y - h < MARGIN:
                self.new()
                row(head, "bold")
            row(r)
        self.y -= 0.1

    def image(self, path, max_h=None):
        img = self.plt.imread(str(path))
        w = A4[0] - 2 * MARGIN
        h = w * img.shape[0] / img.shape[1]
        if max_h and h > max_h:
            w, h = w * max_h / h, max_h
        self.need(h)
        ax = self.fig.add_axes([MARGIN / A4[0], (self.y - h) / A4[1], w / A4[0], h / A4[1]])
        ax.imshow(img, interpolation="none")  # embedded at its own resolution
        ax.axis("off")
        self.y -= h + 0.12


MIN_VALIDATION = 20  # fewer catalogued asteroids: a row's percentages mean little
VSHORT = {"population+thermal": "pop.+th", "population": "pop.", "flat+thermal": "flat+th", "flat": "flat"}


def _pc(x) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def _rng(x, d) -> str:
    return "–" if not x else f"{x[2]:.{d}f} ({x[1]:.{d}f}–{x[3]:.{d}f})"


def _orbit_tables(doc, ob: dict):
    """The orbit fits of the detections not catalogued, and how such fits do
    on the catalogued asteroids."""
    os_ = ob["objects"]
    doc.need(1.2)
    doc.text(f"The fits ({len(os_)}" + (f"; {ob['unfitted']} more had no positions saved" if ob.get("unfitted") else "") + ")",
             size=10.5, weight="bold", gap=0.03)
    doc.text("Most likely NEOs first. χ²/ν: the fit's chi-square per degree of freedom (about 1 when it matches the "
             "positions' errors); quality good: ≤3 on 5+ frames, fair: ≤10. Prior: the fit shown (pop.: population; +th: "
             "with the thermal colour; *: the population prior can't place it, flat shown). Medians with 68% ranges. P(NEO): "
             "perihelion below 1.3 AU, with the population prior and with the flat prior.", size=8, color=MUTE, gap=0.08)
    if os_:
        doc.table(("#", "verdict", "°/day", "fr.", "arc h", "χ²/ν", "quality", "prior", "a (AU)", "e", "i (°)",
                   "from Sun (AU)", "P(NEO)", "flat"),
                  [(o["id"], o["verdict"], f"{o['rate']:.3f}", o["n"], "–" if o.get("arc_h") is None else f"{o['arc_h']:.1f}",
                    f"{o['chi2'] / max(o['dof'] or 1, 1):.1f}", o["quality"], VSHORT[o["variant"]] + ("*" if o["note"] else ""),
                    _rng(o["a"], 2), _rng(o["e"], 2), _rng(o["i"], 1), _rng(o["r_helio"], 2), _pc(o["p_neo_pop"]),
                    _pc(o["p_neo_flat"])) for o in os_],
                  (3.4, 7.0, 4.4, 2.4, 3.6, 3.6, 4.8, 4.6, 12.4, 10.0, 12.6, 10.8, 4.8, 3.6), size=6.4)
    else:
        doc.text("None yet.")
    doc.need(1.6)
    doc.text("How well such fits work: the catalogued asteroids", size=10.5, weight="bold", gap=0.03)
    doc.text("The same fits of the catalogued asteroids found, against their catalogued orbits (JPL's Small-Body Database): "
             "median error of the median, and how often the catalogued value falls inside the 68% and 95% ranges (68% and 95% "
             "if the ranges are right). False NEO: non-NEO asteroids given P(NEO) above 50%.", size=8, color=MUTE, gap=0.08)
    val = [r for r in ob["validation"] if r["n"] >= MIN_VALIDATION]
    few = [r["variant"] for r in ob["validation"] if r["n"] < MIN_VALIDATION]
    if val:
        doc.table(("prior", "asteroids", "a error (AU)", "a in 68/95%", "e error", "e in 68/95%", "i error (°)",
                   "i in 68/95%", "false NEO"),
                  [(r["variant"], r["n"], f"{r['a_err']:.2f}", f"{_pc(r['a_in68'])} / {_pc(r['a_in95'])}", f"{r['e_err']:.3f}",
                    f"{_pc(r['e_in68'])} / {_pc(r['e_in95'])}", f"{r['i_err']:.2f}", f"{_pc(r['i_in68'])} / {_pc(r['i_in95'])}",
                    _pc(r["false_neo"])) for r in val],
                  (12, 6, 7, 9, 6, 9, 7, 9, 6), size=7.2)
    if few:
        doc.text(f"Not shown, fewer than {MIN_VALIDATION} catalogued asteroids with both the fit and a catalogued orbit yet: "
                 + ", ".join(few) + ".", size=8, color=MUTE, gap=0.08)
    if ob["r_helio"]:
        doc.text("Distance from the Sun, with and without the thermal colour (catalogued asteroids with W4 measured):",
                 size=8, color=MUTE, gap=0.05)
        doc.table(("prior", "asteroids", "median error", "68% range width", "in 68% / 95%"),
                  [(r["variant"], r["n"], _pc(r["err"]), _pc(r["width68"]), f"{_pc(r['in68'])} / {_pc(r['in95'])}")
                   for r in ob["r_helio"]], (12, 7, 8, 9, 9), size=7.2)
    if ob["quality"]:
        doc.table(("fits", "number", "frames (median)", "χ²/ν (median)", "good", "fair", "poor", "with W4 colour"),
                  [(k, q["n"], f"{q['n_obs_median']:.0f}", f"{q['red_chi2_median']:.2f}", q["good"], q["fair"], q["poor"],
                    q["thermal"]) for k, q in ob["quality"].items()], (12, 6, 8, 8, 5, 5, 5, 8), size=7.2)
    t = ob.get("thermal_cal")
    if t:
        doc.text(f"Thermal model check, {t['n']} catalogued asteroids with W4 measured: measured W3/W4 ratio over the "
                 f"model's at their catalogued distance, median {t['median']:.2f} (68% of them {t['p16']:.2f}–{t['p84']:.2f}).",
                 size=8, color=MUTE, gap=0.08)


def _gallery(doc, objs, sheets, kinds=None):
    """Each detection not catalogued: a line about it, then its cutout sheet."""
    kinds = kinds or {}
    doc.new()
    doc.text(TITLES["gallery"], size=12, weight="bold")
    doc.text(CAPTIONS["gallery"] + " Upper row: each frame; lower row: the other frames' median subtracted; green: the "
             "frames stacked along the track.", size=8.5, color=MUTE, gap=0.14)
    if not objs:
        doc.text("None yet.")
    for o in objs:
        line = (f"#{o['id']} · {o['verdict']} · {_date(o['t_ref'])} UTC · RA {o['ra']:.4f} Dec {o['dec']:+.4f} · "
                f"{o['rate']:.3f}°/day at PA {o['pa']:.0f}° · arc {_arc(o.get('arc_arcsec'), o.get('span_hours'))} · "
                f"W3 {o['mag']:.2f} · score {o['score']:.1f}" + (f" · {o['sigma']:.0f}σ" if o.get("sigma") is not None else "")
                + (f" · near {o['near']}".replace('"', "″")
                   + (f" ({P.class_label(kinds[o['id']])})" if kinds.get(o["id"]) else "") if o.get("near") else ""))
        path = sheets.get(o["id"])
        if not path or not Path(path).exists():
            doc.text(line + " (no cutout sheet)", size=8, gap=0.12)
            continue
        img = doc.plt.imread(str(path))
        h = min((A4[0] - 2 * MARGIN) * img.shape[0] / img.shape[1], 3.4)
        doc.need(h + 0.3)
        doc.text(line, size=8, weight="bold", gap=0.04)
        doc.image(path, max_h=h)


def _ranking(doc, out, db):
    """How P(real) is worked out, with the saved model's numbers and coefficients."""
    from . import rank
    model = rank.load_model(out)
    doc.new()
    doc.text("How P(real) is worked out", size=12, weight="bold")
    if not model:
        doc.text("No ranking model yet (neowise rank OUT makes one).", color=MUTE)
        return
    doc.text(f"Model made {model.get('made', '?')}; retrained daily (neofind-rank.timer).", size=8.5, color=MUTE, gap=0.12)
    for t in rank.describe(model, db):
        doc.text(t, gap=0.1)
    doc.need(1.6)
    doc.text("The model's coefficients", size=10.5, weight="bold", gap=0.03)
    doc.text("Per standard deviation of each measure, largest first; positive: more likely real. The measures are "
             "correlated, so a coefficient is that measure's weight given all the others, not its effect alone.",
             size=8, color=MUTE, gap=0.08)
    doc.table(("measure", "what it is", "coefficient"),
              [(k, lab, f"{c:+.2f}") for k, lab, c in rank.coefficients(model)], (10, 50, 8), size=7.5)


def _neo_methods(doc, c: dict):
    """digest2 against P(NEO): the numbers, and the uncatalogued detections either flags, both scores side by side."""
    o, a = c["catalogued"]["orbit"], c["catalogued"]["all"]
    doc.new()
    doc.text("Near-Earth objects: the two methods side by side", size=12, weight="bold")
    doc.text("The confirmed catalogued detections, NEAs by SkyBoT's class. AUC: the chance a random NEA outscores a "
             "random other asteroid. Flagged: NEAs caught (of all), other asteroids flagged (weighted: the main belt "
             "was scored as a sample).", size=8.5, color=MUTE, gap=0.08)

    def pc(x, f=".0f"):
        return "–" if x is None else f"{100 * x:{f}}%"
    rows = [("P(NEO), population prior", f"{o['auc']['p_neo']:.3f}", "–",
             f"≥ {c['p_low']:g}: {pc(o['p_low']['neo_frac'])} / {pc(o['p_low']['other_frac'], '.1f')};  "
             f"≥ {c['p_high']:g}: {pc(o['p_high']['neo_frac'])} / {pc(o['p_high']['other_frac'], '.1f')}"),
            ("P(NEO), flat prior", f"{o['auc']['p_neo_flat']:.3f}", "–", ""),
            ("digest2, H from W3", f"{o['auc']['thermal']:.3f}", f"{a['auc']['thermal']:.3f}",
             f"≥ {c['threshold']:g}: {pc(o['d2']['neo_frac'])} / {pc(o['d2']['other_frac'], '.1f')}"),
            ("digest2, H from predicted V", f"{o['auc']['optical']:.3f}", f"{a['auc']['optical']:.3f}",
             f"≥ {c['threshold']:g}: {pc(o['d2_optical']['neo_frac'])} / {pc(o['d2_optical']['other_frac'], '.1f')}")]
    doc.table(("score", "AUC, both", "AUC, all", "flagged: NEAs / others"), rows, (27, 12, 12, 49), size=7.5)
    u = c["uncatalogued"]
    doc.text(f"The AUCs: on the {o['n']:,} with both scores, and on all {a['n']:,} digest2 scored.", size=8,
             color=MUTE, gap=0.08)
    doc.text("The uncatalogued detections, by verdict: D2 ≥ " + f"{c['threshold']:g}" + " and P(NEO) ≥ "
             f"{c['p_high']:g}, where both are known.", size=8.5, color=MUTE, gap=0.08)
    doc.table(("verdict", "scored", "D2 flags", "with P(NEO)", "both", "only D2", "only P(NEO)", "neither",
               "rank corr."),
              [(k, f"{e['n']:,}", f"{e['d2_flag']:,}", f"{e['with_p']:,}", e["both"], e["d2_only"], e["p_only"],
                e["neither"], "–" if e.get("spearman") is None else f"{e['spearman']:.2f}")
               for k, e in (("confirmed or likely", u["real"]), ("discarded", u["discarded"]),
                            ("not reviewed", u["unreviewed"]))],
              (17, 9, 9, 11, 7, 8, 10, 8, 9), size=7.5)
    if c["uncatalogued_scored"] < c["uncatalogued_total"]:
        doc.text(f"digest2 has scored {c['uncatalogued_scored']:,} of the {c['uncatalogued_total']:,} uncatalogued "
                 "detections (neowise digest2 OUT scores the rest).", size=8, color=MUTE, gap=0.08)
    f = c.get("flagged") or []
    doc.need(1.5)
    doc.text(f"Uncatalogued, confirmed or likely, flagged by either ({len(f)})", size=10.5, weight="bold", gap=0.03)
    doc.text("Flagged by both first, then by P(NEO) only, then by digest2 only; last, those with no orbit fit, which "
             "only digest2 scores. D2: digest2's NEO score (H from W3), MC: its Mars-crosser score; P(NEO) with the "
             "population prior and flat; arc: first to last frame.", size=8, color=MUTE, gap=0.08)
    doc.table(("#", "verdict", "image (UTC)", "RA", "Dec", "W3", "°/day", "arc (h)", "score", "P(real)", "D2",
               "D2 MC", "P(NEO)", "P flat", "flagged by"),
              [(x["id"], x["verdict"], _date(x["t_ref"]), f"{x['ra']:.4f}", f"{x['dec']:+.4f}",
                "–" if x["mag"] is None else f"{x['mag']:.2f}", f"{x['rate']:.3f}",
                "–" if x.get("arc_h") is None else f"{x['arc_h']:.1f}", f"{x['score']:.1f}",
                "–" if x["p_real"] is None else f"{x['p_real']:.2f}", f"{x['d2']:.0f}", f"{x['d2_mc']:.0f}",
                "–" if x["p_neo"] is None else f"{x['p_neo']:.3f}",
                "–" if x["p_neo_flat"] is None else f"{x['p_neo_flat']:.3f}",
                x["by"] if x["p_neo"] is not None else "D2, no orbit") for x in f],
              (5, 8.5, 13.5, 8, 8, 5.5, 6, 5.5, 5.5, 6.5, 4.5, 5.5, 6.5, 6, 9.5), size=6.5)


def _comets(doc, c: dict):
    """The comets on the searched frames: those found, and the bright ones missed."""
    def _as(x):  # what the catalogue match called it, when not the comet's own name
        k = x["known_name"] or ""
        return ("the comet" if x["name"] in k else k[:24]) if k else (x.get("status") or "–")
    if not c.get("crossings"):
        return
    doc.new()
    doc.text(f"Comets ({c['identified']} identified)", size=12, weight="bold")
    doc.text(P.comets_text(c) + " A comet numbered as an asteroid too (107P = (4015) Wilson-Harrington, "
             "362P = (457175) 2008 GO98) is matched under its asteroid name.", gap=0.1)
    if c["found"]:
        doc.text("Found: a detection along the comet's predicted track. Identified: within 10″ (or 3× the ephemeris "
                 "error) at a rate within 25%; possible: within 60″ only. Offset: median over the frames; signal: the "
                 "stack at the predicted track (score scale); verdict – : not reviewed yet.", size=8.5, color=MUTE, gap=0.1)
        doc.text("Found", size=10, weight="bold", gap=0.04)
        doc.table(("comet", "match", "#", "verdict", "image (UTC)", "°/day (det.)", "offset", "signal", "Δ (AU)",
                   "catalogued as"),
                  [(x["full"][:24], x["match"], x["cid"] or "–", x["verdict"] or "–", _date(x["mjd"]),
                    f"{x['rate']:.3f} ({x['det_rate']:.3f})", f"{x['sep']:.1f}″",
                    "–" if x["at_track"] is None else f"{x['at_track']:.0f}",
                    "–" if x["dist_au"] is None else f"{x['dist_au']:.2f}", _as(x))
                   for x in c["found"]],
                  (20, 8, 6, 7.5, 15, 12, 6, 5.5, 6, 18), size=7)
    if c["missed"]:
        doc.text(f"Bright but not found (stacked signal at the predicted track ≥ {c['bright']:g})",
                 size=10, weight="bold", gap=0.04)
        doc.table(("comet", "image (UTC)", "°/day", "frames", "signal", "Δ (AU)", "V", "most likely why"),
                  [(x["full"][:28], _date(x["mjd"]), f"{x['rate']:.3f}", x["frames"], f"{x['at_track']:.0f}",
                    "–" if x["dist_au"] is None else f"{x['dist_au']:.2f}", "–" if x["v"] is None else f"{x['v']:.1f}",
                    x["why"]) for x in c["missed"]],
                  (25, 13, 6, 6, 6, 6, 5, 25), size=7)


def _diameters(doc, d: dict, png: Path, plt):
    """Diameters and albedos of the catalogued asteroids, calibrated on NEOWISE; the largest new ones."""
    from . import diameters as DM
    if not d.get("objects"):
        return
    doc.new()
    doc.text(f"Diameters and albedos ({d['objects']:,} asteroids, {d['new']:,} without a NEOWISE diameter)", size=12,
             weight="bold")
    doc.text(DM.text(d), gap=0.08)
    doc.text("NEATM with emissivity 0.9 and Bond albedo 0.03; W3 on WISE's catalogue scale. NEOWISE: its thermal fits "
             "(IRSA neowisesbpropv2), the one nearest in time, compared only within "
             f"{DM.SAME_EPOCH:g} days of this search's detection. Each asteroid: the median over its detections, the "
             f"error their spread plus {DM.SYS_FRAC:.0%} systematic. pV from the catalogue's H (H-G, G = 0.15), so it "
             f"carries H's error too. The list: OUT/{DM.CSV_NAME}.", size=8.5, color=MUTE, gap=0.1)
    try:
        DM.plot(d, png)
        img = plt.imread(str(png))
        doc.image(png, max_h=min((A4[0] - 2 * MARGIN) * img.shape[0] / img.shape[1], 3.4))
    except Exception as e:
        doc.text(f"(the figure could not be drawn: {e})", color=MUTE)
    try:
        pc = png.with_name("diameters_checks.png")
        DM.plot_checks(d, pc)
        img = plt.imread(str(pc))
        doc.text("Left: the ratio doesn't depend on how many of the visit's frames WISE's catalogue detected the "
                 "asteroid on, so NEOWISE's frame selection isn't the gap. Right: most asteroids without a NEOWISE "
                 "diameter were measured by WISE's catalogue on fewer frames than its moving-object pipeline needed "
                 "to link them (asteroids in WISE's association list, the visit searched here).", size=8.5,
                 color=MUTE, gap=0.06)
        doc.image(pc, max_h=min((A4[0] - 2 * MARGIN) * img.shape[0] / img.shape[1], 3.2))
    except Exception as e:
        doc.text(f"(the figure could not be drawn: {e})", color=MUTE)
    if d.get("largest_new"):
        doc.text("The largest without a NEOWISE diameter", size=10, weight="bold", gap=0.04)
        doc.table(("asteroid", "D (km)", "pV", "detections"),
                  [(x["name"][:34], f"{x['D']:.1f} ± {x['D_err']:.1f}", "–" if x["pV"] is None else f"{x['pV']:.3f}",
                    x["n"]) for x in d["largest_new"]], (40, 18, 10, 10), size=7.5)


def _inertia(doc, d: dict, png: Path, plt):
    """Thermal inertia, a pilot: the W3/W4 colour east against west of the Sun."""
    from . import inertia as IN
    if not d.get("by_size"):
        return
    doc.new()
    doc.text(f"Thermal inertia: a pilot ({d['n']:,} asteroids seen east and west of the Sun)", size=12, weight="bold")
    doc.text(IN.text(d), gap=0.08)
    doc.text("WISE looked 90° from the Sun, so it saw the morning side of an asteroid from one side of the Sun and the "
             "afternoon side from the other. Each asteroid's two detections, 120–240 days apart: ln(F3/F4) less "
             "NEATM's (η = 1) at each geometry, east minus west; the noise from both detections' W3 and W4 errors "
             "(W3: one over the track score). Spread: robust σ (1.4826 × the median absolute deviation); beyond "
             "the noise: the two subtracted in quadrature. Diameters from the section before. Noise only: the same "
             "pairs drawn from a normal of each pair's noise.", size=8.5, color=MUTE, gap=0.1)
    try:
        IN.plot(d, png)
        img = plt.imread(str(png))
        doc.image(png, max_h=min((A4[0] - 2 * MARGIN) * img.shape[0] / img.shape[1], 3.2))
    except Exception as e:
        doc.text(f"(the figure could not be drawn: {e})", color=MUTE)
    doc.table(("diameter", "asteroids", "mean east − west", "spread", "noise", "beyond the noise"),
              [(IN._bin(b), b["n"], f"{b['mean']:+.3f} ± {b['mean_err']:.3f}", f"{b['sd']:.3f}", f"{b['noise']:.3f}",
                f"{b['excess']:.3f}") for b in d["by_size"]], (18, 12, 22, 12, 12, 16), size=8)


def _links(doc, d: dict, png: Path, plt):
    """Linking detections of one uncatalogued object months apart: the validation, the search, the objects."""
    from . import link as LK
    if not d.get("val"):
        return
    doc.new()
    r = d.get("run") or {}
    doc.text("Linking detections months apart" + (f" ({len(r['objects'])} objects)" if r else ""), size=12,
             weight="bold")
    doc.text("A detection is a one-day arc; WISE sees a main-belt asteroid again five to seven months later. Each "
             "tracklet (a detection, its repeats merged) has a cloud of possible orbits (ranging in distance and "
             "radial speed), carried by an exact two-body step to every tracklet 3–250 days later. A later tracklet "
             "inside the cloud's region of the sky, moving at the rate the cloud predicts there, is a candidate; one "
             "orbit is then fitted to both (least squares, light time, a free offset per later tracklet for the "
             f"planets' pull, prior {LK.PERTURB_ARCSEC:g}″ per 100 days). Then the brightness test: on the fitted "
             "orbit, the NEATM diameter from each tracklet's W3 flux must agree, and where W4 is measured the W3/W4 "
             "colour must match the orbit's distance from the Sun (only for tracklets at least "
             f"{LK.COLOUR_MIN_GAP:g} days apart: over a few days the orbit fixes that distance too loosely).", gap=0.08)
    doc.text(LK.text(d), gap=0.08)
    cal = d["val"]["brightness_cal"]
    doc.text(f"Brightness test calibrated on the true pairs: σ(ln D) = {cal['size_sig']:.3f} per tracklet (rotation, "
             f"beaming), colour offset {cal['colour_off']:+.3f} and σ = {cal['colour_sig']:.3f} in ln(F3/F4) (thermal "
             f"inertia, beaming; from pairs ≥ {LK.COLOUR_MIN_GAP:g} days apart); a pair fails beyond {LK.BRIGHT_Z:g}σ in either. Faint detections with fewer than "
             f"{LK.MIN_OBS} PSF-fit positions use the stacked track's position in each frame it used "
             f"(σ = {LK.TRACK_SIG:g}″). Files: OUT/{LK.LINKS}, OUT/{LK.VALIDATION}.", size=8.5, color=MUTE, gap=0.1)
    try:
        LK.plot(d, png)
        img = plt.imread(str(png))
        doc.image(png, max_h=min((A4[0] - 2 * MARGIN) * img.shape[0] / img.shape[1], 3.2))
    except Exception as e:
        doc.text(f"(the figure could not be drawn: {e})", color=MUTE)
    rows = LK.objects_table(d)
    if rows:
        f = lambda x, fmt: "–" if x is None else format(x, fmt)
        doc.text("The linked objects, best fit first", size=10, weight="bold", gap=0.04)
        if any(not x["one_orbit"] for x in rows):
            doc.text("*: no one orbit fits all its tracklets (χ²/dof is the best pair's), so at least one pair is false.",
                     size=8.5, color=MUTE, gap=0.04)
        doc.table(("detections", "first image", "arc (d)", "seen", "χ²/dof", "a (AU)", "e", "i (°)", "z size",
                   "z colour"),
                  [(x["ids"][:38], _date(x["mjd"]), f"{x['arc']:.1f}", x["seen"], f"{x['chi2_dof']:.2f}", f(x["a"], ".2f"),
                    f(x["e"], ".2f"), f(x["i"], ".1f"), f(x["z_size"], ".1f"), f(x["z_colour"], ".1f")) for x in rows],
                  (27, 17, 7, 5, 7, 7, 6, 6, 7, 7), size=7)


def _variable(doc, v: dict, png: Path, plt):
    """Detections whose brightness changes a lot within the visit, with their light curves."""
    from . import variable as VA
    if not v.get("measured"):
        return
    doc.new()
    doc.text(f"Unusual brightness changes ({len(v['flagged'])} detections, {v['objects']} objects)", size=12,
             weight="bold")
    doc.text(VA.text(v), gap=0.08)
    doc.text("The flux is measured along the track on every frame it crosses, not only those it was found on. Range: "
             f"the second-brightest over the second-faintest frame with W3 SNR ≥ {v['min_snr']:g} (at least "
             f"{v['min_frames']} such frames), so one frame with a star, a cosmic ray or masked pixels on the track can't "
             "set it; the full range can, and on catalogued asteroids it disagrees with WISE's catalogue far more often. "
             "A geometric change is negligible within a day for a main-belt asteroid (0.02 mag), so a range of a "
             "magnitude or more is the asteroid itself: an elongated or binary body rotating slowly enough to show it "
             "within the visit, or activity. W4 σ: how much the same two frames differ in W4, positive the same way. "
             "WISE cat.: the same trimmed range from WISE's single-exposure catalogue on the same frames (neowise "
             "variable --check); ✗ it doesn't back the range up (under 60% of it); none: nothing in the catalogue on "
             "the track; – not checked or too few frames there.", size=8.5, color=MUTE, gap=0.1)
    try:
        VA.plot(v, png)
        img = plt.imread(str(png))
        h = min((A4[0] - 2 * MARGIN) * img.shape[0] / img.shape[1], 4.2)
        doc.image(png, max_h=h)
    except Exception as e:  # the table still goes in
        doc.text(f"(the figure could not be drawn: {e})", color=MUTE)
    doc.table(("asteroid", "#", "image (UTC)", "frames", "hours", "range", "σ", "W4 σ", "WISE cat.", "verdict"),
              [(x["name"][:30], x["id"], _date(x["t_ref"]), len(x["lc"]["frames"]),
                "–" if x["span_h"] is None else f"{x['span_h']:.1f}", f"{x['var_amp']:.2f}", f"{x['var_sig']:.0f}",
                "–" if x["var_w4"] is None else f"{x['var_w4']:+.1f}",
                "none" if x["cat_none"] else "–" if x["cat_amp"] is None else
                f"{x['cat_amp']:.2f}" + ("" if x["cat_agrees"] else " ✗"), x["verdict"] or "–")
               for x in v["flagged"]],
              (26, 7, 12, 6, 6, 6, 5, 6, 7, 9), size=7)
    if v.get("sheets"):
        doc.new()
        doc.text("Two cutout sheets: one range real, one not", size=10, weight="bold", gap=0.04)
        doc.text("Upper row: each frame, the fitted track at the cross; lower row: the other frames' median "
                 "subtracted; z: the signal-to-noise ratio along the track; green: the frames stacked.", size=8.5,
                 color=MUTE, gap=0.1)
        for x in v["sheets"]:
            img = doc.plt.imread(str(x["path"]))
            h = min((A4[0] - 2 * MARGIN) * img.shape[0] / img.shape[1], 3.4)
            doc.need(h + 0.6)
            doc.text(f"{x['name']} · #{x['id']} · {_date(x['t_ref'])} UTC · range {x['var_amp']:.2f} mag at "
                     f"{x['var_sig']:.0f}σ", size=8, weight="bold", gap=0.02)
            doc.text("The range is " + x["note"], size=8, color=MUTE, gap=0.04)
            doc.image(x["path"], max_h=h)
    if (v.get("by_size") or {}).get("bins"):
        doc.new()
        doc.text("Range against size", size=10, weight="bold", gap=0.04)
        doc.text(VA.size_text(v["by_size"]), size=9, gap=0.06)
        doc.text(f"Diameters from the section that follows. Per-frame error under {v['by_size']['max_err']:g} mag "
                 "(the range over its significance); the noise's expected trimmed range for that many frames taken out "
                 "in quadrature.", size=8.5, color=MUTE, gap=0.08)
        try:
            pz = png.with_name("variable_size.png")
            VA.plot_size(v["by_size"], pz)
            img = plt.imread(str(pz))
            doc.image(pz, max_h=min((A4[0] - 2 * MARGIN) * img.shape[0] / img.shape[1], 3.0))
        except Exception as e:
            doc.text(f"(the figure could not be drawn: {e})", color=MUTE)
    if v.get("epochs"):
        doc.new()
        doc.text("At their other WISE visits", size=10, weight="bold", gap=0.04)
        doc.text(VA.epochs_line(v["epochs"]), size=9, gap=0.06)
        doc.text("Each visit's light curve from WISE's single-exposure catalogue along the track seen from WISE (the "
                 "nearest source within 2″ on each frame, SNR ≥ 5), relative to the visit's median, brighter up: W3 in "
                 "2010, W2 (or W1) after, when only those were taken. In colour the visits with a trimmed range of "
                 "1 mag or more; legend: date, band, range.", size=8.5, color=MUTE, gap=0.08)
        try:
            pe = png.with_name("variable_epochs.png")
            VA.plot_epochs(v["epochs"], pe)
            img = plt.imread(str(pe))
            doc.image(pe, max_h=min((A4[0] - 2 * MARGIN) * img.shape[0] / img.shape[1], 3.0))
        except Exception as e:
            doc.text(f"(the figure could not be drawn: {e})", color=MUTE)
        doc.text(VA.epochs_discussion(v["epochs"]), size=8.5, gap=0.08)
    for num, ep in (v.get("epochs") or {}).items():
        doc.text(f"({num}) at every WISE visit", size=10, weight="bold", gap=0.04)
        doc.text(VA.epochs_text(num, ep) + " From WISE's single-exposure catalogue (IRSA), along the track JPL "
                 "Horizons gives; ranges trimmed as above, magnitudes at SNR ≥ 5. Reflected light dominates W1, and "
                 "after 2010 (NEOWISE) only W1 and W2 were taken.", size=8.5, color=MUTE, gap=0.08)
        doc.table(("dates (UTC)", "frames", "r (AU)", "Δ (AU)", "phase", "band: median, trimmed range (full)"),
                  [(_date(x["mjd0"]) + ("" if _date(x["mjd1"]) == _date(x["mjd0"]) else f" – {_date(x['mjd1'])[5:]}"),
                    x["n"], f"{x['r']:.2f}", f"{x['delta']:.2f}", f"{x['phase']:.0f}°",
                    "; ".join(f"{b} {s['median']:.2f}, " + ("–" if s["range"] is None else f"{s['range']:.2f}")
                              + f" ({s['full']:.2f})" for b, s in x["bands"].items()))
                   for x in ep],
                  (18, 6, 6, 6, 6, 50), size=7)


def _compute(doc, c: dict):
    """What the search took: running time, worker time per stage, fetching, review."""
    if not c or not c.get("visits"):
        return
    doc.new()
    doc.text("What it took", size=12, weight="bold")
    doc.text(P.compute_text(c), gap=0.1)
    rows = [("Calendar time", f"{c['days']:.0f} days" if c.get("days") else "–"),
            ("Campaign running", f"{c['active_h']:,.0f} h ({c['jobs']} searches at a time)"),
            ("Searching, all steps", f"{c['worker_h']:,.0f} worker-h; median {c['median_visit_s'] / 60:.1f} min per visit, "
                                     f"{c['per_frame_s']:.0f} s per frame")]
    rows += [(f"  detector: {s['label']}", f"{s['h']:,.0f} h") for s in c["stages"]]
    rows.append(("  W4 gate, orbits, sheets, start-up", f"{max(c['worker_h'] - c['detector_h'], 0):,.0f} h"))
    f = c.get("fetch") or {}
    if f.get("fetched"):
        rows.append(("Fetching from IRSA (alongside)", f"{f['fetch_h']:,.0f} h for {f['fetched']:,} fetches; median "
                                                       f"{f['median_fetch_s'] / 60:.1f} min; {f['irsa_requests']:,} requests, "
                                                       f"{f['irsa_refused']:,} refused"))
    hw = c["hardware"]
    rows.append(("Hardware", f"{hw.get('cpu') or '–'} ({hw.get('threads')} threads); {hw.get('gpu') or 'no GPU'}"))
    rows.append(("Review", f"{c['human_verdicts']:,} verdicts, {c['reviewers']} reviewer(s), ~{c['review_h']:,.0f} h; "
                           f"{c['auto_confirmed']:,} confirmed automatically"))
    doc.table(("", ""), rows, (40, 60), size=8)
    doc.text("Worker time adds up each search's own time, so with searches running side by side it exceeds the running "
             "time. A visit searched again after a fix counts once (its last search); the earliest visits were searched with "
             "slower versions of the code. The detector's null calibration and loading: the detect step's wall time less "
             f"the search's own stages, from the step's log timestamps for the {c.get('detect_from_logs', 0):,} visits "
             "searched before the step was timed as a whole. The checks before the campaign (calibrating the null ratios "
             f"across visits, injections), the daily ranking and these reports aren't counted. Review time: the gaps between one reviewer's verdicts, breaks "
             f"over {c['review_gap_s'] // 60} min left out.", size=8, color=MUTE, gap=0.1)


def write_report(out, path=None, include_likely: bool = True, db=None, data=None, lookup: bool = True) -> Path:
    """The report as a PDF at ``path`` (default ``OUT/report.pdf``)."""
    from matplotlib.backends.backend_pdf import PdfPages
    out = Path(out)
    db = db or C.connect(out)
    if lookup and data is None:
        P.fetch_discoveries(out, db, include_likely)
    d = data or P.data(out, db, include_likely)
    st = C.status_summary(out, db=db)
    path = Path(path) if path else out / "report.pdf"
    plt = P._plt()
    now = datetime.now().astimezone()
    which = P.which(include_likely)
    with tempfile.TemporaryDirectory() as tmp, PdfPages(path) as pdf:
        info = pdf.infodict()
        info["Title"], info["Subject"] = "NEOfind W3+W4 campaign report", f"Campaign {out}"
        doc = _Doc(pdf, plt, f"NEOfind W3+W4 campaign report · {now:%Y-%m-%d %H:%M %Z}")
        doc.new()
        doc.text("NEOfind W3+W4 campaign report", size=17, weight="bold", gap=0.04)
        doc.text(f"{out} · made {now:%Y-%m-%d %H:%M %Z} · {which} detections", size=8.5, color=MUTE, gap=0.16)
        doc.text("Summary", size=12, weight="bold")
        rv = st.get("review", {})
        visits = st["visits"].get("done", 0)
        hours = (db.execute("SELECT SUM(seconds) FROM visits WHERE status='done'").fetchone()[0] or 0) / 3600
        b = st.get("bands") or {}
        row = db.execute("SELECT value FROM meta WHERE key='settings'").fetchone()
        lat_max = json.loads(row[0]).get("lat_max", 10.0) if row else 10.0
        cover = (f" ({b['near']['visits_done']} within {lat_max:g}° of the ecliptic, "
                 f"{b['wide']['visits_done']} beyond it)") if b else ""
        n_cand = sum(st["candidates"].values())
        n_auto = db.execute("SELECT COUNT(*) FROM candidates WHERE verdict='rejected' "
                            "AND note LIKE 'auto: P(real)%'").fetchone()[0]
        doc.text(f"{visits:,} WISE visits searched{cover}, on {sum(st['fields'].values()) - st['fields'].get('pending', 0):,} "
                 f"fields, in {hours:,.0f} hours of searching. {n_cand:,} detections passed the W3+W4 search; "
                 f"{rv.get('confirmed', 0):,} are confirmed, {rv.get('likely', 0):,} likely and {rv.get('rejected', 0):,} "
                 f"discarded in the blind review, and {rv.get('to review', 0):,} are still to review."
                 + (f" {n_auto:,} of the discarded were not reviewed: uncatalogued, with P(real) below 0.5."
                    if n_auto else ""))
        if st.get("projected_active_hours"):
            doc.text(f"About {st['remaining_visits']:,} visits are left near the ecliptic, roughly "
                     f"{st['projected_active_hours']:,} more hours of searching at the present rate"
                     + (f"; beyond the band, about {st['wide_projection']['remaining_visits']:,} visits "
                        f"({st['wide_projection']['fraction_done']:.1%} done), roughly "
                        f"{st['wide_projection']['projected_active_hours']:,} hours" if st.get("wide_projection") else "")
                     + ".", gap=0.16)
        doc.text("Significant findings", size=12, weight="bold")
        for k, (head, txt) in enumerate(findings(d, st, include_likely), 1):
            doc.text(f"{k}. {head}", size=9.5, weight="bold", gap=0.02)
            doc.text(txt, indent=0.18, gap=0.1)

        # the detections not catalogued
        mot = d["motion"]
        new = sorted((o for o in mot["objects"] if o["catalogue"] == "not catalogued"),
                     key=lambda o: -(o.get("sigma") or 0))
        doc.new()
        doc.text(f"Detections not catalogued ({len(new)})", size=12, weight="bold")
        doc.text(("Confirmed, likely or not yet reviewed (verdict \"not reviewed\"; possibly false)" if include_likely == P.ALL
                  else "Confirmed or likely in the blind review") +
                 ", with no catalogued asteroid there; the most unusual motion first "
                 "(σ: distance from the catalogued main belt's motion). Arc: first to last frame the track was measured on; "
                 "fr.: frames. Near: a catalogued asteroid close by but too far to be the detection, with its SkyBoT "
                 "orbit class.",
                 size=8.5, color=MUTE, gap=0.1)
        near_kind = P.skybot_classes(db, [o["id"] for o in new if o.get("near")])

        def near(o):
            if not o.get("near"):
                return ""
            k = P.class_label(near_kind.get(o["id"]))
            return o["near"].replace('"', "″") + (f" ({k})" if k else "")
        if new:
            doc.table(("#", "verdict", "image (UTC)", "RA", "Dec", "W3", "°/day", "PA", "arc / span", "fr.",
                       "score", "σ", "near (catalogued; type)"),
                      [(o["id"], "not reviewed" if o.get("unreviewed") else o["verdict"], _date(o["t_ref"]), f"{o['ra']:.4f}", f"{o['dec']:+.4f}",
                        "–" if o["mag"] is None else f"{o['mag']:.2f}", f"{o['rate']:.3f}", f"{o['pa']:.0f}",
                        _arc(o.get("arc_arcsec"), o.get("span_hours")), o.get("n_frames") or "–", f"{o['score']:.1f}",
                        "–" if o.get("sigma") is None else f"{o['sigma']:.1f}", near(o)[:36])
                       for o in new],
                      (3.4, 7.0, 11.2, 6.8, 6.8, 3.9, 4.5, 3.1, 8.8, 3.0, 4.4, 3.4, 21.6), size=6.8)
        else:
            doc.text("None yet.")

        # the sky map: every detection, then those not catalogued
        from .skymap import write_skymap
        doc.new()
        doc.text("Sky map", size=12, weight="bold")
        doc.text(f"Where the {which} detections are on the sky (equatorial coordinates, Hammer projection, RA increasing "
                 "to the left), over the fields searched (grey squares); solid line: the ecliptic, dotted: the edge of "
                 "the band near it. Filled: confirmed, rings: likely." + (" Not reviewed: catalogued ones filled, the others "
                 "rings." if include_likely == P.ALL else ""), size=8.5, color=MUTE, gap=0.12)
        half = (A4[1] - 2 * MARGIN - 1.2) / 2
        for only in (False, True):
            png = write_skymap(out, Path(tmp) / f"skymap{int(only)}.png", only, include_likely)
            doc.image(png, max_h=half)

        # the plots
        for name in ORDER:
            if name == "neo_methods" and not (d.get("neo_methods") or {}).get("catalogued"):
                continue  # no digest2 scores yet (neowise digest2 OUT)
            png = Path(tmp) / f"{name}.png"
            try:
                P.render(name, d, db, png)
            except Exception as e:  # one plot failing doesn't lose the report
                doc.new()
                doc.text(TITLES[name], size=12, weight="bold")
                doc.text(f"(could not be drawn: {e})", color=MUTE)
                continue
            cap = CAPTIONS[name].format(min_frames=d["completeness"]["min_frames"],
                                        snr_floor=d["completeness"]["snr_floor"])
            if name in V.NAMES and (d.get("value_headlines") or {}).get(name):
                cap += " " + d["value_headlines"][name]
            if name == "neo_methods":
                from . import digest2
                cap += " " + digest2.compare_text(d["neo_methods"])
            if name == "single_frame" and d.get("single_frame"):
                cap += " " + P.single_frame_text(d["single_frame"])
            if include_likely == P.ALL:
                cap = (cap.replace("confirmed and likely", which).replace("confirmed or likely", which.replace(" and ", " or "))
                       + " Includes the detections not reviewed yet: catalogued ones drawn as confirmed, the others as likely.")
            img = plt.imread(str(png))
            full = A4[1] - 2 * MARGIN - 0.9  # the page less a title and caption
            h = min((A4[0] - 2 * MARGIN) * img.shape[0] / img.shape[1], full)
            text_h = 0.45 + 0.17 * (len(textwrap.wrap(cap, int(WRAP * 9 / 8.5))) + 1)
            if name == ORDER[0] or doc.y - (text_h + h) < MARGIN:
                doc.new()  # starts a page unless it fits under the one before
            else:
                doc.y -= 0.2
            doc.text(TITLES[name], size=12, weight="bold")
            doc.text(cap, size=8.5, color=MUTE, gap=0.12)
            doc.image(png, max_h=min(full, doc.y - MARGIN))
            if name == "orbits":
                _orbit_tables(doc, d["orbits"])
            if name == "neo_methods":
                _neo_methods(doc, d["neo_methods"])

        # seen before discovery
        dl = d.get("discovery") or {}
        if dl.get("objects"):
            doc.new()
            doc.text(f"Catalogued asteroids seen by WISE before discovery ({dl['before']})", size=12, weight="bold")
            doc.text("Years before: discovery date minus the date of the earliest WISE image the asteroid was found on. "
                     "Type: SkyBoT's orbit class. Date from: the credited discovery (JPL's Small-Body Database) or, with none, "
                     "the provisional designation.",
                     size=8.5, color=MUTE, gap=0.1)
            kinds = P.skybot_classes(db, [o["id"] for o in dl["objects"]])
            doc.table(("#", "asteroid", "type", "WISE image", "discovered", "yrs before", "date from", "discoverer"),
                      [(o["id"], o["known_name"][:26], P.class_label(kinds.get(o["id"]))[:22] or "–", o["image"],
                        o["discovered"], f"{o['lag']:.1f}", "discovery" if o["source"] == "discovery" else "designation",
                        (o.get("who") or "")[:26])
                       for o in dl["objects"]],
                      (4, 15, 12, 8.4, 8.4, 6.6, 8.6, 15), size=7)

        _comets(doc, d.get("comets") or {})
        _variable(doc, d.get("variable") or {}, Path(tmp) / "variable.png", plt)
        _diameters(doc, d.get("diameters") or {}, Path(tmp) / "diameters.png", plt)
        _inertia(doc, d.get("inertia") or {}, Path(tmp) / "inertia.png", plt)
        _links(doc, d.get("links") or {}, Path(tmp) / "links.png", plt)
        _compute(doc, d.get("compute") or {})

        doc.new()
        doc.text("How the results were made", size=12, weight="bold")
        for t in ("The campaign searches WISE's 2010 W3 (12 µm) single-exposure frames of each visit for moving objects with a "
                  "matched filter along trial tracks, W3 and W4 (22 µm) together, with W4 as a check on each track "
                  "where W4 frames exist.",
                  *TRACK_SCORE,
                  "Every detection gets a blind review (confirm, likely, or discard) from its cutout sheet, before its "
                  "catalogue match is shown. Catalogued asteroids come from SkyBoT, their positions shifted from the Earth "
                  "to the spacecraft.",
                  "Discovery dates come from JPL's Small-Body Database (only the asteroid's number is sent). An unnumbered "
                  "asteroid has no credited discovery; the date its provisional designation encodes (year and half month) "
                  "stands in, good to about a week.",
                  "Making this report sends nothing to the Minor Planet Center; submissions are made separately "
                  "(the review page's Export for MPC)."):
            doc.text(t, gap=0.1)

        _ranking(doc, out, db)

        # last: the cutout sheets of the detections not catalogued
        _gallery(doc, d["gallery"], P.sheets(db, [o["id"] for o in d["gallery"]]),
                 P.skybot_classes(db, [o["id"] for o in d["gallery"] if o.get("near")]))
        doc.close()
    return path
