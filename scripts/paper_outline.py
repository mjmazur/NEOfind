#!/usr/bin/env python
"""A paper outline from a campaign's current results, as Markdown.

    python scripts/paper_outline.py OUT                       # -> OUT/paper/outline_jrasc.md and
                                                              #    OUT/paper/overleaf/main.tex + media/
    python scripts/paper_outline.py OUT --journal mnras       # Monthly Notices of the RAS
    python scripts/paper_outline.py OUT --journal aastex      # AAS journals: AJ, PASP (AASTeX 6.31)
    python scripts/paper_outline.py OUT --journal psj         # the Planetary Science Journal (AASTeX 7)
    python scripts/paper_outline.py OUT --journal icarus      # Icarus (Elsevier's elsarticle)
    python scripts/paper_outline.py OUT -o outline.md --title "..."

Every number comes from the campaign as it stands (the same numbers as the
review page's plots and the PDF report: ``plots.data``, ``precovery.json``,
the review database), so the outline can be made again as the campaign goes
on. The astrometry check against JPL Horizons (README, 16 Nov 2026) is
quoted as measured then. Nothing is sent anywhere.

Journals (``--journal``): ``jrasc``, the Journal of the Royal Astronomical
Society of Canada (the default); ``mnras``, Monthly Notices of the Royal
Astronomical Society; or ``aastex``, the AAS journals' AASTeX class (the
Astronomical Journal and PASP); ``psj``, the Planetary Science Journal
in AASTeX 7 (``aastex701.cls``, kept in ``scripts/tex``, is copied next
to main.tex); or ``icarus``, Icarus in Elsevier's ``elsarticle`` class,
with its highlights in highlights.txt. Their notes are pointers only:
check the current author guidelines before submitting.
"""

import argparse
import collections
import json
import sqlite3
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neowise import campaign as C  # noqa: E402
from neowise import plots as P  # noqa: E402
from neowise import rank as K  # noqa: E402
from neowise import report as RP  # noqa: E402
from neowise import value as V  # noqa: E402
from neowise import variable as VA  # noqa: E402

# The authors, in order; the first is the corresponding author (more to be added).
AUTHORS = [{"name": "M. J. Mazur", "email": "mmazur5@uwo.ca", "affil": "Department of Physics and Astronomy, University of Western Ontario, 1151 Richmond St., London, Ontario, N6A 3K7, Canada"}]
TITLE = "Asteroids below the single-frame limit in the cryogenic WISE archive: a GPU shift-and-stack search of the 12 and 22 µm images"

JOURNALS = {
    "jrasc": {
        "name": "Journal of the Royal Astronomical Society of Canada (JRASC)",
        "notes": [
            "Research papers go through peer review; check the current author guidelines on rasc.ca for length, "
            "figure format, reference style and how to submit.",
            "The readership is broad (professional and amateur): keep the method explained without jargon, and say "
            "what a reader with archive access could repeat.",
            "Author-year references, e.g. (Wright et al. 2010).",
        ],
        "keywords": None,
    },
    "mnras": {
        "name": "Monthly Notices of the Royal Astronomical Society (MNRAS)",
        "notes": [
            "Written with the mnras LaTeX class (or the Word template); check the current instructions to authors.",
            "Abstract in one paragraph; keywords from the MNRAS keyword list (at most six).",
            "Author-year references; a data availability statement is required.",
        ],
        "keywords": ["minor planets, asteroids: general", "methods: data analysis", "techniques: image processing",
                     "surveys", "infrared: planetary systems"],
    },
    "aastex": {
        "name": "an AAS journal (PSJ, AJ) or PASP, with AASTeX",
        "notes": [
            "Written with the AASTeX 6.31 class, two-column preprint style; AASTeX 7 is current, so check the AAS "
            "author instructions and the journal (PSJ, AJ or PASP) before submitting.",
            "The Planetary Science Journal if the paper leads with the results (new and recovered asteroids, "
            "completeness, NEO candidates); PASP if it leads with the method; AJ for either. Check each one's "
            "current article charges and open-access terms.",
            "Keywords from the Unified Astronomy Thesaurus (UAT), with their numbers; the ones suggested here "
            "need checking against the UAT.",
            "The AAS journals ask for the software and facilities used to be listed (filled in at the end) and for "
            "data behind figures and tables to be in a repository (e.g. Zenodo).",
            "Author-year references (natbib); a short AAS-style reference list.",
        ],
        "keywords": ["Asteroids (72)", "Near-Earth objects (1092)", "Infrared astronomy (786)",
                     "Sky surveys (1464)", "Astronomy data analysis (1858)"],
    },
}

JOURNALS["psj"] = {
    "name": "The Planetary Science Journal (PSJ)",
    "notes": [
        "Written with AASTeX 7.0.1 (aastex701.cls, sent with main.tex): line numbers on (required for "
        "submission and revision), and longbib (reference titles, required by PSJ).",
        "Dual anonymous review: the editorial office removes the authors, affiliations and acknowledgements for "
        "the reviewers; cite our own earlier work in the third person (\"Mazur et al. (2018) found\", not "
        "\"we found\").",
        "Abstract at most 250 words; at most six keywords (UAT concepts with their numbers), in alphabetical order; "
        "UAT concepts are also asked for at submission.",
        "Every reference needs its title (ADS's \"Icarus\" export has them). Data behind figures and tables in a "
        "repository (e.g. Zenodo), cited with a DOI; software in \\software, facilities in \\facilities.",
        "Fully open access; 2026 charges: $69.51 per 350 words of text and $61.40 per figure or table (no "
        "discount for Western authors found).",
    ],
    "keywords": ["Asteroids (72)", "Astronomy data analysis (1858)", "Infrared astronomy (786)",
                 "Near-Earth objects (1092)", "Sky surveys (1464)"],
}
JOURNALS["icarus"] = {
    "name": "Icarus",
    "notes": [
        "Written with Elsevier's elsarticle class (preprint, review: double spaced, 12 pt, line numbers) and "
        "author-year references, e.g. (Wright et al., 2010). Check the current Icarus Guide for Authors (its "
        "page could not be read when this was made).",
        "Highlights: 3-5 bullet points of at most 85 characters each, in a separate file (highlights.txt, "
        "made with main.tex).",
        "Keywords from the Icarus keyword list (the ones suggested here need checking against it).",
        "References with titles, the full author list and page ranges (check each on ADS).",
        "Elsevier's declarations: competing interests, CRediT author contributions, and the use of generative AI "
        "in the writing (placeholders at the end of the paper). A data availability statement.",
        "Hybrid journal: open access optional. Western Libraries covers open access charges in Elsevier's hybrid "
        "journals; confirm with the library that this includes Icarus before choosing open access.",
    ],
    "keywords": ["Asteroids", "Near-Earth objects", "Infrared observations", "Image processing"],
}

# The titles of the references, for the journals that print them (PSJ, Icarus)
REF_TITLES = {
    "berthier2006": "SkyBoT, a new VO service to identify Solar System objects",
    "cutri2012": "Explanatory Supplement to the WISE All-Sky Data Release Products",
    "gaia2023": "Gaia Data Release 3. Summary of the content and survey properties",
    "grav2011": "The Pan-STARRS Synthetic Solar System Model: a tool for testing and efficiency determination of "
                "the Moving Object Processing System",
    "heinze2015": "Digital tracking observations can discover asteroids ten times fainter than conventional "
                  "searches",
    "keys2019": "The digest2 NEO classification code",
    "mazur2018": "Reprocessing WISE Space Telescope imagery with a matched-filter moving-object software pipeline",
    "mainzer2011": "Preliminary results from NEOWISE: an enhancement to the Wide-field Infrared Survey Explorer for "
                   "Solar System science",
    "shao2014": "Finding very small near-Earth asteroids using synthetic tracking",
    "wright2010": "The Wide-field Infrared Survey Explorer (WISE): mission description and initial on-orbit "
                  "performance",
}

# The references in Icarus's form (authors. year. title. journal volume, page); check each on ADS (full author
# lists and page ranges) before submitting
ICARUS_REFS = {
    "berthier2006": "Berthier, J., Vachier, F., Thuillot, W., et al., 2006. {t}. In: Astronomical Data Analysis "
                    "Software and Systems XV. ASP Conf. Ser. 351, 367.",
    "cutri2012": "Cutri, R.M., et al., 2012. {t}. IPAC/Caltech, Pasadena.",
    "gaia2023": "Gaia Collaboration, Vallenari, A., et al., 2023. {t}. Astron. Astrophys. 674, A1.",
    "grav2011": "Grav, T., Jedicke, R., Denneau, L., et al., 2011. {t}. Publ. Astron. Soc. Pac. 123, 423.",
    "heinze2015": "Heinze, A.N., Metchev, S., Trollo, J., 2015. {t}. Astron. J. 150, 125.",
    "keys2019": "Keys, S., Vere\\v{{s}}, P., Payne, M.J., et al., 2019. {t}. Publ. Astron. Soc. Pac. 131, 064501.",
    "mazur2018": "Mazur, M.J., Hildebrand, A.R., Gural, P.S., 2018. {t}. Lunar Planet. Sci. XLIX, Abstract 2242.",
    "mainzer2011": "Mainzer, A., et al., 2011. {t}. Astrophys. J. 731, 53.",
    "shao2014": "Shao, M., Nemati, B., Zhai, C., et al., 2014. {t}. Astrophys. J. 782, 1.",
    "wright2010": "Wright, E.L., et al., 2010. {t}. Astron. J. 140, 1868.",
}

# The astrometry check (README "Astrometry checked against JPL Horizons", 16 Nov 2026)
ASTROMETRY_CHECK = {
    "date": "16 Nov 2026", "objects": 300, "frames": 2648, "measured_frames": 1067,
    "bias_along": 0.02, "bias_across_track": -0.22, "dec_offset_track": 0.23, "dec_offset_measured": 0.21,
    "tracklet_rms": 0.6, "sigma_scale": 1.23, "sigma_floor": 0.38,
}

REFERENCES = [  # (key, in-text citation, entry); check each against ADS before submitting
    ("berthier2006", "Berthier et al. 2006", "Berthier J., Vachier F., Thuillot W., et al., 2006, ASP Conf. Ser. 351, 367 (SkyBoT)"),
    ("cutri2012", "Cutri et al. 2012", "Cutri R. M., et al., 2012, Explanatory Supplement to the WISE All-Sky Data Release Products"),
    ("gaia2023", "Gaia Collaboration 2023", "Gaia Collaboration, Vallenari A., et al., 2023, A&A, 674, A1 (Gaia DR3)"),
    ("grav2011", "Grav et al. 2011", "Grav T., Jedicke R., Denneau L., et al., 2011, PASP, 123, 423 (Pan-STARRS "
                                     "synthetic solar system model)"),
    ("heinze2015", "Heinze et al. 2015", "Heinze A. N., Metchev S., Trollo J., 2015, AJ, 150, 125 (digital tracking)"),
    ("keys2019", "Keys et al. 2019", "Keys S., Vereš P., Payne M. J., et al., 2019, PASP, 131, 064501 (digest2)"),
    ("mazur2018", "Mazur et al. 2018", "Mazur M. J., Hildebrand A. R., Gural P. S., 2018, Reprocessing WISE Space "
                                       "Telescope Imagery with a Matched-Filter Moving-Object Software Pipeline, "
                                       "49th Annual Lunar and Planetary Science Conference, id. 2242 "
                                       "(2018LPI....49.2242M)"),
    ("mainzer2011", "Mainzer et al. 2011", "Mainzer A., et al., 2011, ApJ, 731, 53 (NEOWISE)"),
    ("shao2014", "Shao et al. 2014", "Shao M., Nemati B., Zhai C., et al., 2014, ApJ, 782, 1 (synthetic tracking)"),
    ("wright2010", "Wright et al. 2010", "Wright E. L., et al., 2010, AJ, 140, 1868 (WISE)"),
]


def _pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


def _mode_caption(n: dict, cap: str) -> str:
    """A figure caption for the detections shown (``gather``'s ``mode``)."""
    if n.get("mode") != P.CATALOGUED:
        return cap
    for a, b in (("confirmed and likely catalogued asteroids", "catalogued asteroids found (reviewed or not)"),
                 ("confirmed or likely catalogued asteroids", "catalogued asteroids found (reviewed or not)"),
                 ("confirmed and likely detections", "confirmed and likely detections (the catalogued ones also "
                                                     "when not reviewed yet)")):
        cap = cap.replace(a, b).replace(a[0].upper() + a[1:], b[0].upper() + b[1:])
    return cap


LIMIT_SAMPLE = 40  # finished visits whose saved detector config is read for the linking limits


def search_limits(db, settings: dict) -> dict:
    """The motion limits the campaign searched with: the shift-and-stack's
    from the campaign's saved settings (``meta`` settings, which every
    search is run with), the linking path's from the detector config saved
    in the visits' ``detections.json`` (the most common value over a
    sample), and how many detections are faster than the stack's limit."""
    cfgs = []
    for (d,) in db.execute("SELECT dir FROM visits WHERE status='done' ORDER BY RANDOM() LIMIT ?", (LIMIT_SAMPLE,)):
        try:
            cfgs.append(json.loads((Path(d) / "detections.json").read_text()).get("config") or {})
        except (OSError, ValueError):
            pass

    def common(k, default=None):
        c = collections.Counter(x.get(k) for x in cfgs if x.get(k) is not None)
        return c.most_common(1)[0][0] if c else default
    stack = settings.get("stack_rate_max") or common("stack_rate_max")
    fast, n = db.execute("SELECT SUM(rate > ?), COUNT(*) FROM candidates", (stack or 0,)).fetchone()
    return {"stack": stack, "link": common("link_rate_max"), "peak": common("peak_threshold"),
            "min_det": common("min_detections"), "linking": bool(common("link", True)),
            "fast": fast or 0, "n": n or 0,
            "fastest": db.execute("SELECT MAX(rate) FROM candidates").fetchone()[0]}


def _rate(v) -> str:
    return f"{v:g} deg/day"


def gather(out: Path, mode=P.CATALOGUED) -> dict:
    """The numbers the outline quotes. ``mode``: the detections the figures
    show (``plots.chosen``); by default the confirmed and likely, and every
    catalogued asteroid not reviewed yet (the catalogue says it's real)."""
    db = C.connect(out)
    st = C.status_summary(out, db=db)
    d = P.data(out, db, include_likely=mode)
    q = lambda s, *a: db.execute(s, a).fetchone()[0]  # noqa: E731
    n = {"status": st, "data": d, "db": db, "out": out, "mode": mode}
    n["visits"] = st["visits"].get("done", 0)
    n["hours"] = (q("SELECT SUM(seconds) FROM visits WHERE status='done'") or 0) / 3600
    n["fields"] = sum(st["fields"].values()) - st["fields"].get("pending", 0)
    n["frames"] = q("SELECT COALESCE(SUM(n_frames), 0) FROM visits WHERE status='done'")
    fr = sorted(r[0] for r in db.execute("SELECT n_frames FROM visits WHERE status='done' AND n_frames IS NOT NULL"))
    n["frames_median"] = fr[len(fr) // 2] if fr else None
    row = db.execute("SELECT value FROM meta WHERE key='settings'").fetchone()
    n["lat_max"] = (json.loads(row[0]).get("lat_max") if row else None) or 10.0
    n["limits"] = search_limits(db, json.loads(row[0]) if row else {})
    n["detections"] = sum(st["candidates"].values())
    n["by_status"] = collections.Counter()
    for k, v in st["candidates"].items():
        n["by_status"][k.split("/")[0]] += v
    n["review"] = st.get("review", {})
    n["reviewed"] = sum(v for k, v in n["review"].items() if k != "to review")
    n["known_conf"] = q("SELECT COUNT(*) FROM candidates WHERE status='known' AND verdict IN ('confirmed','likely')")
    n["known_wait"] = q("SELECT COUNT(*) FROM candidates WHERE status='known' AND verdict IS NULL")
    n["known_rej"] = q("SELECT COUNT(*) FROM candidates WHERE status='known' AND verdict='rejected'")
    n["new_conf"] = q("SELECT COUNT(*) FROM candidates WHERE COALESCE(status,'')!='known' AND verdict='confirmed'")
    n["new_likely"] = q("SELECT COUNT(*) FROM candidates WHERE COALESCE(status,'')!='known' AND verdict='likely'")
    n["new_rej"] = q("SELECT COUNT(*) FROM candidates WHERE COALESCE(status,'')!='known' AND verdict='rejected'")
    n["new_auto"] = q("SELECT COUNT(*) FROM candidates WHERE COALESCE(status,'')!='known' AND verdict='rejected' "
                      "AND note LIKE 'auto: P(real)%'")
    n["new_wait"] = q("SELECT COUNT(*) FROM candidates WHERE COALESCE(status,'')!='known' AND verdict IS NULL")
    new = [o for o in d["motion"]["objects"] if o["catalogue"] == "not catalogued"]
    n["new_objects"] = len(new)
    n["new_list"] = sorted(new, key=lambda o: -(o.get("sigma") or 0))
    n["odd"] = sum((o.get("sigma") or 0) > 5 for o in new)
    n["fast"] = sum((o.get("rate") or 0) > 1.0 for o in new)
    orb = d["orbits"]
    objs = orb.get("objects", [])
    n["orbits"] = {"n": len(objs), "neo": sum(bool(o.get("likely_neo")) or (o.get("p_neo") or 0) > 0.5 for o in objs),
                   "quality": collections.Counter(o.get("quality") for o in objs),
                   "cal": orb.get("quality", {}).get("catalogued", {})}
    pre = {}
    try:
        from neowise import precovery
        pre = precovery.load(out)
    except (OSError, ValueError):
        pass
    cand = [r for r in pre.values() if r.get("new") and r.get("earlier") and r.get("ident") != "inconsistent"]
    n["pre_list"] = sorted((r for r in cand if r.get("adds")), key=lambda r: r.get("mjd") or 0)
    n["pre"] = {"checked": len(pre), "candidates": len(cand), "adds": sum(bool(r.get("adds")) for r in cand),
                "reviewed": sum(r.get("verdict") in ("confirmed", "likely") for r in cand),
                "reportable": sum(precovery.reportable(r, ("confirmed", "likely")) for r in pre.values()) if pre else 0}
    n["wise"] = P.wise_share(db, P.discovery_cache(out))
    n["model"] = K.load_model(out)
    g = out / "game" / "game.sqlite"
    n["game"] = None
    if g.exists():
        gd = sqlite3.connect(f"file:{g}?mode=ro", uri=True)
        acc = {}
        for kind in ("known", "decoy"):
            right, of = gd.execute("SELECT COALESCE(SUM(correct),0), COUNT(*) FROM events WHERE test=1 AND kind=?",
                                   (kind,)).fetchone()
            acc[kind] = (right, of)
        n["game"] = acc
    return n


def conclusions(n: dict) -> list:
    """Remarks for the conclusions, from the same numbers as the results;
    a remark whose numbers aren't there yet is left out."""
    d, st = n["data"], n["status"]
    comp, sf = d["completeness"], d.get("single_frame") or {}
    pc = lambda x: f"{100 * x:.0f}%"  # noqa: E731
    R = []
    s = (f"Stacking reaches below the single-frame limit: the search finds {_pct(comp['found_bright'], comp['n_bright'])} "
         f"of the catalogued asteroids whose predicted stacked signal-to-noise exceeds {comp['snr_floor']:g}")
    if sf.get("n"):
        s += (f", and {100 * sf['under'] / sf['n']:.0f}% of the catalogued asteroids it found never reach "
              f"z = {sf['eye_z']:g} on any single frame, so no single-frame search could have found them")
    R.append(s + ". The archive holds more than its single-exposure catalogue.")
    pu = d.get("purity") or {}
    s = (f"{n['new_objects']:,} uncatalogued detections were judged real ({n['new_conf']:,} confirmed, "
         f"{n['new_likely']:,} likely)")
    if pu.get("n"):
        t = pu["fit"]["total"]
        s += (f"; the blind test cards put about {pc(t[1][0])} of the confirmed and {pc(t[1][1])} of the likely as "
              "real, so the confirmed are a clean sample and the likely a good one")
    a = (pu.get("again") or {}).get("confirmed")
    if a and a.get("expected_if_real", 0) >= 3:
        s += (f", and the confirmed ones found again a day or more later ({a['found_again']} against "
              f"{a['expected_if_real']:.0f} expected) agree with that")
    R.append(s + ".")
    R.append(f"Most are faint main-belt asteroids, but {n['odd']:,} move unlike the main belt and "
             f"{n['orbits']['neo']:,} of the {n['orbits']['n']:,} fitted orbits give P(NEO) > 0.5. With one ~1-day "
             "visit each, these are candidates, not discoveries: they need linking across visits or follow-up "
             "before they can be designated.")
    if n["game"]:
        (kr, ko), (dr, do) = n["game"]["known"], n["game"]["decoy"]
        s = (f"A blind review with hidden catalogued asteroids and decoys measures its own accuracy: {_pct(kr, ko)} "
             f"of the catalogued kept, {_pct(dr, do)} of the decoys discarded")
        if pu.get("n"):
            pi = pu["frames"]["pi"][1]
            s += (f". The number of frames a track is seen on says more than its score: "
                  f"{pc(min(pi[:3]))}–{pc(max(pi[:3]))} of the uncatalogued on 3–5 frames are real before review, "
                  f"{pc(float(sum(pi[6:]) / len(pi[6:])))} on 9 or more, so a verdict on few frames is the weak point")
        R.append(s + ".")
    p = n["pre"]
    if p["candidates"]:
        R.append(f"{p['candidates']:,} detections of catalogued asteroids precede the Minor Planet Center's first "
                 f"observation of them, {p['adds']:,} where the position should improve the orbit; {p['reportable']:,} "
                 "are reportable now [state what was submitted].")
    dm, sz = d.get("diameters") or {}, d.get("sizes") or {}
    if dm.get("objects") and dm.get("ratio"):
        s = (f"The W3 flux gives diameters for {dm['objects']:,} catalogued asteroids, within "
             f"{100 * abs(1 - dm['ratio']):.0f}% of NEOWISE's in the median")
        if sz.get("w3_offset") is not None:
            s += (f", once the {sz['w3_offset']:.2f} mag offset of this search's W3 magnitudes from WISE's catalogue "
                  "is taken out [its cause to be found]")
        R.append(s + "; many have no NEOWISE diameter, since stacking measures them where single frames could not.")
    if st.get("remaining_visits"):
        R.append(f"The search is not finished: ~{st['remaining_visits']:,} visits near the ecliptic remain "
                 f"(~{st.get('projected_active_hours', 0):,} h at the present rate), and the rest of the sky beyond it.")
    R.append("The pipeline and its results [code repository and data archive, with DOIs] are public, and the method "
             "applies to the post-cryogenic NEOWISE W1/W2 years and to other archival surveys.")
    return R


def outline(n: dict, journal: str, title: str) -> str:
    J = JOURNALS[journal]
    d, st = n["data"], n["status"]
    lim = n["limits"]
    comp, ast, disc, br = d["completeness"], d["astrometry"]["stats"], d["discovery"], d["brightness"]
    A = ASTROMETRY_CHECK
    rv = n["review"]
    L = []
    w = L.append
    w(f"# {title}")
    w("")
    w(f"*Outline for {J['name']}. Numbers from the campaign as of {date.today():%d %B %Y}"
      f" ({n['visits']:,} visits searched); regenerate with `scripts/paper_outline.py`.*")
    w("")
    w("## Journal notes")
    w("")
    for x in J["notes"]:
        w(f"- {x}")
    if J["keywords"]:
        w(f"- Suggested keywords: {'; '.join(J['keywords'])}.")
    w("")
    w("## Authors and affiliations")
    w("")
    affs = list(dict.fromkeys(a["affil"] for a in AUTHORS))
    for a in AUTHORS:
        w(f"- {a['name']} ({affs.index(a['affil']) + 1})"
          + (f", {a['email']} (corresponding author)" if a is AUTHORS[0] and a.get("email") else ""))
    for k, f in enumerate(affs, 1):
        w(f"- {k}: {f}")
    w("- [Further authors to be added]")
    w("")
    w("## Abstract (draft, ~200 words)")
    w("")
    w(f"We searched {n['visits']:,} visits of the 2010 cryogenic WISE survey's single-exposure W3 (12 µm) and "
      f"W4 (22 µm) images ({n['frames']:,} W3 frames) for moving objects with a "
      f"GPU matched-filter shift-and-stack that tests every motion up to {_rate(lim['stack'])} across each "
      f"visit's ~1-day sequence, and links single-frame peaks for faster motions up to {_rate(lim['link'])}. The search recovers {_pct(comp['found_bright'], comp['n_bright'])} of the catalogued asteroids "
      f"crossing the searched fields whose predicted stacked signal-to-noise exceeds {comp['snr_floor']:g}. "
      f"Every detection ({n['detections']:,} so far) is matched to the catalogue (SkyBoT, shifted to the "
      f"spacecraft); the uncatalogued ones, mixed with a random sample of catalogued ones and with decoy tracks, "
      f"are reviewed by eye, blind to the match, which measures the reviewer's accuracy. "
      f"{n['new_objects']} confirmed or likely detections have no catalogued counterpart; {n['odd']} of them move "
      f"unlike main-belt asteroids. {n['pre']['candidates']} detections of catalogued asteroids precede the "
      f"earliest observation the Minor Planet Center holds for them, {n['pre']['adds']} of them where JPL's 2010 "
      f"prediction is uncertain enough for the position to improve the orbit. Positions agree with JPL Horizons "
      f"to ~{A['tracklet_rms']}\" per tracklet. [One-sentence conclusion.]")
    w("")
    w("## 1 Introduction")
    w("")
    w("- Archival survey images still hold asteroid detections never reported: objects too faint for the "
      "survey's own single-frame pipeline, and known asteroids observed before their discovery (precoveries), "
      "which lengthen arcs and improve orbits.")
    w("- WISE (Wright et al. 2010) and NEOWISE (Mainzer et al. 2011): the 2010 cryogenic survey in all four "
      "bands; W3/W4 see asteroids by their own thermal emission, nearly independent of albedo.")
    w("- Shift-and-stack / synthetic or digital tracking (Shao et al. 2014; Heinze et al. 2015): summing frames "
      "along trial motions reaches below the single-frame limit; cost grows with the motion range searched, "
      "which GPUs now make affordable.")
    w("- Earlier work: reprocessing WISE imagery with a matched-filter moving-object pipeline (Mazur et al. 2018); "
      "what this search adds to it (bands, motion range, the full cryogenic archive, blind review, orbits, "
      "precoveries).")
    w("- This paper: a full pipeline from archive to reviewed detections, orbits and MPC-ready astrometry; the "
      "blind review and its measured accuracy; first results.")
    w("")
    w("## 2 Data")
    w("")
    w("- WISE L1b single exposures (Cutri et al. 2012), W3 and W4, cryogenic mission (Jan-Aug 2010), from the "
      "NASA/IPAC Infrared Science Archive; frames with their uncertainty and mask images.")
    b = st.get("bands") or {}
    if b:
        nv, wv = b["near"]["visits_done"], b["wide"]["visits_done"]
        w(f"- Fields: a grid along the ecliptic (within {n['lat_max']:g}° of it) and, sharing the search time, "
          f"the rest of the sky; {nv:,} visits searched within {n['lat_max']:g}° of the ecliptic and {wv:,} beyond "
          f"({_pct(wv, nv + wv)}; the search time is now shared in proportion to the fields, "
          f"{100 * b.get('target_share', 0):.0f}% beyond) [state the history: 25% beyond until 9 Dec 2026]; "
          f"{n['fields']:,} fields, {st.get('visits_per_field', 0):.2f} visits per field on average (figure: skymap).")
    w(f"- A visit: the frames covering a field over ~1 day ({n['frames_median']} W3 frames median, "
      f"{n['frames']:,} in all); "
      f"{n['visits']:,} searched, {st.get('remaining_visits', 0):,} left near the ecliptic.")
    w("- From the archive to reviewed detections, orbits and MPC-ready astrometry (figure: pipeline).")
    w("")
    w("## 3 Method")
    w("")
    w("### 3.1 Joint W3+W4 matched filter")
    w("- Noise-whitened frames, PSF matched filter, stars removed by the other frames' median; W3 and W4 combined "
      "with their noise weights.")
    w(f"- Shift-and-stack over a grid of motions up to {_rate(lim['stack'])} on the GPU (CuPy); seeds refined on "
      "CPU cores; detections de-duplicated.")
    w(f"- Faster motions, up to {_rate(lim['link'])}: peaks of at least {lim['peak']:g}σ on single frames, linked "
      f"when on {lim['min_det']} or more frames. These need an object visible on single frames; "
      f"{lim['fast']:,} of the {lim['n']:,} detections ({_pct(lim['fast'], lim['n'])}) move faster than "
      f"{_rate(lim['stack'])}, the fastest at {lim['fastest']:.1f} deg/day.")
    w("- W4 confirmation gate: the track's W4 score alone; detections without W4 coverage flagged.")
    w("")
    for t in RP.TRACK_SCORE:
        w(t)
        w("")
    w("### 3.2 Catalogue match")
    w("- SkyBoT (Berthier et al. 2006) cone searches, positions shifted from geocentre to the spacecraft; match "
      "radius, \"near-known\" class for detections close to a catalogued object's prediction.")
    w("### 3.3 Blind visual review")
    w("- Every detection reviewed as a cutout sheet: frames, difference images, a PSF-smoothed weighted stack, and "
      "even/odd half-stacks (a real mover appears in both).")
    w("- W4 as a last check: the same three stacks from the W4 exposures of the frames used (a separate "
      "detector, so a W3 artefact doesn't show there; twice the PSF, so a faint mover may not either), on a "
      "second sheet the reviewer sees only after the blind W3 verdict, to settle likely against confirmed.")
    w("- The catalogue match is hidden until the verdict; the queue holds every uncatalogued detection with ~5 "
      "randomly chosen catalogued ones per uncatalogued one, and decoys (catalogued tracks with reversed motion) "
      "as negative controls.")
    w("- Examples: a bright, a faint and a noisy confirmed detection of catalogued asteroids, and a faint "
      "uncatalogued one (figure: examples).")
    w("### 3.4 Ranking: P(real)")
    m = n.get("model")
    if m:
        for t in K.describe(m, n["db"]):
            w("")
            w(t)
        w("")
        w("The coefficients are in (table: rank). Panel (d) of the example sheets is a faint uncatalogued detection "
          "the ranking puts high (figure: examples).")
    else:
        w("- [No ranking model yet: run `neowise rank OUT`.]")
    w("")
    w("### 3.5 Astrometry and orbits")
    w("- Positions: the track's per-frame positions and PSF-fit positions; uncertainties calibrated against "
      f"Horizons (σ = hypot({A['sigma_scale']} σ_fit, {A['sigma_floor']}\")).")
    co = d["astrometry"].get("centroid_offset_px") or [0, 0]
    w(f"- Centroid convention: a Gaussian fit to the asymmetric W3 PSF sits ({co[0]:+.3f}, {co[1]:+.3f}) native px "
      "from the WISE single-exposure catalogue's PSF-fit positions (the convention the frame WCS is calibrated in), "
      "measured on 2041 isolated field stars in 40 visits and the same in every scan orientation, across the "
      "detector and at every S/N to ~0.01 px. Fixed in the detector's frame, it showed on the sky as two offsets "
      "of opposite sign, one per scan direction; it is subtracted in each frame's detector coordinates (the "
      "detections found before the correction: in the astrometry here, from each frame's orientation).")
    w("- Orbits from ~1-day arcs by systematic ranging with a population prior and the thermal flux as a "
      "distance constraint; P(NEO).")
    if (d.get("neo_methods") or {}).get("catalogued"):
        w("- A second, independent NEO score: digest2 (Keys et al. 2019), the MPC's short-arc classifier, run with "
          "its official engine on two of each tracklet's positions against the Pan-STARRS synthetic population "
          "(Grav et al. 2011). digest2 takes H from a visible magnitude; here H comes from the W3 flux (the NEATM "
          "diameter at each trial orbit's distances, at albedos 0.06, 0.14 and 0.30), and, for comparison, from "
          "SkyBoT's predicted V for catalogued asteroids, as the MPC runs it.")
    w("### 3.6 Linking detections months apart")
    lk = d.get("links") or {}
    if lk.get("val"):
        from neowise import link as LK
        cal = lk["val"]["brightness_cal"]
        w("- A detection is a one-day arc; WISE sees a main-belt asteroid again five to seven months later, when it "
          "next comes to ~90° from the Sun, and nothing on a straight line carries that far. Each tracklet (a "
          "detection, its repeats merged) has a cloud of possible orbits on a grid in distance and radial speed "
          f"({LK.GRID[0]} × {LK.GRID[1]}, {LK.RHO[0]:g}–{LK.RHO[1]:g} AU), carried by an exact two-body step "
          f"(universal variables) to every tracklet {LK.MIN_DT:g}–{LK.MAX_DT:g} days later. The later tracklet must "
          "fall inside the region of the sky the cloud covers and move at the rate the cloud predicts there "
          f"(within {LK.RATE_TOL:g}″/day, interpolated in the grid's triangles).")
        w("- A candidate pair gets one orbit through all its positions (least squares, two-body with light time); "
          "the planets, Jupiter above all, move a main-belt asteroid by tens of arcsec over months, so each later "
          f"tracklet has a free offset with a Gaussian prior of {LK.PERTURB_ARCSEC:g}″ per 100 days. Linked: "
          f"χ²/dof ≤ {LK.CHI2_MAX:g} and the brightness test.")
        w("- The brightness test. On the fitted orbit each tracklet has a distance from the Sun and from WISE and a "
          "phase angle; the NEATM diameter from its W3 flux must be the same at both epochs (σ = "
          f"{cal['size_sig']:.2f} in ln D per tracklet, from rotation and beaming), and where W4 is measured "
          f"(SNR ≥ {LK.COLOUR_SNR:g}) the W3/W4 colour must match NEATM's at that distance from the Sun (offset "
          f"{cal['colour_off']:+.2f}, σ = {cal['colour_sig']:.2f} in ln(F3/F4), which includes thermal inertia); "
          f"a pair fails beyond {LK.BRIGHT_Z:g}σ in either. The colour is tested only for tracklets at least "
          f"{LK.COLOUR_MIN_GAP:g} days apart: over a few days two one-day arcs fix the distance from the Sun too "
          "loosely for it to test the link"
          + (f", and in the validation it would have rejected {cu['true_fail']} of {cu['true']} true pairs that close "
             f"while {cu['false']} false ones fitted at all" if (cu := lk["val"].get("colour_untested")) else "")
          + ". The widths come from the true pairs of the validation.")
        w(f"- Faint detections with fewer than {LK.MIN_OBS} frames measured by a PSF fit use the stacked track's "
          f"position in each frame the search used (σ = {LK.TRACK_SIG:g}″; the track and the PSF fits agree to "
          "~1″ at the faint end).")
        w("- Validation: the same search on catalogued asteroids as if they were not, those seen months apart "
          "mixed with twice as many seen once, as distractors; the false links per pair tried, by gap, scale to the "
          "search on the uncatalogued detections (figure: links).")
    else:
        w("- [Not run yet: `neowise link OUT --validate`, then `neowise link OUT`.]")
    w("### 3.7 Precoveries")
    w("- For catalogued detections: earliest MPC observation, existing WISE (C51) observations of the same "
      "exposures, Horizons' predicted position and uncertainty at each frame; a precovery \"adds\" when the 2010 "
      "prediction's 3σ exceeds ~1.5\".")
    cp = d.get("compute") or {}
    if cp.get("visits"):
        w("### 3.8 Computing")
        w(f"- {P.compute_text(cp)}")
    w("")
    w("## 4 Results")
    w("")
    w(f"- Searched {n['visits']:,} visits on {n['fields']:,} fields in {n['hours']:,.0f} worker-hours (Section 3.8).")
    w(f"- Completeness: {comp['found']:,} of {comp['n']:,} catalogued asteroids crossing the fields found "
      f"({_pct(comp['found'], comp['n'])}); {comp['found_bright']:,} of {comp['n_bright']:,} "
      f"({_pct(comp['found_bright'], comp['n_bright'])}) above a predicted stacked SNR of {comp['snr_floor']:g} "
      f"(figure: completeness).")
    vh = d.get("value_headlines") or {}
    if vh.get("recovery"):
        w(f"- By brightness and size: {vh['recovery']} (figure: recovery)")
    if vh.get("stacking"):
        w(f"- Stacking against single frames: {vh['stacking']} (figure: stacking)")
    if vh.get("wise_catalog"):
        w(f"- Against WISE's own single-exposure catalogue: {vh['wise_catalog']} (figure: wise catalogue)")
    w(f"- Detections: {n['detections']:,}; catalogued {n['by_status']['known']:,} "
      f"({_pct(n['by_status']['known'], n['detections'])}), near a catalogued one {n['by_status']['near-known']:,}, "
      f"not catalogued {n['by_status']['suspect']:,}." + (f" {vh['funnel']} (figure: funnel)" if vh.get("funnel") else ""))
    w(f"- Review: {n['reviewed']:,} reviewed ({rv.get('confirmed', 0):,} confirmed, {rv.get('likely', 0):,} likely, "
      f"{rv.get('rejected', 0):,} discarded), {rv.get('to review', 0):,} waiting.")
    w(f"  - Catalogued: {n['known_conf']:,} kept, {n['known_rej']:,} discarded, {n['known_wait']:,} not reviewed"
      + (" (in the figures too: the catalogue match says they're real)." if n["mode"] == P.CATALOGUED else "."))
    w(f"  - Not catalogued: {n['new_conf']} confirmed, {n['new_likely']} likely, {n['new_rej']} discarded"
      + (f" ({n['new_auto']} of them without review, for P(real) < 0.5)" if n["new_auto"] else "")
      + f", {n['new_wait']} waiting.")
    if n["game"]:
        (kr, ko), (dr, do) = n["game"]["known"], n["game"]["decoy"]
        w(f"- Reviewer accuracy (blind tests): catalogued asteroids kept {kr:,}/{ko:,} ({_pct(kr, ko)}); decoys "
          f"discarded {dr}/{do} ({_pct(dr, do)}). Decoys are cleaner than real artefacts, so the latter is an "
          "upper bound." + (" By score: (figure: review)." if vh.get("review") else ""))
    if vh.get("purity"):
        w(f"- How many of the uncatalogued are real: {vh['purity']} (figure: purity)")
    w(f"- Uncatalogued objects: {n['new_objects']} (repeats merged); {n['odd']} more than 5σ from the main belt's "
      f"motion, {n['fast']} faster than 1 deg/day (figures: motion, gallery). Orbits: {n['orbits']['n']} fitted, "
      f"{n['orbits']['neo']} with P(NEO) > 0.5 [state the prior's effect]; where they were (figure: solar system).")
    cal = n["orbits"]["cal"]
    if cal:
        w(f"- Orbit method on catalogued asteroids: {cal.get('n', 0):,} fits, median reduced χ² "
          f"{cal.get('red_chi2_median', 0):.2f}, {cal.get('good', 0):,} good / {cal.get('fair', 0):,} fair / "
          f"{cal.get('poor', 0)} poor (figure: orbits).")
    w(f"- Precoveries: {n['pre']['candidates']} detections before the MPC's first observation of the object "
      f"({n['pre']['adds']} improving the orbit); {n['pre']['reviewed']} reviewed real, "
      f"{n['pre']['reportable']} reportable now." + (f" {vh['orbit_gain']} (figure: orbit gain)" if vh.get("orbit_gain") else ""))
    w(f"- Before discovery: {disc['before']:,} of {disc['n']:,} catalogued asteroids found ({_pct(disc['before'], disc['n'])}) "
      f"were imaged by WISE before their discovery; {n['wise']['wise']} of the {n['wise']['of']:,} numbered ones "
      f"({_pct(n['wise']['wise'], n['wise']['of'])}) were discovered by WISE itself (figure: before discovery).")
    w(f"- Astrometry (centroid offset corrected): against the catalogue, median offsets {ast['median_dra']:.2f}\" / {ast['median_ddec']:.2f}\" "
      f"(RA / Dec), rms {ast['rms_dra']:.2f}\" / {ast['rms_ddec']:.2f}\" over {ast['n_obs']:,} frames (pixel "
      f"{d['astrometry']['pixel']}\"). Horizons check ({A['date']}, {A['objects']} numbered asteroids, "
      f"{A['frames']:,} frames, before the centroid correction): no along-track (timing) bias ({A['bias_along']:+.2f}\"), a northward Dec offset "
      f"of +{A['dec_offset_track']}\" in both track and PSF-fit positions; tracklet means good to "
      f"~{A['tracklet_rms']}\" per axis (figure: astrometry).")
    if vh.get("sizes"):
        w(f"- Sizes: {vh['sizes']} (figure: sizes)")
    vm = d.get("vmag") or {}
    if vm.get("n"):
        w(f"- Visible magnitudes: SkyBoT's predicted V of the {vm['n']:,} catalogued asteroids "
          f"{'found (reviewed or not)' if n['mode'] == P.CATALOGUED else 'confirmed or likely'}, at "
          f"the time of the images: median V {vm['median']:.1f}, 90% between {vm['p5']:.1f} and {vm['p95']:.1f}, the "
          f"faintest {vm['faintest']:.1f}; median V - W3 {vm['v_minus_w3']:.1f}. A dark asteroid is faint in V but bright "
          "in W3, so the search reaches deep in V (figure: vmag).")
    sf = d.get("single_frame") or {}
    if sf.get("n"):
        w(f"- Seen only by stacking: {P.single_frame_text(sf)} (figure: single frame)")
    cm = d.get("comets") or {}
    if cm.get("crossings"):
        w(f"- Comets: {P.comets_text(cm)} (table: comets)")
    va = d.get("variable") or {}
    if va.get("measured"):
        w(f"- Unusual brightness changes: {VA.text(va)}" + (" (figure: variable) (table: variable)" if va["flagged"]
                                                            else " (figure: variable)"))
        if (va.get("by_size") or {}).get("bins"):
            w(f"- Brightness range against size: {VA.size_text(va['by_size'])} (figure: variable size)")
        if va.get("epochs"):
            w(f"- Other WISE visits of the flagged asteroids: {VA.epochs_line(va['epochs'])} (figure: variable epochs)")
    dm = d.get("diameters") or {}
    if dm.get("objects"):
        from neowise import diameters as DM
        w(f"- Diameters and albedos: {DM.text(dm)} (figures: diameters, diameters checks)")
    ti = d.get("inertia") or {}
    if ti.get("by_size"):
        from neowise import inertia as IN
        w(f"- Thermal inertia, a pilot: {IN.text(ti)} (figure: inertia)")
    lk = d.get("links") or {}
    if lk.get("val"):
        from neowise import link as LK
        w(f"- Linking detections months apart: {LK.text(lk)} (figure: links)"
          + (" (table: links)" if (lk.get("run") or {}).get("objects") else ""))
    nm = d.get("neo_methods") or {}
    if nm.get("catalogued"):
        from neowise import digest2 as D2
        w(f"- NEOs, two methods: {D2.compare_text(nm)} (figure: neo methods) (tables: neo, neolist)")
    w(f"- Brightness: median W3 magnitude {br['median_catalogued']:.2f} catalogued, "
      f"{br['median_new']:.2f} not catalogued (figure: brightness)." if br.get("median_new") else
      f"- Brightness: median W3 magnitude {br.get('median_catalogued') or 0:.2f} catalogued.")
    w("")
    w("## 5 Discussion")
    w("")
    w("- Why the uncatalogued fraction is small and what the faint ones are (brightness, motion, orbit classes).")
    w("- False positives: the discard rate by score (figure: scores); the half-stack check; the remaining risk "
      "near the score floor.")
    w("- The offset found against Horizons: most of it is the W3 centroid convention (Section 3.5), measured "
      "on field stars and now corrected; about 0.2\" in the detector's y remains for asteroids alone (the frame "
      "resampling of the track fit, or the ephemerides). Positions already stored, and an MPC export from them, "
      "are not yet corrected.")
    if cm.get("missed"):
        w("- Comets: the extended-source cut that removes galaxies and blended stars also removes active comets; a "
          "search for them would stack with a wider profile and skip that cut.")
    if va.get("flagged"):
        w("- Large brightness changes within a visit: the geometry changes by hundredths of a magnitude in a day, so "
          "a range of a magnitude or more is the asteroid's own: a large rotational amplitude (an elongated, "
          "bilobed or binary body; the rotation slow enough to show within the visit), tumbling, or activity. "
          "Amplitudes above about 1.2 mag are rare in the optical, so the largest here are worth follow-up "
          "(rotation periods, other epochs); a diameter fitted to the mean flux of such a body is less certain "
          "than quoted." + (" At other epochs, from WISE's own catalogue: " + VA.epochs_discussion(va["epochs"])
                           if va.get("epochs") else ""))
    w("- Limits: one ~1-day visit per object (short arcs, orbits poorly constrained), the review's human "
      "throughput, archive availability.")
    sz = d.get("sizes") or {}
    if sz.get("w3_offset") is not None:
        w(f"- Photometry: this search's W3 magnitudes read {sz['w3_offset']:.2f} mag fainter than WISE's catalogue for "
          f"the same {sz['n_offset']} asteroids on the same frames [find the cause before quoting magnitudes].")
    if vh.get("yield"):
        w(f"- The whole 2010 sky: {vh['yield']} [the projection assumes the unsearched fields yield like the searched "
          f"ones at the same ecliptic latitude; off the ecliptic the uncatalogued are scaled from the catalogued, as "
          f"the excess judged real there points to false positives: worth a closer look at those] (figure: yield)")
    w("- What the remaining campaign adds: ~"
      f"{st.get('remaining_visits', 0):,} visits ({st.get('projected_active_hours', 0):,} h at the present rate).")
    w("")
    w("## 6 Conclusions")
    w("")
    for x in conclusions(n):
        w(f"- {x}")
    w("")
    w("## Figures (from `neowise plots OUT` / the PDF report)")
    w("")
    for name, cap in ([("completeness", "Recovery of catalogued asteroids against predicted stacked SNR"),
                      ("motion", "Ecliptic motion of confirmed detections, uncatalogued highlighted"),
                      ("gallery", "Cutout sheets of the uncatalogued detections (a selection)"),
                      ("orbits", "Ranging orbits of uncatalogued detections; the method on catalogued ones"),
                      ("astrometry", "Offsets from the catalogue, per detection and per frame"),
                      ("discovery", "WISE image date against discovery date"),
                      ("scores", "Verdicts against track score"),
                      ("solar_system", "Confirmed detections in the Solar System, by orbit group"),
                      ("skymap", "Sky positions of the confirmed detections and the fields searched"),
                      ("vmag", "Predicted V magnitudes of the catalogued detections, and V against W3"),
                      ("single_frame", "Best single-frame z of the catalogued detections; the share seen only by "
                                       "stacking per V"),
                      ("examples", "Cutout sheets: bright, faint, noisy, and uncatalogued with high P(real)")]
                      + [(k, V.TITLES[k]) for k in V.NAMES]):
        w(f"- **{name}**: {cap}.")
    w("- A pipeline diagram (archive → matched filter → catalogue match → blind review → astrometry/orbits → MPC).")
    w("- Example cutout sheets: bright, faint and noisy confirmed catalogued detections, and a faint uncatalogued "
      "one with high P(real), with their half-stacks.")
    w("")
    w("## Tables")
    w("")
    w("- Search parameters (bands, motion grid, thresholds, PSF, rate limit).")
    w("- The ranking model's coefficients.")
    w("- The uncatalogued detections: id, time, RA, Dec, W3, rate, PA, arc, score, verdict, orbit class.")
    w("- Precoveries that improve orbits: designation, image date, years before first MPC observation, "
      "Horizons 3σ.")
    w("- Astrometry check summary (Horizons).")
    w("- Comets on the searched frames: found, and bright but missed.")
    w("- Detections with large brightness changes within the visit: range, significance, W4, WISE's catalogue.")
    w("")
    w("## Before submission")
    w("")
    w("- Decide on the MPC submission of the uncatalogued tracklets and the precoveries (ADES files are made "
      "locally by the review page's export; nothing has been submitted). Report MPC designations in the paper.")
    w("- Run the Gaia DR3 WCS check of the Dec offset.")
    w("- Injection-recovery on real frames (`neowise inject`) for a completeness curve independent of the "
      "catalogue.")
    w("- Finish or freeze the campaign; regenerate this outline and every figure from the same snapshot.")
    w("- Code and data availability (repository, version, archived snapshot).")
    w("")
    w("## Acknowledgements (required wording to check)")
    w("")
    w("- WISE: \"This publication makes use of data products from the Wide-field Infrared Survey Explorer, which "
      "is a joint project of the University of California, Los Angeles, and the Jet Propulsion "
      "Laboratory/California Institute of Technology, funded by the National Aeronautics and Space "
      "Administration.\"")
    w("- IRSA: \"This research has made use of the NASA/IPAC Infrared Science Archive, which is funded by the "
      "National Aeronautics and Space Administration and operated by the California Institute of Technology.\"")
    w("- SkyBoT (IMCCE), JPL Horizons and the Small-Body Database, the Minor Planet Center.")
    w("- A statement on the use of AI tools (what was done with them, and that the results were checked), as "
      "the journal's policy asks.")
    w("")
    w("## References (starting list; verify on ADS)")
    w("")
    for _, _, r in REFERENCES:
        w(f"- {r}")
    w("")
    return "\n".join(L)


# ------------------------------------------------------------------ LaTeX

FIGURES = [  # (name, label, caption); rendered by ``plots.render`` unless noted
    ("pipeline", "fig:pipeline", "The pipeline, from the archive to reviewed detections, orbits and MPC-ready "
                                 "astrometry."),
    ("completeness", "fig:completeness", "Recovery of the catalogued asteroids crossing the searched fields against "
                                         "their predicted stacked signal-to-noise ratio."),
    ("examples", "fig:examples", "Cutout sheets as the reviewers see them: (a)-(c) three confirmed detections of "
                                 "catalogued asteroids, (d) a faint uncatalogued detection the ranking puts high. In each, "
                                 "every frame (upper) and its difference from the other frames' median (lower), with "
                                 "the frame's signal-to-noise z; the PSF-smoothed weighted stack (green) and the even "
                                 "and odd half-stacks (blue); an orange frame was left out of the stack. The header "
                                 "gives the track score, frames used, rate, position angle and W3 magnitude."),
    ("motion", "fig:motion", "Ecliptic motion of the confirmed and likely detections; uncatalogued ones as points over "
                             "the catalogued ones' density; the most unusual numbered."),
    ("orbits", "fig:orbits", "Ranging orbits of the uncatalogued detections (likely NEOs in purple), and the same method on catalogued "
                             "asteroids against their catalogued orbits. Inclination runs 0-180 deg: prograde "
                             "below 90 deg (dashed), retrograde above."),
    ("astrometry", "fig:astrometry", "Offsets of the catalogued detections from the catalogue, per detection and "
                                     "per frame, with the W3 centroid offset corrected."),
    ("discovery", "fig:discovery", "Discovery date minus the date of the WISE image each catalogued asteroid was "
                                   "found on; right of zero, WISE saw it before its discovery."),
    ("scores", "fig:scores", "Verdicts against track score, and the fraction of reviewed detections judged real."),
    ("brightness", "fig:brightness", "W3 magnitudes of the confirmed and likely detections: the catalogued as a "
                                     "histogram, the uncatalogued as an outline over the same bins (log scale)."),
    ("vmag", "fig:vmag", "Visible (V) magnitudes of the confirmed and likely catalogued asteroids at the time of the "
                         "images, as SkyBoT predicts them from their orbits and absolute magnitudes (not measured here; "
                         "good to about 0.3-0.5 mag). Left: the number at each V (0.5 mag bins); right: V against the W3 "
                         "magnitude measured, with the median V and its 16 and 84 percentiles per W3 bin. The spread "
                         "across is albedo and distance."),
    ("single_frame", "fig:single_frame", "The confirmed and likely catalogued asteroids by their signal-to-noise z "
                                         "in their best single frame (the matched filter's, along the track found). "
                                         "Left: the number at each z; shaded, below 5 on every frame: not visible on any "
                                         "one image, found only by stacking; dotted: z = 7, nearer what the eye needs "
                                         "among stars and noise. Right: the share found only by stacking, per 0.5 mag "
                                         "of predicted V."),
    ("solar_system", "fig:solar_system", "The confirmed asteroids where they were, seen from ecliptic north, by "
                                         "orbit group."),
    ("skymap", "fig:skymap", "Sky positions of the confirmed and likely detections over the fields searched."),
    ("neo_methods", "fig:neo_methods", "Two NEO scores from a ~1-day arc: the orbit fit's P(NEO) and digest2. "
                                       "Left: on the confirmed catalogued detections with both scores, the share of "
                                       "the near-Earth asteroids flagged against the share of the other asteroids "
                                       "(weighted: the main belt was scored as a sample), at every threshold; marked, "
                                       "D2 = 65 (the MPC's) and P(NEO) = 0.1 and 0.5. Right: both scores of each "
                                       "uncatalogued detection confirmed or judged likely, over the catalogued ones; "
                                       "dashed, D2 = 65 and P(NEO) = 0.5."),
    ("variable", "fig:variable", "Brightness change within a visit. Left: the trimmed W3 range (second-brightest "
                                 "over second-faintest frame with SNR of at least 5) of every detection with at least "
                                 "four such frames, log scale; dashed, the threshold for a flag. Right: the light "
                                 "curves of the largest ranges, one per object: this search's forced W3 photometry "
                                 "along the track (filled), W4 (squares) and WISE's single-exposure catalogue on the "
                                 "same frames (crosses), each relative to its median; brighter up."),
    ("variable_size", "fig:variable_size", "The trimmed W3 range of the catalogued detections against their "
                                           "diameter, the noise's expected range removed in quadrature. Left: "
                                           "median and middle half per bin; middle: the share changing by more "
                                           "than 0.3 and 0.5 mag; right: the median in the inner, middle and outer "
                                           "main belt (split at the Kirkwood gaps), so at a fixed distance from "
                                           "the Sun."),
    ("variable_epochs", "fig:variable_epochs", "The flagged asteroids whose large range comes back at another WISE "
                                               "visit: each visit's light curve from WISE's single-exposure catalogue "
                                               "along the track seen from WISE, relative to the visit's median, "
                                               "brighter up (W3 in 2010; W2, or W1, after, when only those were "
                                               "taken). In colour the visits with a trimmed range of 1 mag or more, "
                                               "grey the others."),
    ("diameters", "fig:diameters", "Diameters and albedos of the catalogued asteroids. Left: this search's diameter "
                                   "over NEOWISE's for the same asteroid within 3 days, median per bin of NEOWISE's "
                                   "diameter, where NEOWISE fitted the beaming parameter and where it fixed it at 1. "
                                   "Middle and right: the diameters and visible albedos (H from the catalogue) of the "
                                   "asteroids NEOWISE also measured and of those it has no diameter for."),
    ("diameters_checks", "fig:diameters_checks", "Left: this search's diameter over NEOWISE's (same epoch) against "
                                                 "the share of the visit's frames WISE's catalogue detected the "
                                                 "asteroid on: flat, so NEOWISE's frame selection isn't the gap. "
                                                 "Right: on how many frames of the visit WISE's catalogue measured "
                                                 "the asteroids NEOWISE has a diameter for and those it hasn't; its "
                                                 "moving-object pipeline needed 5 to link them."),
    ("inertia", "fig:inertia", "Thermal inertia, a pilot: the same asteroid seen east and west of the Sun in one "
                               "apparition, the difference in ln(F3/F4), each relative to NEATM at its geometry. "
                               "Left: the mean by diameter (null for spins of both senses). Middle: its spread "
                               "(robust) against the photometric noise. Right: the asteroids larger than 6 km, "
                               "against the same pairs with photometric noise only."),
    ("links", "fig:links", "Linking tracklets months apart, validated on catalogued asteroids treated as unknown. "
                           "Left: χ²/dof of one orbit fitted to two tracklets, for the pairs of one asteroid (true) "
                           "and of two (false) that pass the candidate stage; dashed, the threshold. Middle: of the "
                           "pairs under it, the difference in the NEATM diameter from W3 between the two epochs, on "
                           "the fitted orbit; dashed, the 3σ limit. Right: false links per million pairs tried, by "
                           "the time between the tracklets, with the orbit fit alone and with the brightness test."),
] + [(k, f"fig:{k}", V.DESCRIPTIONS[k]) for k in V.NAMES]  # drawn at print size already (``value``)
FIG_ALIAS = {"gallery": "examples", "sheet": "examples", "before discovery": "discovery", "wise catalogue": "wise_catalog",
             "orbit gain": "orbit_gain", "solar system": "solar_system",
             "single frame": "single_frame", "neo methods": "neo_methods", "variable": "variable",
             "diameters": "diameters", "variable size": "variable_size", "variable epochs": "variable_epochs",
             "diameters checks": "diameters_checks", "inertia": "inertia", "links": "links"}
UNICODE = [("µ", r"\textmu{}"), ("σ", r"$\sigma$"), ("χ²", r"$\chi^2$"), ("°", r"$^\circ$"), ("″", r"\arcsec{}"),
           ("′", r"\arcmin{}"), ("→", r"$\rightarrow$"), ("±", r"$\pm$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("≈", r"$\approx$"), ("×", r"$\times$"),
           ("Δ", r"$\Delta$"), ("η", r"$\eta$"), ("α", r"$\alpha$"), ("−", r"$-$"), ("—", "---"), ("–", "--"), ("²", r"$^2$"), ("~", r"$\sim$")]


def _tex_unicode(t: str) -> str:
    """µ, σ, ° and the like as LaTeX (``UNICODE``)."""
    for a, b in UNICODE:
        t = t.replace(a, b)
    return t


def tex_escape(t: str) -> str:
    t = t.replace("\\", r"\textbackslash{}")
    for c in "&%$#_{}":
        t = t.replace(c, "\\" + c)
    t = t.replace("^", r"\^{}")
    return t


def tex_inline(t: str) -> str:
    """A line of the outline's Markdown as LaTeX: escaping, **bold**,
    *italic*, `code`, arcseconds (a digit then "), quotes, citations and
    figure references."""
    import re
    codes = []

    def keep(m):
        codes.append(r"\texttt{" + tex_escape(m.group(1)) + "}")
        return f"\x00{len(codes) - 1}\x00"
    t = re.sub(r"`([^`]+)`", keep, t)
    t = tex_escape(t)
    for a, b in UNICODE:
        t = t.replace(a, b)
    t = re.sub(r'(\d)"', r"\1\\arcsec{}", t)
    t = re.sub(r'"([^"]*)"', r"``\1''", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\\textbf{\1}", t)
    t = re.sub(r"\*([^*]+)\*", r"\\emph{\1}", t)
    for key, cite, _ in REFERENCES:
        t = t.replace(cite, r"\citealt{" + key + "}")

    def figs(m):
        names = [x.strip() for x in m.group(2).split(",")]
        refs = []
        for x in names:
            x = FIG_ALIAS.get(x, x)
            if any(f[0] == x for f in FIGURES):
                refs.append(r"Fig.~\ref{fig:" + x + "}")
        return "(" + ", ".join(refs) + ")" if refs else ""
    t = re.sub(r"\s?\((figures?): ([^)]*)\)", lambda m: (" " + figs(m)) if figs(m) else "", t)
    t = re.sub(r"\(table: (\w+)\)", r"Table~\\ref{tab:\1}", t)
    t = re.sub(r"\(tables: ([\w, ]+)\)", lambda m: "(Tables~" + " and~".join(
        r"\ref{tab:" + x.strip() + "}" for x in m.group(1).split(",")) + ")", t)
    return re.sub("\x00(\\d+)\x00", lambda m: codes[int(m.group(1))], t)


def _blocks(md: str) -> dict:
    """The outline's sections: {heading: [lines]}, in order."""
    out, cur = {}, None
    for line in md.splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return out


def _body(lines) -> str:
    """Markdown lines (paragraphs, ``- `` and ``  - `` lists, ``### `` headings) as LaTeX."""
    o, depth = [], 0

    def close(to):
        nonlocal depth
        while depth > to:
            o.append("  " * (depth - 1) + r"\end{itemize}")
            depth -= 1
    for line in lines:
        if not line.strip():
            close(0)
            o.append("")
            continue
        if line.startswith("### "):
            close(0)
            o.append(r"\subsection{" + tex_inline(_section_title(line[4:].strip())) + "}")
            continue
        lead = len(line) - len(line.lstrip(" "))
        if line.lstrip().startswith("- "):
            want = lead // 2 + 1
            while depth < want:
                o.append("  " * depth + r"\begin{itemize}")
                depth += 1
            close(want)
            o.append("  " * depth + r"\item {}" + tex_inline(line.lstrip()[2:]))
        else:
            close(0)
            o.append(tex_inline(line))
    close(0)
    return "\n".join(o).strip() + "\n"


def _section_title(h: str) -> str:
    import re
    return re.sub(r"^\d+(\.\d+)*\s+", "", h)


PIPELINE_TIKZ = r"""\begin{tikzpicture}[node distance=4mm, every node/.style={draw, rounded corners, align=center,
  font=\footnotesize, minimum height=8mm, text width=0.8\columnwidth}, >=stealth]
\node (a) {IRSA archive: WISE L1b W3 + W4 frames of a visit (\textasciitilde 1 day)};
\node (b) [below=of a] {Joint W3+W4 matched filter: GPU shift-and-stack to @STACK@ deg\,day$^{-1}$, linked single-frame peaks to @LINK@ deg\,day$^{-1}$; W4 gate};
\node (c) [below=of b] {Catalogue match (SkyBoT, shifted to the spacecraft)};
\node (d) [below=of c] {Blind visual review (uncatalogued + sample of catalogued, decoys)};
\node (e) [below=of d] {Astrometry, ranging orbits, precovery checks (MPC, JPL)};
\node (f) [below=of e] {ADES file for the Minor Planet Center};
\foreach \x/\y in {a/b, b/c, c/d, d/e, e/f} \draw[->] (\x) -- (\y);
\end{tikzpicture}
"""


PRINT_WIDTH_IN = 7.0  # a full page width (MNRAS \\textwidth 504 pt; the article's 16 cm)
PRINT_DPI = 300


class print_size:
    """Inside: every matplotlib figure is made ``width`` inches wide (its
    height in proportion) at ``PRINT_DPI``, and saved cropped to its
    contents. The plots are drawn for a screen, 11-15 inches wide with
    7-10 pt text; shrunk to a page that text would be ~4 pt. Made at the
    printed size, text keeps its point size and the layout (``tight_layout``)
    is worked out for that width."""

    def __init__(self, width: float = PRINT_WIDTH_IN):
        self.width = width

    def __enter__(self):
        import matplotlib.figure as mf
        self.init, self.save = mf.Figure.__init__, mf.Figure.savefig
        width, init, save = self.width, self.init, self.save

        def new_init(fig, *a, **k):
            if k.get("figsize"):
                w, h = k["figsize"]
                k["figsize"] = (width, h * width / w)
                k["dpi"] = PRINT_DPI
            init(fig, *a, **k)

        notes = self.notes = []
        self.native = False  # set: the figure is drawn at print size already, saved as it is

        def new_save(fig, *a, **k):
            if not self.native:
                notes.extend(tidy_for_print(fig))
            from neowise.plots import sentence_case
            sentence_case(fig)  # the journals' style: "Track score", not "track score"
            k.setdefault("bbox_inches", "tight")
            k.setdefault("pad_inches", 0.03)
            k["dpi"] = PRINT_DPI
            return save(fig, *a, **k)
        mf.Figure.__init__, mf.Figure.savefig = new_init, new_save
        return self

    def __exit__(self, *exc):
        import matplotlib.figure as mf
        mf.Figure.__init__, mf.Figure.savefig = self.init, self.save
        return False


def _tex_name(n: str) -> str:
    """"M. J. Mazur" with ties, so that the initials stay with the surname."""
    return tex_escape(n).replace(". ", ".~")


def _short_authors() -> str:
    """The running head: the first author, "et al." when there are more than two."""
    names = [_tex_name(a["name"]) for a in AUTHORS]
    return names[0] if len(names) == 1 else " \\& ".join(names) if len(names) == 2 else names[0] + " et al."


def _author_tex(journal: str) -> str:
    """The author block in the journal's own form (``AUTHORS``)."""
    affs = list(dict.fromkeys(a["affil"] for a in AUTHORS))
    first = AUTHORS[0]
    if journal == "mnras":
        names = []
        for i, a in enumerate(AUTHORS):
            names.append(_tex_name(a["name"]) + f"$^{{{affs.index(a['affil']) + 1}}}$"
                         + (r"\thanks{E-mail: " + a["email"] + "}" if i == 0 and a.get("email") else ""))
        return (r"\author[" + _short_authors() + "]{" + ", ".join(names) + r"\\"
                + r"\\".join(f"$^{{{k}}}${tex_escape(f)}" for k, f in enumerate(affs, 1)) + "}")
    if journal == "aastex":
        out = [r"\correspondingauthor{" + _tex_name(first["name"]) + "}"] if first.get("email") else []
        for a in AUTHORS:
            out.append(r"\author{" + _tex_name(a["name"]) + "}")
            out.append(r"\affiliation{" + tex_escape(a["affil"]) + "}")
            if a.get("email"):
                out.append(r"\email{" + a["email"] + "}")
        return "\n".join(out)
    if journal == "psj":  # AASTeX 7: every author needs an \email; the corresponding author's is shown
        out = [r"\correspondingauthor{" + _tex_name(first["name"]) + "}"] if first.get("email") else []
        for a in AUTHORS:
            out.append(r"\author{" + _tex_name(a["name"]) + "}")
            out.append(r"\affiliation{" + tex_escape(a["affil"]) + "}")
            out.append(r"\email" + ("[show]" if a is first else "") + "{" + (a.get("email") or "[email]") + "}")
        return "\n".join(out)
    if journal == "icarus":  # elsarticle: \author[affiliation], \cortext and \ead for the corresponding author
        out = []
        for a in AUTHORS:
            out.append(r"\author[" + str(affs.index(a["affil"]) + 1) + "]{" + _tex_name(a["name"]) +
                       (r"\corref{cor1}" if a is first and a.get("email") else "") + "}")
            if a is first and a.get("email"):
                out += [r"\ead{" + a["email"] + "}", r"\cortext[cor1]{Corresponding author}"]
        out += [r"\address[" + str(k) + "]{" + tex_escape(f) + "}" for k, f in enumerate(affs, 1)]
        return "\n".join(out)
    return (r"\author{" + r" \and ".join(_tex_name(a["name"]) for a in AUTHORS) + r"\\ \relax "
            + "; ".join(tex_escape(f) for f in affs)
            + (r"\\ \relax E-mail: " + first["email"] if first.get("email") else "") + "}")


def tidy_for_print(fig) -> list:
    """A screen plot made fit for a printed page: no titles (the caption
    says it), no footnotes (returned, for the caption), no per-point labels
    (detection ids, counts: unreadable at this size), legends of more than
    two columns put in two below the figure, and the layout redone."""
    import re
    import warnings
    notes = []
    for t in list(fig.texts):
        if t.get_text().strip():
            notes.append(" ".join(t.get_text().split()))
        t.remove()
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.set_text("")
    for ax in fig.axes:
        for loc in ("left", "center", "right"):
            ax.set_title("", loc=loc)
        for t in list(ax.texts):  # ids, counts and asteroid names: unreadable piled up at this size
            txt = t.get_text().strip()
            if re.fullmatch(r"#?[\d.,%]+", txt) or re.search(r"\(\d+\)$|^\d{4} [A-Z]{2}\d*$", txt):
                t.remove()
        if ax.get_legend():  # the ids are gone, so a legend can't say they're labelled
            for t in ax.get_legend().get_texts():
                t.set_text(re.sub(r"[;,] (the \d+ \w+ )?(labelled|numbered)$", "", t.get_text()))
        for axis in (ax.xaxis, ax.yaxis):  # "a (AU). Medians with ...": the label, and the rest for the caption
            lab = axis.get_label().get_text()
            if len(lab) > 40 and ". " in lab:
                head, rest = lab.split(". ", 1)
                axis.set_label_text(head)
                notes.append(rest)

    def layout():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fig.tight_layout()
            except Exception:
                pass
    layout()
    fig.canvas.draw()
    for ax in fig.axes:
        labels = [t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
        boxes = [t.get_window_extent() for t in labels]
        if any(a.x1 > b.x0 + 1 for a, b in zip(boxes, boxes[1:])):  # crowded tick labels: slanted
            for t in labels:
                t.set_rotation(40)
                t.set_ha("right")
        panel = ax.get_window_extent()
        for t in list(ax.texts):  # a note running out of its panel goes to the caption
            box = t.get_window_extent()
            if box.x1 > panel.x1 + 2 or box.x0 < panel.x0 - 2:
                notes.append(" ".join(t.get_text().split()))
                t.remove()
    layout()
    fig.canvas.draw()
    moved, size = [], 8
    for lg in list(fig.legends):
        if getattr(lg, "_ncols", 1) > 2:
            moved.append(lg)
    for ax in fig.axes:  # a legend wider than 2 columns, or spilling out of its panel
        lg = ax.get_legend()
        if lg is None:
            continue
        box, panel = lg.get_window_extent(), ax.get_window_extent()
        inside = (box.x0 >= panel.x0 - 2 and box.x1 <= panel.x1 + 2 and box.y0 >= panel.y0 - 2
                  and box.y1 <= panel.y1 + 2)
        if getattr(lg, "_ncols", 1) > 2 or not inside or len(lg.get_texts()) > 4:
            moved.append(lg)
    if moved:
        handles, labels = [], []
        for lg in moved:
            handles += list(lg.legend_handles)
            labels += [t.get_text() for t in lg.get_texts()]
            size = lg.get_texts()[0].get_fontsize() if lg.get_texts() else size
            lg.remove()
        layout()
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        bottom = min(ax.get_tightbbox(r).y0 for ax in fig.axes) / fig.bbox.height  # below every axis label
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, bottom - 0.01),
                   bbox_transform=fig.transFigure, ncol=2, fontsize=size, frameon=False)
    return notes


def _media(n: dict, media: Path, log=print) -> dict:
    """Render the figures into ``media``; {name: file name} of those made."""
    import shutil
    import warnings
    media.mkdir(parents=True, exist_ok=True)
    made = {}
    d, db = n["data"], n["db"]
    for name, _, _ in FIGURES:
        path = media / f"{name}.png"
        try:
            with warnings.catch_warnings(), print_size() as ps:
                warnings.simplefilter("ignore")
                if name == "pipeline":
                    continue  # TikZ, in the .tex
                if name in V.NAMES or name == "neo_methods":
                    ps.native = True  # drawn 7 in wide already: not resized or tidied
                    P.render(name, d, db, path)
                elif name == "skymap":
                    from neowise.skymap import write_skymap
                    write_skymap(n["out"], path, False, n["mode"])
                elif name == "examples":
                    picks = _examples(n)
                    new = _example_sheet(n)
                    if new is not None:
                        w4 = C.w4_sheet(new["sheet"])
                        if w4.exists():  # with the W4 stacks, as the reviewer sees it after the verdict
                            new = dict(new, sheet=str(w4), w4=True)
                        picks.append(("uncatalogued, high P(real)", new))
                    if not picks:
                        continue
                    ps.native = True
                    _draw_examples(picks, path)
                    ps.notes.append(" ".join(_example_note(chr(97 + i), lab, p) for i, (lab, p) in enumerate(picks)))
                else:
                    P.render(name, d, db, path)
            made[name] = path.name
            n.setdefault("fig_notes", {})[name] = list(dict.fromkeys(ps.notes))
        except Exception as e:  # one figure failing doesn't lose the paper
            log(f"figure {name}: {type(e).__name__}: {e}")
    return made


EXAMPLE_COLS = "id, sheet, visit_dir, score, n_frames, mag, rate, ra, dec, known_name, known_v, p_real"
SHEET_MIN_P = 0.98  # "high P(real)": the uncatalogued example
# The "noisy" example: 1999 WM6 in a field full of stars and structure near the
# galactic centre, where the difference images (lower row) clear what the frames
# (upper row) bury. Its sheet already has the half-stacks; the images are gone.
NOISY_EXAMPLE = "(45023)"


def _with_images(rows):
    """The rows whose sheet exists and whose visit still has its images (so
    the sheet was drawn with half-stacks), in order."""
    import glob
    for r in rows:
        if r["sheet"] and Path(r["sheet"]).exists() and glob.glob(f"{r['visit_dir']}/*-int-1b.fits*"):
            yield dict(r)


def _example_sheet(n: dict):
    """The faintest confirmed uncatalogued detection with P(real) of at least
    ``SHEET_MIN_P``, drawn with half-stacks; its row, or None."""
    db = n["db"]
    rows = db.execute(f"SELECT {EXAMPLE_COLS} FROM candidates WHERE status='suspect' AND verdict='confirmed' AND "
                      f"n_frames >= 8 AND p_real >= ? ORDER BY score, p_real DESC", (SHEET_MIN_P,)).fetchall()
    return next(_with_images(rows), None)


def _examples(n: dict) -> list:
    """[(label, row)]: confirmed detections of catalogued asteroids on at
    least 10 frames, drawn with half-stacks: the brightest; the faintest far
    from the galactic plane (|b| > 25 deg); a noisy one: ``NOISY_EXAMPLE``
    if its sheet is there, else the faint one (score below 12) in the most
    crowded visit (the largest share of its sky near a fixed source,
    ``confusion_frac``)."""
    db = n["db"]
    rows = [dict(r) for r in db.execute(f"SELECT {EXAMPLE_COLS} FROM candidates WHERE status='known' AND "
                                        "verdict='confirmed' AND n_frames >= 10 AND known_v IS NOT NULL").fetchall()]
    if not rows:
        return []
    b = P._galactic_b(np.array([r["ra"] for r in rows]), np.array([r["dec"] for r in rows]))
    for r, x in zip(rows, b):
        r["b"] = float(x)
    out = []
    for lab, sel, key in (("bright", rows, lambda r: -r["score"]),
                          ("faint", [r for r in rows if abs(r["b"]) > 25], lambda r: r["score"]),
                          ("noisy", list(_with_confusion(_with_images(r for r in rows if r["score"] < 12))),
                           lambda r: -r["confusion"])):
        pick = next(_with_images(sorted(sel, key=key)), None)
        if lab == "noisy":  # the chosen one, where its sheet is still there
            pick = next(_with_confusion(r for r in rows if NOISY_EXAMPLE in (r["known_name"] or "")
                                        and r["sheet"] and Path(r["sheet"]).exists()), pick)
        if pick is not None:
            out.append((lab, pick))
    return out


def _with_confusion(rows):
    """``rows`` with their visit's ``confusion`` (``stats.confusion_frac``)."""
    seen = {}
    for r in rows:
        v = r["visit_dir"]
        if v not in seen:
            try:
                seen[v] = json.loads((Path(v) / "detections.json").read_text())["stats"].get("confusion_frac") or 0.0
            except (OSError, ValueError, KeyError):
                seen[v] = 0.0
        yield dict(r, confusion=seen[v])


def _example_note(letter, lab, p) -> str:
    """The caption's sentence about panel ``letter``."""
    if p.get("known_name"):
        who = f"{p['known_name']}, predicted V {p['known_v']:.1f}"
    else:
        who = (f"detection #{p['id']}, no catalogued asteroid there, confirmed in the blind review, "
               f"P(real) {p['p_real']:.3f}")
    return (f"({letter}) {lab.capitalize()}: {who}, W3 {p['mag']:.2f}, track score {p['score']:.1f} on "
            f"{p['n_frames']} frames, {p['rate']:.3f} deg/day"
            + ("; with the W4 stacks (purple), shown to the reviewer after the blind W3 verdict"
               if p.get("w4") else "")
            + (f", in a crowded field ({100 * p['confusion']:.0f}% of its sky near a star or other fixed source, "
               f"galactic latitude {int(round(p['b'])):+d} deg)" if lab == "noisy" else "") + ".")


EXAMPLE_GAP = 0.06  # inches between the sheets
EXAMPLE_LABEL = 0.16  # inches above each sheet for its letter


def _draw_examples(picks, path):
    """The sheets two to a row, a page wide (so four fit a page with the
    caption), each with its letter; drawn at their own resolution."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    imgs = [plt.imread(p["sheet"]) for _, p in picks]
    cols = 2 if len(imgs) > 1 else 1
    rows = -(-len(imgs) // cols)
    w = (PRINT_WIDTH_IN - EXAMPLE_GAP * (cols - 1)) / cols
    hs = [max(im.shape[0] / im.shape[1] for im in imgs[r * cols:(r + 1) * cols]) * w for r in range(rows)]
    H = sum(hs) + rows * EXAMPLE_LABEL + (rows - 1) * EXAMPLE_GAP
    fig = plt.figure(figsize=(PRINT_WIDTH_IN, H), dpi=PRINT_DPI)
    top = H
    for r in range(rows):
        top -= EXAMPLE_LABEL
        for c in range(cols):
            i = r * cols + c
            if i >= len(imgs):
                break
            im, (lab, p) = imgs[i], picks[i]
            h = im.shape[0] / im.shape[1] * w
            x = c * (w + EXAMPLE_GAP)
            ax = fig.add_axes([x / PRINT_WIDTH_IN, (top - h) / H, w / PRINT_WIDTH_IN, h / H])
            ax.imshow(im, interpolation="none")
            ax.axis("off")
            fig.text(x / PRINT_WIDTH_IN, (top + 0.03) / H, f"({chr(97 + i)}) {lab}", ha="left", va="bottom",
                     fontsize=8, weight="bold")
        top -= hs[r] + EXAMPLE_GAP
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _tables(n: dict) -> str:
    A = ASTROMETRY_CHECK
    t = []
    m = n.get("model")
    if m:
        body = "\n".join(f"{tex_escape(lab)} & ${c:+.2f}$ \\\\" for _, lab, c in K.coefficients(m))
        ck = m.get("checks") or {}
        t.append(r"""\begin{table}
\centering
\caption{The ranking model (""" + tex_escape(str(m.get("made", ""))[:10]) + r"""): coefficients per standard deviation of
each measure, largest first; positive, more likely real. The measures are correlated, so each is its weight given the
others. Prior """ + f"{m.get('prior', 0.5):.2f}" + r"""; cross-validated AUC on the reviewed """ +
                 f"{ck.get('auc_reviewed_cv', float('nan')):.2f}" + r""", catalogued against scrambled """ +
                 f"{ck.get('auc_scrambled_vs_catalogued', float('nan')):.2f}" + r""".}
\label{tab:rank}
\begin{tabular}{p{0.72\columnwidth}r}
\hline
Measure & Coefficient \\
\hline
""" + body + r"""
\hline
\end{tabular}
\end{table}
""")
    t.append(r"""\begin{table*}
\centering
\caption{Astrometry against JPL Horizons (""" + A["date"] + f", {A['objects']} numbered asteroids, "
             f"{A['frames']:,} frames, before the W3 centroid correction; offsets: mean, spreads: robust standard "
             f"deviation)." + r"""}
\label{tab:astrometry}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcc}
\hline
 & along the motion & across \\
\hline
Track positions, offset & $+0.02''$ & $-0.22''$ \\
Track positions, per-object spread & $0.45''$ & $0.75''$ \\
Track positions, within an object & $0.25''$ & $0.31''$ \\
Measured (PSF-fit) positions, offset & $+0.02''$ & $-0.15''$ \\
\hline
\end{tabular*}
\end{table*}
""")
    rows = n["new_list"][:15]
    if rows:
        def fmt(v, f):
            return "--" if v is None else format(v, f)
        body = "\n".join(
            f"{o['id']} & {_mjd_date(o['t_ref'])} & {o['ra']:.4f} & {o['dec']:+.4f} & {fmt(o.get('mag'), '.2f')} & "
            f"{o['rate']:.3f} & {o['score']:.1f} & {fmt(o.get('sigma'), '.1f')} & {o['verdict']} \\\\" for o in rows)
        t.append(r"""\begin{table*}
\centering
\caption{The uncatalogued detections moving least like main-belt asteroids (""" + f"{len(rows)} of "
                 f"{len(n['new_list'])}" + r"""; $\sigma$: distance from the catalogued main belt's motion).}
\label{tab:new}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}rlrrrrrrl}
\hline
\# & image (UTC) & RA ($^\circ$) & Dec ($^\circ$) & W3 & rate ($^\circ$\,d$^{-1}$) & score & $\sigma$ & verdict \\
\hline
""" + body + r"""
\hline
\end{tabular*}
\end{table*}
""")
    cm = n["data"].get("comets") or {}
    rows = [(x, "found" if x["match"] == "identified" else "possible") for x in cm.get("found", [])] + \
           [(x, "missed") for x in cm.get("missed", [])]
    if rows:
        body = "\n".join(
            f"{tex_escape(x['full'])} & {k} & {_mjd_date(x['mjd'])} & {x['ra']:.3f} & {x['dec']:+.3f} & "
            f"{x['rate']:.3f} & {_num(x.get('dist_au'), '.2f')} & {_num(x.get('at_track'), '.0f')} & "
            f"{_num(x.get('sep'), '.1f')} \\\\" for x, k in rows)
        t.append(r"""\begin{table*}
\centering
\caption{Catalogued comets on the searched frames (""" + f"{cm['comets']} comets in {cm['crossings']} visits" + r"""):
those found (a detection on the predicted track within 10$''$ at a rate within 25 per cent; possible: within 60$''$
only), and those with a stacked signal of at least """ + f"{cm['bright']:g}" + r""" along their predicted track that
were not found. Signal: the stack at the predicted track, on the score's scale; offset: detection to prediction.}
\label{tab:comets}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrr}
\hline
Comet & & image (UTC) & RA ($^\circ$) & Dec ($^\circ$) & rate ($^\circ$\,d$^{-1}$) & $\Delta$ (AU) & signal & offset ($''$) \\
\hline
""" + body + r"""
\hline
\end{tabular*}
\end{table*}
""")
    t += _neo_tables(n)
    lk = n["data"].get("links") or {}
    if (lk.get("run") or {}).get("objects"):
        from neowise import link as LK
        rows = LK.objects_table(lk)
        body = "\n".join(
            f"{tex_escape(x['ids'][:40])} & {_mjd_date(x['mjd'])[:10]} & {x['arc']:.1f} & {x['seen'].replace('*', '$^a$')} & "
            f"{x['chi2_dof']:.2f} & {_num(x['a'], '.2f')} & {_num(x['e'], '.2f')} & {_num(x['i'], '.1f')} & "
            f"{_num(x['z_size'], '.1f')} & {_num(x['z_colour'], '.1f')} \\\\" for x in rows)
        e = lk["run"].get("expected_false") or {}
        t.append(r"""\begin{table*}
\centering
\caption{Uncatalogued detections linked months apart""" + (f" (the {len(rows)} best fits)" if len(lk["run"]["objects"]) > len(rows) else "") + r""": the detections of each
tracklet (repeats joined by commas, tracklets by +), the first image, the arc, the number of tracklets, $\chi^2$/dof
of one orbit through all of them, its elements (poorly determined over a few days), and the size and colour
mismatches in $\sigma$ (--: not testable).""" + (r" $^a$No one orbit fits all its tracklets ($\chi^2$/dof is the best pair's), so at least one pair is false." if any(not x["one_orbit"] for x in rows) else "") + (f" At the validation's rate {e['with_brightness']:.1f} false links are expected among them." if e else "") + r"""}
\label{tab:links}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrr}
\hline
Detections & first image & arc (d) & seen & $\chi^2$/dof & $a$ (AU) & $e$ & $i$ ($^\circ$) & $z$ size & $z$ colour \\
\hline
""" + body + r"""
\hline
\end{tabular*}
\end{table*}
""")
    va = n["data"].get("variable") or {}
    if va.get("flagged"):
        rows = va["flagged"][:VA.TABLE_MAX]
        body = "\n".join(
            f"{tex_escape(x['name'][:32])} & {_mjd_date(x['t_ref'])} & {len(x['lc']['frames'])} & "
            f"{_num(x['span_h'], '.1f')} & {x['var_amp']:.2f} & {x['var_sig']:.0f} & {_num(x['var_w4'], '+.1f')} & "
            + ("none" if x["cat_none"] else _num(x["cat_amp"], ".2f") + ("" if x["cat_agrees"] in (None, True) else "$^a$"))
            + " \\\\" for x in rows)
        more = len(va["flagged"]) - len(rows)
        t.append(r"""\begin{table*}
\centering
\caption{Detections whose W3 brightness changes by at least """ + f"{va['amp']:g}" + r""" mag within the visit, at
$\geq""" + f"{va['sig']:g}" + r"""\sigma$""" + (f" (the {len(rows)} largest of {len(va['flagged'])})" if more > 0 else "") +
                 r""". Range: second-brightest over second-faintest frame with W3 SNR $\geq 5$, along the track;
$\sigma$: that difference over its error; W4: the same two frames in W4, in $\sigma$ (positive: the same way);
WISE: the same range from WISE's single-exposure catalogue on the same frames; $^a$ under 60 per cent of this search's,
and none: nothing in the catalogue on the track (the change is this search's: a star on the track, or a track off the
asteroid on some frames).}
\label{tab:variable}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrr}
\hline
Asteroid & image (UTC) & frames & hours & range (mag) & $\sigma$ & W4 ($\sigma$) & WISE (mag) \\
\hline
""" + body + r"""
\hline
\end{tabular*}
\end{table*}
""")
    pre = [r for r in n["pre_list"] if r.get("verdict") in ("confirmed", "likely")][:15]
    if pre:
        body = "\n".join(
            f"{tex_escape(r.get('name') or r.get('desig') or '')} & {_mjd_date(r['mjd'])} & "
            f"{(r.get('mpc') or {}).get('first') or '--'} & {_num(_years(r), '.1f')} & "
            f"{_num((r.get('horizons') or {}).get('sigma3_arcsec'), '.1f')} \\\\" for r in pre)
        t.append(r"""\begin{table*}
\centering
\caption{Reviewed precoveries that improve orbits: detections before the MPC's first observation, where JPL's 2010
prediction is uncertain by more than 1.5$''$ ($3\sigma$).}
\label{tab:precoveries}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrr}
\hline
Asteroid & WISE image & MPC first & years before & $3\sigma$ ($''$) \\
\hline
""" + body + r"""
\hline
\end{tabular*}
\end{table*}
""")
    return "\n".join(t)


NEO_LIST_MAX = 70  # rows of the side-by-side table in the paper (the report lists them all)
NEO_LIST_PAGE = 40  # rows of it in one float: the rest in a "continued" float (70 don't fit a page)


def fit_tables(tex: str) -> str:
    """Each full-width table (``tabular*`` stretched to the text width) as a
    plain tabular scaled down to the text width where it's wider (the
    ``fitwidth`` environment in the preamble): Icarus's 12 pt review style
    ran the wide ones off the page, and one ran over a little in the others."""
    import re
    tex = re.sub(r"\\begin\{tabular\*\}\{\\textwidth\}\{@\{\\extracolsep\{\\fill\}\}([^}]*)\}",
                 lambda m: r"\begin{fitwidth}" + "\n" + r"\begin{tabular}{" + m.group(1) + "}",
                 tex)
    return tex.replace(r"\end{tabular*}", r"\end{tabular}" + "\n" + r"\end{fitwidth}")


TABLE_PAGE_ROWS = {"icarus": 25}  # rows of a table in one float (Icarus's review style is 12 pt); else 40


def split_tables(tex: str, rows: int) -> str:
    """Each table with more than ``rows`` rows as one float of ``rows`` and
    "continued" floats for the rest (a float taller than the page runs off
    it). The header is the tabular up to its second \\hline; a row, a line
    ending in \\\\."""
    import re
    out = []
    for block in re.split(r"(?<=\\end\{table\*\}\n)|(?<=\\end\{table\}\n)", tex):
        lines = block.split("\n")
        hl = [i for i, x in enumerate(lines) if x.strip() == r"\hline"]
        if len(hl) < 3 or not any(r"\begin{tabular" in x for x in lines) or r"\scriptsize" in block:
            # (the NEO list is set small and split already: ``_neo_tables``)
            out.append(block)
            continue
        body = lines[hl[1] + 1:hl[-1]]
        if len(body) <= rows or not all(x.rstrip().endswith("\\\\") for x in body):
            out.append(block)
            continue
        env = "table*" if r"\begin{table*}" in block else "table"
        start = next(i for i, x in enumerate(lines) if r"\begin{tabular" in x)
        pre = [x for x in lines[:start] if x.startswith(("\\scriptsize", "\\footnotesize", "\\small"))]
        head, tail = lines[start:hl[1] + 1], lines[hl[-1]:]
        label = re.search(r"\\label\{([^}]*)\}", block)
        out.append("\n".join(lines[:hl[1] + 1] + body[:rows] + tail))
        if not out[-1].endswith("\n"):
            out[-1] += "\n"
        for k in range(rows, len(body), rows):
            cont = (r"{\small Table~\ref{" + label.group(1) + r"} (continued)}\\[4pt]") if label else ""
            out.append("\n".join([rf"\begin{{{env}}}", r"\centering", cont] + pre + head + body[k:k + rows] + tail)
                       + ("" if tail[-1] == "" else "\n"))
    return "".join(out)


def _neo_rows(lines) -> str:
    """The NEO list's tabular (its header and ``lines``)."""
    return (r"""\scriptsize
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}rlrrrrrrrrrrl}
\hline
\# & verdict & image (UTC) & RA ($^\circ$) & Dec ($^\circ$) & W3 & rate ($^\circ$\,d$^{-1}$) & arc (h) & score &
D2 & P(NEO) & flat & flagged by \\
\hline
""" + "\n".join(lines) + r"""
\hline
\end{tabular*}
""")


def _neo_tables(n: dict) -> list:
    """digest2 against P(NEO): the numbers, and the uncatalogued detections either flags, both scores side by side."""
    c = n["data"].get("neo_methods") or {}
    if not c.get("catalogued"):
        return []
    o, a = c["catalogued"]["orbit"], c["catalogued"]["all"]

    def pc(x, f=".0f"):
        return "--" if x is None else f"{100 * x:{f}}"
    thr, lo, hi = c["threshold"], c["p_low"], c["p_high"]
    body = "\n".join([
        f"P(NEO), population prior & {o['auc']['p_neo']:.3f} & -- & $\\geq{lo:g}$: {pc(o['p_low']['neo_frac'])} / "
        f"{pc(o['p_low']['other_frac'], '.1f')}; $\\geq{hi:g}$: {pc(o['p_high']['neo_frac'])} / "
        f"{pc(o['p_high']['other_frac'], '.1f')} \\\\",
        f"P(NEO), flat prior & {o['auc']['p_neo_flat']:.3f} & -- & \\\\",
        f"digest2, $H$ from W3 & {o['auc']['thermal']:.3f} & {a['auc']['thermal']:.3f} & $\\geq{thr:g}$: "
        f"{pc(o['d2']['neo_frac'])} / {pc(o['d2']['other_frac'], '.1f')} \\\\",
        f"digest2, $H$ from predicted $V$ & {o['auc']['optical']:.3f} & {a['auc']['optical']:.3f} & $\\geq{thr:g}$: "
        f"{pc(o['d2_optical']['neo_frac'])} / {pc(o['d2_optical']['other_frac'], '.1f')} \\\\"])
    u = c["uncatalogued"]
    ub = "\n".join(f"{k} & {e['n']:,} & {e['d2_flag']:,} & {e['with_p']:,} & {e['both']} & {e['d2_only']} & "
                    f"{e['p_only']} & {e['neither']} \\\\"
                    for k, e in (("confirmed or likely", u["real"]), ("discarded", u["discarded"]),
                                 ("not reviewed", u["unreviewed"])))
    t = [r"""\begin{table*}
\centering
\caption{Two NEO scores against each other. Upper: on the confirmed catalogued detections (near-Earth asteroids by
SkyBoT's class), the area under the ROC curve (the chance a random NEA outscores a random other asteroid) on the """ +
         f"{o['n']:,} with both scores ({o['n_neo']} NEAs) and on all {a['n']:,} scored by digest2 ({a['n_neo']})" +
         r""", and the per cent of NEAs / other asteroids flagged at the thresholds (the main belt was scored as a sample and is
weighted up to all the confirmed catalogued detections). Lower: the uncatalogued detections by verdict, flagged by
D2 $\geq""" + f"{thr:g}" + r"""$ and by P(NEO) $\geq""" + f"{hi:g}" + r"""$ where both are known.}
\label{tab:neo}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccl}
\hline
Score & AUC, both scored & AUC, all & NEAs / others flagged (\%) \\
\hline
""" + body + r"""
\hline
\end{tabular*}
\vspace{2ex}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrr}
\hline
Uncatalogued & scored & D2 flags & with P(NEO) & both & D2 only & P(NEO) only & neither \\
\hline
""" + ub + r"""
\hline
\end{tabular*}
\end{table*}
"""]
    rows = [x for x in c.get("flagged") or [] if x["p_neo"] is not None]
    if rows:
        shown = rows[:NEO_LIST_MAX]

        def f(v, fmt):
            return "--" if v is None else format(v, fmt)
        lines = [
            f"{x['id']} & {x['verdict']} & {_mjd_date(x['t_ref'])} & {x['ra']:.4f} & {x['dec']:+.4f} & "
            f"{f(x['mag'], '.2f')} & {x['rate']:.3f} & {f(x.get('arc_h'), '.1f')} & {x['score']:.1f} & "
            f"{x['d2']:.0f} & {f(x['p_neo'], '.3f')} & {f(x['p_neo_flat'], '.3f')} & {x['by']} \\\\" for x in shown]
        more = len(c["flagged"]) - len(shown)
        t.append(r"""\begin{table*}
\centering
\caption{The uncatalogued detections confirmed or judged likely that either score flags as near-Earth objects
(D2 $\geq""" + f"{thr:g}" + r"""$ or P(NEO) $\geq""" + f"{hi:g}" + r"""$), both scores side by side: flagged by both
first, then by P(NEO) only, then by digest2 only. D2: digest2's NEO score with $H$ from W3; P(NEO) with the
population prior and with a flat one; arc: first to last frame.""" +
                 (f" Not shown: {more} flagged by digest2 that have no orbit fit (listed in the campaign report)."
                  if more else "") + r"""}
\label{tab:neolist}
""" + _neo_rows(lines[:NEO_LIST_PAGE]) + r"""\end{table*}
""")
        for k in range(NEO_LIST_PAGE, len(lines), NEO_LIST_PAGE):  # a page holds about this many rows
            t.append(r"""\begin{table*}
\centering
{\small Table~\ref{tab:neolist} (continued)}\\[4pt]
""" + _neo_rows(lines[k:k + NEO_LIST_PAGE]) + r"""\end{table*}
""")
    return t


def _note(t: str) -> str:
    """A figure's footnote as caption text: sentences about the per-point
    numbers (left out of the printed figure) dropped, arrows dropped, a
    capital and a full stop."""
    import re
    parts = [x for x in re.split(r"(?<=[.;])\s+", t) if "Numbers" not in x]
    t = " ".join(parts).replace("→", "").replace("←", "").strip(" ;")
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return ""
    t = re.sub(r"(^|[.] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
    return t if t.endswith(".") else t + "."


def _num(v, f) -> str:
    return "--" if v is None or v != v else format(v, f)


def _mjd_date(mjd) -> str:
    from datetime import datetime, timedelta
    return (datetime(1858, 11, 17) + timedelta(days=float(mjd))).strftime("%Y-%m-%d %H:%M")


def _years(r) -> float:
    from datetime import datetime, timedelta
    try:
        first = datetime.fromisoformat((r.get("mpc") or {}).get("first"))
    except (TypeError, ValueError):
        return float("nan")
    return (first - (datetime(1858, 11, 17) + timedelta(days=float(r["mjd"])))).days / 365.25


HIGHLIGHT_MAX = 85  # Icarus: characters per highlight, spaces included


def highlights(n: dict) -> list:
    """Icarus's 3-5 highlights from the campaign's numbers; each at most
    ``HIGHLIGHT_MAX`` characters (a longer one is reported, not cut)."""
    comp = n["data"]["completeness"]
    h = [f"A GPU shift-and-stack search of {n['visits']:,} WISE 12 and 22 µm visits from 2010",
         f"It recovers {_pct(comp['found_bright'], comp['n_bright'])} of catalogued asteroids with stacked "
         f"S/N above {comp['snr_floor']:g}",
         f"{n['new_objects']:,} confirmed or likely detections have no catalogued counterpart",
         f"{n['pre']['candidates']:,} detections precede the earliest MPC observation of their asteroid",
         "Detections reviewed blind to the catalogue match, with decoys to measure accuracy"]
    return h


def write_tex(n: dict, journal: str, title: str, md: str, directory: Path, log=print) -> Path:
    """``directory``/main.tex and its figures in ``directory``/media."""
    directory = Path(directory)
    made = _media(n, directory / "media", log)
    B = _blocks(md)
    J = JOURNALS[journal]
    if journal == "mnras":
        head = r"""\documentclass[fleqn,usenatbib]{mnras}
\usepackage[T1]{fontenc}
\usepackage{textcomp}
\usepackage{graphicx}
\usepackage{amssymb}
\usepackage{graphicx}
% a table scaled down to the text width where it's wider (fit_tables)
\newsavebox{\fitbox}
\newenvironment{fitwidth}{\begin{lrbox}{\fitbox}}{\end{lrbox}%
\ifdim\wd\fitbox>\textwidth\resizebox{\textwidth}{!}{\usebox{\fitbox}}\else\usebox{\fitbox}\fi}
\usepackage{tikz}
\usetikzlibrary{positioning}
"""
        author = _author_tex("mnras")
    elif journal == "aastex":
        head = r"""\documentclass[twocolumn]{aastex631}
\extrafloats{100}
\maxdeadcycles=1000
\usepackage{textcomp}
\usepackage{amssymb}
\usepackage{graphicx}
% a table scaled down to the text width where it's wider (fit_tables)
\newsavebox{\fitbox}
\newenvironment{fitwidth}{\begin{lrbox}{\fitbox}}{\end{lrbox}%
\ifdim\wd\fitbox>\textwidth\resizebox{\textwidth}{!}{\usebox{\fitbox}}\else\usebox{\fitbox}\fi}
\usepackage{tikz}
\usetikzlibrary{positioning}
"""
        author = _author_tex("aastex")
    elif journal == "psj":
        head = r"""\documentclass[twocolumn,linenumbers,longbib]{aastex701}
\extrafloats{100}
\maxdeadcycles=1000
\usepackage{textcomp}
\usepackage{amssymb}
\usepackage{graphicx}
% a table scaled down to the text width where it's wider (fit_tables)
\newsavebox{\fitbox}
\newenvironment{fitwidth}{\begin{lrbox}{\fitbox}}{\end{lrbox}%
\ifdim\wd\fitbox>\textwidth\resizebox{\textwidth}{!}{\usebox{\fitbox}}\else\usebox{\fitbox}\fi}
\usepackage{tikz}
\usetikzlibrary{positioning}
"""
        author = _author_tex("psj")
    elif journal == "icarus":
        head = r"""\documentclass[preprint,review,12pt,authoryear]{elsarticle}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{textcomp}
\usepackage{graphicx}
\usepackage{amssymb}
\usepackage{lineno}
\usepackage{graphicx}
% a table scaled down to the text width where it's wider (fit_tables)
\newsavebox{\fitbox}
\newenvironment{fitwidth}{\begin{lrbox}{\fitbox}}{\end{lrbox}%
\ifdim\wd\fitbox>\textwidth\resizebox{\textwidth}{!}{\usebox{\fitbox}}\else\usebox{\fitbox}\fi}
\usepackage{tikz}
\usetikzlibrary{positioning}
\setcitestyle{aysep={,}}
\journal{Icarus}
\usepackage{etoolbox}
% the review style double-spaces everything: tables single-spaced and small, so that the long ones fit a page
\AtBeginEnvironment{table}{\def\baselinestretch{1}\small}
\AtBeginEnvironment{table*}{\def\baselinestretch{1}\small}
"""
        author = _author_tex("icarus")
    else:
        head = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{textcomp}
\usepackage{graphicx}
\usepackage{amssymb}
\usepackage[margin=2.5cm]{geometry}
\usepackage[authoryear,round]{natbib}
\usepackage{graphicx}
% a table scaled down to the text width where it's wider (fit_tables)
\newsavebox{\fitbox}
\newenvironment{fitwidth}{\begin{lrbox}{\fitbox}}{\end{lrbox}%
\ifdim\wd\fitbox>\textwidth\resizebox{\textwidth}{!}{\usebox{\fitbox}}\else\usebox{\fitbox}\fi}
\usepackage{tikz}
\usetikzlibrary{positioning}
\usepackage{hyperref}
"""
        author = _author_tex("article")
    head += r"""\providecommand{\arcsec}{\ensuremath{''}}
\providecommand{\arcmin}{\ensuremath{'}}
\graphicspath{{media/}}
"""
    L = [f"% {J['name']}: outline generated by scripts/paper_outline.py on {date.today():%Y-%m-%d};",
         "% the numbers are the campaign's at that date. Regenerate rather than edit them by hand.", head]
    short = "Asteroids in archival WISE images"
    title_tex = [(r"\title[" + short + "]{" if journal == "mnras" else r"\title{") +
                 _tex_unicode(tex_escape(title)) + "}", author]
    aas = journal in ("aastex", "psj")
    if aas:  # AASTeX: the title and authors after \begin{document}
        L += [r"\shorttitle{" + short + "}", r"\shortauthors{" + _short_authors() + "}", r"\begin{document}"] + title_tex
        if journal == "psj":
            L.append(r"\submitjournal{PSJ}")
    elif journal == "icarus":  # elsarticle: everything up to the keywords in the frontmatter
        L += [r"\begin{document}", r"\begin{frontmatter}"] + title_tex
    else:
        L += title_tex
    if journal == "mnras":
        L.append(r"\date{Accepted XXX. Received YYY; in original form ZZZ}" + "\n" + r"\pubyear{" + f"{date.today():%Y}" + "}")
    if not aas and journal != "icarus":
        L.append(r"\begin{document}")
    abstract = r"\begin{abstract}" + "\n" + _body(B.get("Abstract (draft, ~200 words)", [])) + r"\end{abstract}"
    if journal == "mnras":
        L += [r"\label{firstpage}", r"\pagerange{\pageref{firstpage}--\pageref{lastpage}}", r"\maketitle", abstract,
              r"\begin{keywords}" + "\n" + ", ".join(J["keywords"]) + "\n" + r"\end{keywords}"]
    elif journal == "aastex":  # no \maketitle: AASTeX sets the title with the abstract
        L += [abstract, r"\keywords{" + " --- ".join(J["keywords"]) + "}"]
    elif journal == "psj":
        uat = [k.rsplit(" (", 1) for k in J["keywords"]]
        L += [abstract, r"\keywords{" + " --- ".join(r"\uat{" + a + "}{" + b.rstrip(")") + "}" for a, b in uat) + "}"]
    elif journal == "icarus":
        L += [abstract, r"\begin{keyword}" + "\n" + " \\sep ".join(J["keywords"]) + "\n" + r"\end{keyword}",
              r"\end{frontmatter}", r"\linenumbers"]  # after it: lineno on elsarticle's title page overflows it
    else:
        L += [r"\maketitle", abstract]
    L.append("")
    # Each figure goes after the section that first cites it, in the order cited, so that the numbering follows
    # the text; a figure the text never cites goes after the Results.
    import re
    placed = set()
    for h, lines in B.items():
        if not h[:1].isdigit():
            continue
        L.append(r"\section{" + tex_inline(_section_title(h)) + "}")
        body = _body(lines)
        L.append(body)
        if h.startswith("4 "):
            tabs = split_tables(_tables(n), TABLE_PAGE_ROWS.get(journal, 40))
            tabs = fit_tables(tabs)  # the wide tables shrunk to the page, not run off it
            L.append(tabs)
        cited = [m for m in re.findall(r"\\ref\{fig:([^}]*)\}", body) if m not in placed]
        if h.startswith("4 "):
            cited += [f[0] for f in FIGURES if f[0] not in cited and f[0] not in placed and
                      not any(re.search(r"\\ref\{fig:" + re.escape(f[0]) + r"\}", _body(v))
                              for k, v in B.items() if k[:1].isdigit() and k > h)]
        for name in dict.fromkeys(cited):
            placed.add(name)
            fig = next(f for f in FIGURES if f[0] == name)
            wide = name != "pipeline"  # drawn a page wide (``print_size``): placed a page wide
            env = "figure*" if wide else "figure"
            if name == "pipeline":
                lim = n["limits"]
                inner = r"\resizebox{\columnwidth}{!}{%" + "\n" + PIPELINE_TIKZ.replace(
                    "@STACK@", f"{lim['stack']:g}").replace("@LINK@", f"{lim['link']:g}") + "}"
            elif name in made:
                inner = (r"\includegraphics[width=" + (r"\textwidth" if wide else r"\columnwidth") +
                         r",height=0.75\textheight,keepaspectratio]{" + made[name] + "}")  # never taller than a page
            else:
                continue
            cap = " ".join([_mode_caption(n, fig[2])] + [_note(x) for x in n.get("fig_notes", {}).get(name, [])
                                                          if _note(x)])
            L.append(rf"\begin{{{env}}}" + "\n" + r"\centering" + "\n" + inner + "\n" + r"\caption{" +
                     tex_inline(cap) + "}" + "\n" + r"\label{" + fig[1] + "}\n" + rf"\end{{{env}}}" + "\n")
    ack = _body(B.get("Acknowledgements (required wording to check)", []))
    if journal == "psj":  # the environment AASTeX 7 hides for the anonymous review copy
        L.append(r"\begin{acknowledgments}" + "\n" + ack + r"\end{acknowledgments}")
    else:
        L += [r"\section*{Acknowledgements}", ack]
    L.append(r"\section*{Data availability}")
    L.append("[Where the code (repository and version) and the derived data (detections, astrometry, orbits) can be "
             "found; the WISE images are public at the NASA/IPAC Infrared Science Archive.]\n")
    if journal == "icarus":
        L += [r"\section*{Declaration of competing interest}",
              "[The authors declare that they have no known competing financial interests or personal relationships "
              "that could have appeared to influence the work reported in this paper.]\n",
              r"\section*{CRediT authorship contribution statement}",
              "[Each author's roles, e.g. " + _tex_name(AUTHORS[0]["name"]) + ": Conceptualization, Methodology, "
              "Software, Investigation, Writing -- original draft.]\n",
              r"\section*{Declaration of generative AI and AI-assisted technologies in the writing process}",
              "[During the preparation of this work the author(s) used [tool] in order to [reason]. After using this "
              "tool, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the "
              "content of the publication. Check the wording in the current Guide for Authors.]\n"]
    if aas:
        L.append(r"\facilities{WISE, IRSA}" + "\n\n" +
                 r"\software{Astropy, NumPy, SciPy, CuPy, Numba, Matplotlib}" + "\n")
    L.append(r"\begin{thebibliography}{99}")
    for key, cite, entry in REFERENCES:
        authors, year = cite.rsplit(" ", 1)
        if journal == "icarus":
            item = ICARUS_REFS[key].format(t=tex_escape(REF_TITLES[key]))
        elif journal == "psj":  # the title after the year (longbib)
            item = tex_escape(entry.replace(f"{year}, ", f"{year}, {REF_TITLES[key]}, ", 1))
        else:
            item = tex_escape(entry)
        L.append(r"\bibitem[" + ("{" if journal == "icarus" else "") + tex_escape(authors) + "(" + year + ")" +
                 ("}" if journal == "icarus" else "") + "]{" + key + "} " + _tex_unicode(item))
    L.append(r"\end{thebibliography}")
    L.append("")
    L.append(r"\appendix")
    L.append(r"\section{Notes for the authors (remove before submission)}")
    for h in ("Journal notes", "Before submission"):
        if h in B:
            L.append(r"\subsection*{" + tex_inline(h) + "}")
            L.append(_body(B[h]))
    if journal == "mnras":
        L.append(r"\bsp" + "\n" + r"\label{lastpage}")
    L.append(r"\end{document}")
    import hashlib
    text = "\n".join(L) + "\n"
    path, stamp = directory / "main.tex", directory / ".generated"
    if path.exists() and (not stamp.exists() or
                          hashlib.sha256(path.read_bytes()).hexdigest() != stamp.read_text().strip()):
        path = directory / "main_new.tex"  # main.tex was edited since it was made: don't overwrite it
        log(f"{directory / 'main.tex'} was edited: the new version is {path.name}")
    path.write_text(text)
    if path.name == "main.tex":
        stamp.write_text(hashlib.sha256(text.encode()).hexdigest())
    if journal == "psj":  # AASTeX 7.0.1 is not in every TeX installation yet: sent with the paper
        import shutil
        shutil.copy(Path(__file__).resolve().parent / "tex" / "aastex701.cls", directory / "aastex701.cls")
    if journal == "icarus":  # Elsevier wants the highlights as a separate file
        hs = highlights(n)
        for x in hs:
            if len(x) > HIGHLIGHT_MAX:
                log(f"highlight longer than {HIGHLIGHT_MAX} characters ({len(x)}): {x}")
        (directory / "highlights.txt").write_text("".join(f"- {x}\n" for x in hs))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="campaign directory")
    ap.add_argument("--journal", choices=sorted(JOURNALS), default="jrasc")
    ap.add_argument("--title", default=TITLE)
    ap.add_argument("-o", "--output", help="Markdown file (default OUT/paper/outline_<journal>.md); - for stdout")
    ap.add_argument("--overleaf", help="directory for the LaTeX version, main.tex with its figures in media/ "
                                       "(default OUT/paper/overleaf, or overleaf_<journal> for any but jrasc)")
    ap.add_argument("--no-tex", action="store_true", help="the Markdown outline only")
    ap.add_argument("--reviewed-only", action="store_true",
                    help="figures of the reviewed detections only (default: every catalogued one too)")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    if not (out / C.DB_NAME).exists():
        raise SystemExit(f"{out} has no {C.DB_NAME}: not a campaign directory")
    n = gather(out, True if a.reviewed_only else P.CATALOGUED)
    text = outline(n, a.journal, a.title)
    if a.output == "-":
        print(text)
    else:
        path = Path(a.output) if a.output else out / "paper" / f"outline_{a.journal}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"outline: {path}")
    if not a.no_tex:
        tex = write_tex(n, a.journal, a.title, text, Path(a.overleaf) if a.overleaf else
                        out / "paper" / ("overleaf" if a.journal == "jrasc" else f"overleaf_{a.journal}"))
        print(f"LaTeX: {tex} (figures in {tex.parent / 'media'})")


if __name__ == "__main__":
    main()
