"""Precoveries: catalogued asteroids the campaign saw in 2010 before the
earliest observation the Minor Planet Center has of them.

Most pre-discovery detections add nothing: an asteroid "discovered" in
2015 has usually been linked to older observations since, often WISE's
own 2010 detections, and a well-observed orbit already puts its 2010
position to ~0.1", better than one WISE track (~0.5"). What can help is a
position earlier than everything on record, of an asteroid whose 2010
position is uncertain. For each catalogued detection, and each one near
a catalogued asteroid's prediction but off it (``near-known``: what an
uncertain prediction looks like), this module asks:

1. JPL's Small-Body Database, in one bulk query (no designations sent):
   the record's first and last observation and condition code, for every
   asteroid first seen after WISE began or with condition code >= 3. A
   detection goes on only if its object is in that list and either the
   record starts after the detection or the orbit is poor.
2. The MPC's observations of the object (``get-obs``, the designation
   only): is any of the detection's exposures already reported (C51
   within 2 s), and does the record start after it?
3. JPL Horizons, from WISE (``500@-163``) at each of the detection's frame
   times (designation and times only): the predicted position and its 3
   sigma. The identification is *verified* when that 3 sigma is under
   ``VERIFY_MAX_ARCSEC`` and the track is within max(3 sigma, 5"); it is
   *inconsistent* beyond that; otherwise only SkyBoT's match (the track
   within 2 px of its predicted path in every frame, median) identifies
   it -- JPL's orbit can lag the MPC's (on 13 Nov 2026, four of the
   campaign's short-arc asteroids had JPL arcs of 10-27 days and MPC
   records of 6-11 years).

``precovery.json`` keeps each detection's answers. A detection is a
precovery to report when it was confirmed (or likely) at review, none of
its exposures is in the MPC's record, it is earlier than the record, the
identification is verified (or SkyBoT-only, if asked for), its frames'
spacecraft positions were saved (the orbit step), and (unless all are
asked for) it improves the orbit: JPL's 3 sigma there at least
``ADDS_MIN_SIGMA3``."""
from __future__ import annotations

import json
import math
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

SBDB_QUERY = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api"
MPC_OBS = "https://data.minorplanetcenter.net/api/get-obs"
NAME = "precovery.json"
JPL_NAME = "precovery_jpl.json"
WISE_START = "2009-12-14"
POOR_CC = 3
VERIFY_MAX_ARCSEC = 60.0
MATCH_MIN_ARCSEC = 5.0
SAME_EXPOSURE_S = 2.0
# Horizons' 3 sigma at the detection from which it improves the orbit: our
# track positions scatter ~0.75" along and ~1.0" across the motion per
# frame (213 detections of well-observed asteroids, 13 Nov 2026), so a
# track of ~10 frames places the asteroid to ~0.3-0.4"; a prediction
# better than that (1 sigma < 0.5") gains little from it.
ADDS_MIN_SIGMA3 = 1.5
UA = {"User-Agent": "NEOfind"}


def designation(known_name: str) -> str:
    """"1079" from "Mimosa (1079)", "2025 EF12" from "2025 EF12"."""
    m = re.search(r"\((\d+)\)$", known_name.strip())
    return m.group(1) if m else known_name.strip()


def near_name(near: str) -> str:
    """"2026 AW11" from a near-known detection's "2026 AW11 5.6\"" (the name, then the offset)."""
    return re.sub(r'\s+[\d.]+"$', "", (near or "").strip())


def _mjd(date: str) -> float:
    """MJD of a JPL record date; an unknown month or day ("2015-??-??") taken as the earliest."""
    return (datetime.strptime(date[:10].replace("??", "01"), "%Y-%m-%d") - datetime(1858, 11, 17)).days


def _get_json(url, data=None, method=None, timeout=120):
    req = urllib.request.Request(url, data=data, method=method,
                                 headers=dict(UA, **({"Content-Type": "application/json"} if data else {})))
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def jpl_arcs(out, refresh: bool = False, log=print) -> dict:
    """{designation: {first, last, cc, arc_days, n_obs}} from JPL for every
    asteroid first observed after WISE began or with condition code >=
    ``POOR_CC``: one bulk query (no designations sent), cached."""
    p = Path(out) / JPL_NAME
    if p.exists() and not refresh:
        return json.loads(p.read_text())["arcs"]
    q = {"fields": "pdes,first_obs,last_obs,condition_code,data_arc,n_obs_used", "sb-kind": "a",
         "sb-cdata": json.dumps({"OR": [f"first_obs|GT|{WISE_START}", f"condition_code|GE|{POOR_CC}"]})}
    d = _get_json(f"{SBDB_QUERY}?{urllib.parse.urlencode(q)}", timeout=600)
    arcs = {}
    for pdes, first, last, cc, arc, n in d["data"]:
        arcs[pdes] = {"first": first, "last": last, "cc": int(cc) if str(cc).isdigit() else cc,
                      "arc_days": int(arc) if arc and str(arc).isdigit() else None, "n_obs": n}
    p.write_text(json.dumps({"fetched": datetime.now(timezone.utc).isoformat(timespec="seconds"), "arcs": arcs}))
    log(f"precovery: JPL record of {len(arcs)} asteroids first seen after {WISE_START} or with condition code >= {POOR_CC}")
    return arcs


def mpc_observations(desig: str) -> list:
    """The MPC's observations of one object: [(obstime ISO, station)]."""
    body = json.dumps({"desigs": [desig], "output_format": ["ADES_DF"]}).encode()
    d = _get_json(MPC_OBS, data=body, method="GET")
    return sorted((o["obstime"], o["stn"]) for o in (d[0].get("ADES_DF") or []))


def horizons(desig: str, mjds: list) -> dict:
    """JPL Horizons from WISE at UTC ``mjds``: {"pos": [(ra, dec, 3sigma RA,
    3sigma Dec)] (deg, arcsec; NaN where unknown), "arc": the solution's arc}."""
    cmd = f"'{desig};'" if desig.isdigit() else f"'DES={desig};'"  # a number; a provisional designation
    q = {"format": "json", "COMMAND": cmd, "OBJ_DATA": "YES", "MAKE_EPHEM": "YES",
         "EPHEM_TYPE": "OBSERVER", "CENTER": "'500@-163'", "TLIST": " ".join(f"'{m:.6f}'" for m in mjds),
         "TLIST_TYPE": "MJD", "TIME_TYPE": "UT", "QUANTITIES": "'1,36'", "ANG_FORMAT": "DEG",
         "EXTRA_PREC": "YES", "CSV_FORMAT": "YES"}
    r = _get_json(f"{HORIZONS}?{urllib.parse.urlencode(q)}")["result"]
    if "$$SOE" not in r:
        raise RuntimeError(r.strip().splitlines()[-1] if r.strip() else "no ephemeris")
    num = lambda v: float("nan") if v.strip() in ("n.a.", "") else float(v)
    pos = []
    for ln in r.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines():
        p = ln.split(",")
        pos.append((num(p[3]), num(p[4]), num(p[5]), num(p[6])))
    m = re.search(r"# obs:\s*\d+\s*\(([^)]*)\)", r)
    return {"pos": pos, "arc": m.group(1).strip() if m else None}


def _positions(det: dict) -> list:
    """(mjd, ra, dec) of the track: the fitted astrometry with 3 or more
    positions, else the track's positions on its used frames."""
    a = [(o["mjd"], o["ra"], o["dec"]) for o in det.get("astrometry") or []]
    return a if len(a) >= 3 else [(f["mjd"], f["ra_deg"], f["dec_deg"]) for f in det["frames"] if f["used"]]


def _iso_mjd(iso: str) -> float:
    t = datetime.strptime(iso.rstrip("Z")[:23], "%Y-%m-%dT%H:%M:%S.%f" if "." in iso else "%Y-%m-%dT%H:%M:%S")
    return (t - datetime(1858, 11, 17)).total_seconds() / 86400.0


def has_spacecraft(det: dict, frames_meta: list) -> bool:
    """Whether every used frame's spacecraft position was saved (the orbit step)."""
    return all("erth2sc" in (frames_meta[f["frame"]] if f["frame"] < len(frames_meta) else {})
               for f in det["frames"] if f["used"])


def assess(row: dict, det: dict, frames_meta: list, mpc: list, hz: Optional[dict]) -> dict:
    """The answers for one detection (see the module's description)."""
    pts = _positions(det)
    c51 = [_iso_mjd(t) for t, s in mpc if s == "C51"]
    in_rec = sum(any(abs(c - p[0]) * 86400 < SAME_EXPOSURE_S for c in c51) for p in pts)
    first = _iso_mjd(mpc[0][0]) if mpc else None
    rec = {"id": row["id"], "visit_dir": row["visit_dir"], "det": row["det"], "name": row["known_name"],
           "desig": designation(row["known_name"]), "verdict": row["verdict"], "mjd": round(pts[0][0], 5),
           "n_pos": len(pts), "mpc": {"n": len(mpc), "first": mpc[0][0][:10] if mpc else None,
                                      "last": mpc[-1][0][:10] if mpc else None, "same_exposures": in_rec},
           "new": in_rec == 0, "earlier": first is None or pts[-1][0] < first,
           "spacecraft": has_spacecraft(det, frames_meta)}
    if hz is None:
        rec["ident"] = "unchecked"
        return rec
    offs, s3 = [], []
    for (t, ra, dec), (hra, hdec, sra, sdec) in zip(pts, hz["pos"]):
        offs.append(math.hypot((ra - hra) * math.cos(math.radians(dec)) * 3600, (dec - hdec) * 3600))
        s3.append(max(sra, sdec))
    offs.sort()
    off = offs[len(offs) // 2]
    sig = max(s3) if s3 and not any(math.isnan(x) for x in s3) else None
    rec["horizons"] = {"off_arcsec": round(off, 2), "sigma3_arcsec": None if sig is None else round(sig, 1),
                       "jpl_arc": hz.get("arc")}
    rec["adds"] = sig is None or sig >= ADDS_MIN_SIGMA3
    if sig is not None and off > max(sig, MATCH_MIN_ARCSEC):
        rec["ident"] = "inconsistent"
    elif sig is not None and sig <= VERIFY_MAX_ARCSEC:
        rec["ident"] = "verified"
    else:
        rec["ident"] = "skybot-only"
    return rec


def reportable(rec: dict, verdicts=("confirmed",), skybot_only: bool = False, all_: bool = False) -> bool:
    """Reviewed as ``verdicts``, new to the MPC and earlier than its record,
    identified, with spacecraft positions; and (unless ``all_``) improving
    the orbit: JPL's 2010 position no better than ``ADDS_MIN_SIGMA3``."""
    return (rec.get("verdict") in verdicts and rec["new"] and rec["earlier"] and rec["spacecraft"]
            and (rec["ident"] == "verified" or (skybot_only and rec["ident"] == "skybot-only"))
            and (all_ or rec.get("adds", True)))


def build(out, db=None, refresh_jpl: bool = False, recheck: bool = False, pause: float = 1.0, log=print) -> dict:
    """Check every catalogued detection whose object JPL lists as first
    seen after it, or with a poor orbit; ``OUT/precovery.json``."""
    from . import campaign as C
    out = Path(out)
    db = db or C.connect(out)
    arcs = jpl_arcs(out, refresh=refresh_jpl, log=log)
    p = out / NAME
    old = json.loads(p.read_text()).get("detections", {}) if p.exists() and not recheck else {}
    rows = [dict(r) for r in db.execute("SELECT id, visit_dir, det, t_ref, status, known_name, near, verdict "
                                        "FROM candidates WHERE (status='known' AND known_name != '') "
                                        "OR (status='near-known' AND near IS NOT NULL) ORDER BY id")]
    for r in rows:  # near a catalogued asteroid's prediction but off it: what a poor orbit does, so checked too
        if r["status"] == "near-known":
            r["known_name"] = near_name(r["near"])
    picked = []
    for r in rows:
        a = arcs.get(designation(r["known_name"]))
        if a and a["first"] and (r["t_ref"] < _mjd(a["first"]) or (isinstance(a["cc"], int) and a["cc"] >= POOR_CC)):
            picked.append((r, a))
    log(f"precovery: {len(picked)} catalogued detections of {len({designation(r['known_name']) for r, _ in picked})} "
        f"asteroids first seen after them or with condition code >= {POOR_CC}")
    mpc_cache, out_recs = {}, {}
    for r, a in picked:
        key = str(r["id"])
        if key in old:  # answers kept; the verdict, and the saved spacecraft positions, may have changed since
            try:
                doc = json.loads((Path(r["visit_dir"]) / "detections.json").read_text())
                sc = has_spacecraft(doc["detections"][r["det"]], doc.get("frames") or [])
            except (OSError, ValueError, IndexError, KeyError):
                sc = old[key]["spacecraft"]
            out_recs[key] = dict(old[key], verdict=r["verdict"], jpl=a, spacecraft=sc)
            continue
        des = designation(r["known_name"])
        try:
            doc = json.loads((Path(r["visit_dir"]) / "detections.json").read_text())
            det = doc["detections"][r["det"]]
            if des not in mpc_cache:
                mpc_cache[des] = mpc_observations(des)
                time.sleep(pause)
            hz = horizons(des, [t for t, _, _ in _positions(det)])
            time.sleep(pause)
            rec = assess(r, det, doc.get("frames") or [], mpc_cache[des], hz)
        except Exception as e:  # one object's failure costs only its answers; asked again next time
            log(f"precovery: {des} (#{r['id']}): {e!r}")
            continue
        rec["jpl"] = a
        rec["checked"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        out_recs[key] = rec
    tmp = p.with_suffix(".json.part")
    tmp.write_text(json.dumps({"detections": out_recs}, indent=1))
    tmp.replace(p)
    n = {k: sum(1 for x in out_recs.values() if x.get("ident") == k) for k in ("verified", "skybot-only", "inconsistent")}
    log(f"precovery: {len(out_recs)} checked; earlier than the MPC's record and not in it: "
        f"{sum(x['new'] and x['earlier'] for x in out_recs.values())}; identification {n}")
    return out_recs


def load(out) -> dict:
    p = Path(out) / NAME
    return json.loads(p.read_text()).get("detections", {}) if p.exists() else {}


def ades_headers(frames_meta: list) -> list:
    """Stand-ins for the frames' FITS headers from what the orbit step saved
    (``erth2sc``): enough for ``neodetect.report.ades_rows`` once the FITS
    are gone."""
    out = []
    for fm in frames_meta:
        h = {"TELESCOP": "WISE", "BAND": str(fm.get("band", "3"))}
        if "erth2sc" in fm:
            h.update(ERTH2SCX=fm["erth2sc"][0], ERTH2SCY=fm["erth2sc"][1], ERTH2SCZ=fm["erth2sc"][2])
        out.append(h)
    return out
