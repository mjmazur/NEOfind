"""What the review page shows beside a detection's sheet: the flux in
each frame along the track (W3 and W4), and what else lies on the track.

A brightening in one frame has several possible causes. One is another
asteroid crossing the track: both bands brighten, because the other
asteroid is warm as well. Another is a static source or an artefact,
usually seen in W3 alone. ``frames`` gives the per-frame fluxes the
search measured, so these cases can be told apart. ``crossings`` lists
the other catalogued asteroids that pass within ``CROSS_ARCSEC`` of the
track in some frame, from the visit's ``known.json``. ``stars`` lists
the AllWISE sources detected in W3 or W4 near the track (IRSA, cached).

Blind review stays blind. An object close to the track in two or more
frames moves with it: that is the detection's own match (or near
match), so it is left out, as are the detection's own catalogue entry
and, for a decoy, the asteroid it was made from.
"""

from __future__ import annotations

import csv
import io
import json
import math
import threading
import urllib.parse
import urllib.request
from pathlib import Path

CROSS_ARCSEC = 15.0  # another catalogued asteroid this close in a frame: on the track (W4 PSF ~12")
STAR_ARCSEC = 12.0   # an AllWISE source this close to the track in a frame
STAR_SNR = 5.0       # detected in W3 or W4 at least this well
STAR_MAX_RADIUS = 0.5  # deg: a longer track is looked up frame by frame
STAR_MAX_FRAMES = 12   # at most this many lookups frame by frame
CACHE = "near_track.json"
TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
_irsa = threading.BoundedSemaphore(2)  # IRSA answers 503 to bursts
_lock = threading.Lock()


def _sep(ra1, de1, ra2, de2) -> float:
    """Angular separation in arcsec (small angles)."""
    dra = ((ra1 - ra2 + 180.0) % 360.0 - 180.0) * math.cos(math.radians((de1 + de2) / 2))
    return math.hypot(dra, de1 - de2) * 3600.0


def _ok(x) -> bool:
    return x is not None and x == x


def frames(d: dict) -> list:
    """Each frame on the track (in the image): time in hours from the
    first, W3 flux and error, W4 flux and error (None without W4), whether
    the search used it, and its z."""
    fs = [f for f in d.get("frames", []) if f.get("in_frame") and f.get("flux") is not None]
    if not fs:
        return []
    w4 = d.get("w4_phot") or {}
    f4, e4 = w4.get("frame_flux") or [], w4.get("frame_flux_err") or []
    t0 = fs[0]["mjd"]
    out = []
    for f in fs:
        k = f["frame"]
        out.append({"k": k, "t_h": round((f["mjd"] - t0) * 24.0, 3), "w3": f["flux"], "w3e": f.get("flux_err"),
                    "w4": f4[k] if k < len(f4) else None, "w4e": e4[k] if k < len(e4) else None,
                    "used": bool(f.get("used")), "z": f.get("z")})
    return out


def crossings(d: dict, known: dict, exclude=()) -> list:
    """The catalogued asteroids (``known.json``) other than the
    detection's own that pass within ``CROSS_ARCSEC`` of the track in
    exactly one frame: name, frame, separation in arcsec, V."""
    exclude = {str(x) for x in exclude if x is not None}
    on = [f for f in d.get("frames", []) if f.get("in_frame") and _ok(f.get("ra_deg"))]
    out = []
    for a in (known or {}).get("asteroids", []):
        if str(a.get("id")) in exclude:
            continue
        af = a.get("frames") or []
        close = []
        for f in on:
            k = f["frame"]
            g = af[k] if k < len(af) else None
            if not g or not _ok(g.get("ra_deg")) or not _ok(g.get("dec_deg")):
                continue
            s = _sep(g["ra_deg"], g["dec_deg"], f["ra_deg"], f["dec_deg"])
            if s < CROSS_ARCSEC:
                close.append((s, k))
        if len(close) == 1:  # two or more: it moves with the detection (its own match), not across it
            s, k = close[0]
            name = a.get("name") or a.get("id")
            if str(a.get("id")) != str(name) and str(a.get("id")).isdigit():
                name = f"({a['id']}) {name}"
            out.append({"name": name, "frame": k, "sep": round(s, 1),
                        "v": a.get("v_mag") if _ok(a.get("v_mag")) else None})
    return sorted(out, key=lambda x: x["sep"])


def _tap(query: str, timeout: float = 60.0) -> list:
    u = TAP + "?" + urllib.parse.urlencode({"QUERY": query, "FORMAT": "csv"})
    with _irsa:
        with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "NEOfind"}),
                                    timeout=timeout) as r:
            return list(csv.DictReader(io.StringIO(r.read().decode())))


def _allwise(ra, dec, radius_deg) -> list:
    return _tap("SELECT designation, ra, dec, w3mpro, w3snr, w4mpro, w4snr FROM allwise_p3as_psd WHERE "
                f"CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_deg:.5f})) = 1 "
                f"AND (w3snr >= {STAR_SNR} OR w4snr >= {STAR_SNR})")


def stars(d: dict, query=_allwise) -> list:
    """The AllWISE sources detected in W3 or W4 within ``STAR_ARCSEC`` of
    the track in some frame: designation, W3 and W4 magnitudes, the
    nearest frame and separation."""
    on = [f for f in d.get("frames", []) if f.get("in_frame") and _ok(f.get("ra_deg"))]
    if not on:
        return []
    mid = on[len(on) // 2]
    radius = max(_sep(f["ra_deg"], f["dec_deg"], mid["ra_deg"], mid["dec_deg"]) for f in on) / 3600.0
    radius += STAR_ARCSEC / 3600.0
    if radius <= STAR_MAX_RADIUS:
        rows = query(mid["ra_deg"], mid["dec_deg"], radius)
    else:  # a fast mover: frame by frame
        rows = []
        for f in on[:STAR_MAX_FRAMES]:
            rows += query(f["ra_deg"], f["dec_deg"], STAR_ARCSEC / 3600.0)
    out = {}
    for r in rows:
        ra, de = float(r["ra"]), float(r["dec"])
        s, k = min((_sep(ra, de, f["ra_deg"], f["dec_deg"]), f["frame"]) for f in on)
        if s >= STAR_ARCSEC:
            continue
        num = lambda x: float(x) if x not in (None, "") else None
        o = {"name": "AllWISE " + r["designation"], "frame": k, "sep": round(s, 1),
             "w3": num(r.get("w3mpro")), "w3snr": num(r.get("w3snr")),
             "w4": num(r.get("w4mpro")), "w4snr": num(r.get("w4snr"))}
        if o["name"] not in out or s < out[o["name"]]["sep"]:
            out[o["name"]] = o
    return sorted(out.values(), key=lambda x: x["sep"])


class NearTrack:
    """``info(d, known, exclude)`` for the review page, with the AllWISE
    lookups cached in ``OUT/near_track.json`` (keyed by the track).

    ``background``: a lookup not in the cache is started in a background
    thread and ``info`` answers at once with ``stars_pending`` (IRSA's TAP
    can take a minute or more, and a request held that long blocks the
    browser's few connections to the review page); asked again, it gives
    the stars once the lookup is done."""

    def __init__(self, out, query=_allwise, background=False):
        self.path = Path(out) / CACHE
        self.query = query
        self.background = background
        self._pending, self._errors = set(), {}
        self._pool = None
        try:
            self.cache = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.cache = {}

    @staticmethod
    def key(d: dict) -> str:
        on = [f for f in d.get("frames", []) if f.get("in_frame") and _ok(f.get("ra_deg"))]
        return ";".join(f"{f['ra_deg']:.4f},{f['dec_deg']:.4f}" for f in on)

    def stars(self, d: dict):
        """(stars, error): the cached lookup, or a new one (in the background:
        (None, "pending") while it runs, then its error once if it failed)."""
        k = self.key(d)
        with _lock:
            if k in self.cache:
                return self.cache[k], None
            if self.background:
                if k in self._errors:
                    return None, self._errors.pop(k)
                if k not in self._pending:
                    if self._pool is None:
                        from concurrent.futures import ThreadPoolExecutor
                        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="allwise")
                    self._pending.add(k)
                    self._pool.submit(self._look_up, k, d)
                return None, "pending"
        return self._look_up(k, d)

    def _look_up(self, k: str, d: dict):
        try:
            s = stars(d, self.query)
        except Exception as e:  # no network, or IRSA busy: asked again next time
            with _lock:
                self._pending.discard(k)
                if self.background:
                    self._errors[k] = f"{type(e).__name__}"
            return None, f"{type(e).__name__}"
        with _lock:
            self._pending.discard(k)
            self.cache[k] = s
            tmp = self.path.with_name(self.path.name + f".{threading.get_ident()}.part")
            tmp.write_text(json.dumps(self.cache))
            tmp.replace(self.path)
        return s, None

    def info(self, d: dict, known: dict, exclude=()) -> dict:
        s, err = self.stars(d)
        w4 = d.get("w4_phot") or {}
        snr = w4["flux"] / w4["flux_err"] if _ok(w4.get("flux")) and w4.get("flux_err") else None
        pending = err == "pending"
        return {"frames": frames(d), "w4_snr": None if snr is None else round(snr, 1), "crossing": crossings(d, known, exclude), "stars": s,
                "stars_error": None if pending else err, "stars_pending": pending,
                "cross_arcsec": CROSS_ARCSEC, "star_arcsec": STAR_ARCSEC}
