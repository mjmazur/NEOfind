"""Find WISE/NEOWISE single-exposure (L1b) frames covering a sky position via
IRSA's Image Server (IBE), and group them into visits.

IBE metadata tables (one per mission phase):

    allsky      wise/allsky/4band_p1bm_frm       2010-01 .. 2010-08  W1-W4
    cryo_3band  wise/cryo_3band/3band_p1bm_frm   2010-08 .. 2010-09  W1-W3
    postcryo    wise/postcryo/2band_p1bm_frm     2010-09 .. 2011-02  W1-W2
    neowiser    wise/neowiser/p1bm_frm           2013-12 .. 2024-08  W1-W2

A point near the ecliptic is seen on ~12 consecutive orbits (95 min apart)
every ~6 months; such a run of orbits is a *visit*, the unit the detector
searches. Successive frames along one scan overlap slightly, so one orbit
can contribute two frames to a position; ``one_per_orbit`` keeps the frame
whose center is nearest the target.
"""

import contextlib
import csv
import io
import math
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from dataclasses import dataclass, asdict
from typing import List, Optional, Sequence

IBE = "https://irsa.ipac.caltech.edu/ibe"
TABLES = {
    "allsky": "wise/allsky/4band_p1bm_frm",
    "cryo_3band": "wise/cryo_3band/3band_p1bm_frm",
    "postcryo": "wise/postcryo/2band_p1bm_frm",
    "neowiser": "wise/neowiser/p1bm_frm",
}
# Default mission phases per band: NEOWISE-R for W1/W2; the 4-band
# cryogenic survey (2010-01-07 .. 2010-08-06) is the only one with W4 and,
# with the 3-band phase after it, the only one with W3.
DEFAULT_TABLES = {1: ("neowiser",), 2: ("neowiser",), 3: ("allsky",), 4: ("allsky",)}
ORBIT_DAYS = 94.8 / 1440.0
USER_AGENT = "NEOfind/0.3 (moving-object search)"


@dataclass
class FrameInfo:
    table: str  # key of TABLES
    scan_id: str
    scangrp: str
    frame_num: int
    band: int
    mjd: float  # mid-exposure
    ra: float  # frame center
    dec: float
    magzp: float
    qual_frame: int
    moon_sep: float
    saa_sep: float
    corners: tuple = ()  # ((ra, dec) x 4) footprint

    @property
    def frame_id(self) -> str:
        return f"{self.scan_id}{self.frame_num:03d}"

    def url(self, kind: str) -> str:
        """Data URL of the ``int``, ``unc`` or ``msk`` image."""
        ext = ".fits" if kind == "int" else ".fits.gz"
        return (f"{IBE}/data/{TABLES[self.table]}/{self.scangrp}/{self.scan_id}/"
                f"{self.frame_num:03d}/{self.frame_id}-w{self.band}-{kind}-1b{ext}")

    def filename(self, kind: str) -> str:
        return self.url(kind).rsplit("/", 1)[1]

    def to_dict(self) -> dict:
        return asdict(self)


class Limiter:
    """A shared, adaptive cap on the requests in flight to one server.

    IRSA turns requests away at once (HTTP 503 in ~0.2 s) when too many
    arrive together: a front-end limit, not a slow server. Retrying each
    refused file with a long backoff wastes minutes per visit and keeps
    hitting the limit. Instead every thread asks this limiter for a slot,
    and the number of slots adapts (additive increase, multiplicative
    decrease, as TCP does): each success adds ``grow``/limit (one slot per
    1/``grow`` rounds of requests: slow, so the limit stays a little under
    the server's and few requests are refused), each refusal cuts it by ``cut`` (at most once
    per ``cooldown`` seconds, so a burst of refusals from requests already
    in flight counts once). The limit stays within [``lo``, ``hi``]."""

    def __init__(self, start: float = 6.0, lo: float = 1.0, hi: float = 12.0, cut: float = 0.7,
                 cooldown: float = 2.0, grow: float = 0.2):
        self.limit, self.lo, self.hi, self.cut, self.cooldown = float(start), lo, hi, cut, cooldown
        self.grow = grow
        self.cv = threading.Condition()
        self.in_flight = 0
        self.peak = 0
        self.last_cut = 0.0
        self.requests = self.refused = 0
        self.wait_s = 0.0

    @contextlib.contextmanager
    def slot(self):
        t = time.monotonic()
        with self.cv:
            while self.in_flight >= max(1, int(self.limit)):
                self.cv.wait(1.0)
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            self.requests += 1
            self.wait_s += time.monotonic() - t
        try:
            yield
        finally:
            with self.cv:
                self.in_flight -= 1
                self.cv.notify_all()

    def success(self) -> None:
        with self.cv:
            self.limit = min(self.hi, self.limit + self.grow / self.limit)
            self.cv.notify_all()

    def busy(self) -> None:
        with self.cv:
            self.refused += 1
            now = time.monotonic()
            if now - self.last_cut >= self.cooldown:
                self.limit = max(self.lo, self.limit * self.cut)
                self.last_cut = now

    def snapshot(self) -> dict:
        with self.cv:
            return {"requests": self.requests, "refused": self.refused, "limit": round(self.limit, 1),
                    "in_flight": self.in_flight, "peak": self.peak, "wait_s": round(self.wait_s, 1)}


# Every request to IRSA in this process shares one limiter: at most 12 at
# once (3 fetchers x 4 connections, the most ever approved), starting at 6.
IRSA = Limiter(start=6.0, lo=1.0, hi=12.0)
BUSY_TRIES = 60  # a refused (429/503) request is retried this many times ...
BUSY_PAUSE_MAX = 15.0  # ... after a jittered pause growing to at most this (s); ~10 min in all


def _limiter_for(url: str) -> Optional[Limiter]:
    return IRSA if urllib.parse.urlsplit(url).hostname == "irsa.ipac.caltech.edu" else None


def http_get(url: str, timeout: float = 120.0, retries: int = 6) -> bytes:
    """GET with retries. Requests to IRSA go through the shared ``IRSA``
    limiter; a refusal (429/503: too many requests at once) is retried up
    to ``BUSY_TRIES`` times after a short jittered pause (or the server's
    Retry-After), while the limiter lowers the number in flight. Other
    failures (5xx, timeouts) are retried ``retries`` times with exponential
    backoff."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    lim = _limiter_for(url)
    attempt = busy = 0
    while True:
        try:
            with lim.slot() if lim else contextlib.nullcontext():
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    data = r.read()
            if lim:
                lim.success()
            return data
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and lim is not None:
                lim.busy()
                busy += 1
                if busy >= BUSY_TRIES:
                    raise RuntimeError(f"GET {url} failed: {e} ({busy} times)") from e
                try:
                    pause = min(60.0, float(e.headers.get("Retry-After") or ""))
                except (TypeError, ValueError):
                    pause = min(BUSY_PAUSE_MAX, 1.0 * 1.5 ** min(busy, 10))
                time.sleep(pause * random.uniform(0.5, 1.5))
                continue
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise RuntimeError(f"GET {url} failed: {e}") from e
            if e.code == 500 and b"does not overlap" in (e.read() or b""):
                raise RuntimeError(f"GET {url} failed: cutout does not overlap image") from e
        except Exception as e:  # URLError, socket timeout, ...
            if attempt == retries - 1:
                raise RuntimeError(f"GET {url} failed: {e}") from e
        time.sleep(3.0 * 2 ** attempt)
        attempt += 1


def search(ra: float, dec: float, band: int = 1, tables: Sequence[str] = ("neowiser",),
           mjd_min: Optional[float] = None, mjd_max: Optional[float] = None,
           min_qual: int = 1, size_deg: float = 0.0,
           min_overlap: float = 0.1) -> List[FrameInfo]:
    """Frames of ``band`` whose footprint contains (ra, dec) or, with
    ``size_deg`` > 0, covers at least ``min_overlap`` of that square around
    it; sorted by time."""
    where = [f"band={int(band)}", f"qual_frame>={int(min_qual)}"]
    if mjd_min is not None:
        where.append(f"mjd_obs>={mjd_min}")
    if mjd_max is not None:
        where.append(f"mjd_obs<={mjd_max}")
    out = []
    for t in tables:
        params = {"POS": f"{ra},{dec}", "ct": "csv", "where": " and ".join(where)}
        if size_deg > 0:
            params.update(SIZE=f"{size_deg}", INTERSECT="OVERLAPS")
        q = urllib.parse.urlencode(params)
        text = http_get(f"{IBE}/search/{TABLES[t]}?{q}").decode()
        for row in csv.DictReader(io.StringIO(text)):
            out.append(FrameInfo(
                table=t, scan_id=row["scan_id"], scangrp=row["scangrp"],
                frame_num=int(row["frame_num"]), band=int(row["band"]),
                mjd=float(row["mjd_obs"]), ra=float(row["crval1"]), dec=float(row["crval2"]),
                magzp=float(row["magzp"]), qual_frame=int(row["qual_frame"]),
                moon_sep=float(row["moon_sep"] or "nan"), saa_sep=float(row["saa_sep"] or "nan"),
                corners=tuple((float(row[f"ra{i}"]), float(row[f"dec{i}"])) for i in range(1, 5))))
    if size_deg > 0:  # IBE's OVERLAPS is generous; keep frames that really overlap
        out = [f for f in out if overlap_fraction(f, ra, dec, size_deg) >= min_overlap]
    return sorted(out, key=lambda f: f.mjd)


def _sep_deg(ra1, dec1, ra2, dec2) -> float:
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _tangent(ra, dec, ra0, dec0):
    """Gnomonic projection about (ra0, dec0), degrees."""
    r, d, r0, d0 = (np.radians(np.asarray(v, float)) for v in (ra, dec, ra0, dec0))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(r - r0)
    xi = np.cos(d) * np.sin(r - r0) / c
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(r - r0)) / c
    return np.degrees(xi), np.degrees(eta)


def overlap_fraction(f: FrameInfo, ra: float, dec: float, size_deg: float, n: int = 24) -> float:
    """Fraction of the square region (side ``size_deg`` about ra, dec) that
    the frame's footprint covers, by sampling."""
    cx, cy = _tangent([c[0] for c in f.corners], [c[1] for c in f.corners], ra, dec)
    g = (np.arange(n) + 0.5) / n * size_deg - size_deg / 2
    px, py = (a.ravel() for a in np.meshgrid(g, g))
    # Inside a convex polygon: same sign of the cross product on every edge.
    sides = []
    for i in range(4):
        x0, y0, x1, y1 = cx[i], cy[i], cx[(i + 1) % 4], cy[(i + 1) % 4]
        sides.append((x1 - x0) * (py - y0) - (y1 - y0) * (px - x0))
    sides = np.array(sides)
    inside = (sides >= 0).all(axis=0) | (sides <= 0).all(axis=0)
    return float(inside.mean())


def one_per_orbit(frames: List[FrameInfo], ra: float, dec: float) -> List[FrameInfo]:
    """Of frames taken within the same orbit pass (< 0.3 orbit apart), keep
    the one centered nearest (ra, dec)."""
    out: List[FrameInfo] = []
    for f in frames:
        if out and f.mjd - out[-1].mjd < 0.3 * ORBIT_DAYS:
            if _sep_deg(f.ra, f.dec, ra, dec) < _sep_deg(out[-1].ra, out[-1].dec, ra, dec):
                out[-1] = f
            continue
        out.append(f)
    return out


def group_visits(frames: List[FrameInfo], gap_days: float = 0.5,
                 max_span_days: Optional[float] = None) -> List[List[FrameInfo]]:
    """Split a time-sorted frame list at gaps > ``gap_days``; optionally cut
    long visits (high ecliptic latitude) into consecutive pieces no longer
    than ``max_span_days`` (the detector assumes linear motion)."""
    visits: List[List[FrameInfo]] = []
    for f in frames:
        if (not visits or f.mjd - visits[-1][-1].mjd > gap_days
                or (max_span_days is not None and f.mjd - visits[-1][0].mjd > max_span_days)):
            visits.append([])
        visits[-1].append(f)
    return visits
