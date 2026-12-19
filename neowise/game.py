"""Score and reveal for the review page (``neowise.reviewer``), and an off switch.

Three things, all after the verdict so the review stays blind:

* **Reveal.** Each verdict in the To review tab is answered with what the
  detection was: which catalogued asteroid, a precovery (and what it adds
  to that asteroid's record, from ``precovery.json``), or nothing
  catalogued (a possible discovery).
* **Test cards and accuracy.** Catalogued asteroids in the queue are tests
  whose answer is "real": confirming them (or calling them likely) is right.
  Now and then a decoy comes up: a catalogued asteroid's track with its
  motion reversed, so the cutouts follow the wrong path and nothing
  moves with them; discarding it is right. The page shows how often each
  kind is answered right: the reviewer's measured accuracy.
* **Points.** For every card, by what it was worth to the search (more for
  a possible discovery, a precovery that improves an orbit, or an object
  found several times), whatever the verdict, plus a bonus for a test
  answered right. Never for confirming as such.

Everything lives in ``OUT/game/``: ``settings.json`` (on or off),
``game.sqlite`` (one row per scored card, with the reviewer's initials,
the decoys) and the decoys' sheets. The score and accuracy shown are the
reviewer's own (``stats``); ``by_reviewer`` has everyone's. Decoys never reach the campaign database, the visits'
``review.json``, ``confirmed.csv`` or the MPC export. Off: no decoys in the
queue, no reveal and nothing recorded; the points so far are kept.
"""

import json
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

DIR = "game"
POOL = 3  # decoys ready at a time
FIRST, EVERY = 12, 20  # where decoys go in the queue: the 12th card, then every 20th
DECOY_MIN_RATE = 0.05  # deg/day: reversed, the track is >~80" off the asteroid within a few hours
POINTS = {"known": 1, "near-known": 2, "suspect": 5}  # by what the card was
PER_COPY = 1  # each other search that found the same object
PRECOVERY = {True: 10, False: 3}  # a precovery that improves the orbit, or barely
TEST_BONUS = {"known": 1, "decoy": 3}  # a test answered right
REAL = ("confirmed", "likely")
RECENT = 50  # the "lately" accuracy: the last this many of each kind
DISC_TTL = 60  # s: how long the discovery cache read is reused

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
  cid INTEGER PRIMARY KEY,   -- the candidate (or -decoy id)
  at TEXT, verdict TEXT, kind TEXT, points INTEGER,
  test INTEGER, correct INTEGER, reveal TEXT);
CREATE TABLE IF NOT EXISTS decoys (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  src INTEGER, row TEXT, sheet TEXT, made TEXT, answered TEXT);
"""


def connect(path) -> sqlite3.Connection:
    gdb = sqlite3.connect(str(path), check_same_thread=False)
    gdb.row_factory = sqlite3.Row
    gdb.executescript(SCHEMA)
    if "reviewer" not in {r[1] for r in gdb.execute("PRAGMA table_info(events)")}:  # added with several reviewers
        gdb.execute("ALTER TABLE events ADD COLUMN reviewer TEXT")
        gdb.commit()
    return gdb


class Game:
    def __init__(self, out, db, lock, log=print):
        self.out = Path(out)
        self.dir = self.out / DIR
        self.dir.mkdir(exist_ok=True)
        self.cdb, self.clock = db, lock  # the campaign's, read only here
        self.gdb = connect(self.dir / "game.sqlite")
        self.glock = threading.RLock()
        self.log = log
        self._filling = None
        self._disc = (0.0, {})

    # ---- the switch
    @property
    def enabled(self) -> bool:
        p = self.dir / "settings.json"
        try:
            return bool(json.loads(p.read_text()).get("enabled", True))
        except (OSError, ValueError):
            return True

    def set_enabled(self, on: bool) -> dict:
        (self.dir / "settings.json").write_text(json.dumps({"enabled": bool(on)}))
        if on:
            self.fill_pool()
        return self.stats()

    # ---- decoys
    def pool(self) -> list:
        with self.glock:
            return [dict(r) for r in self.gdb.execute(
                "SELECT * FROM decoys WHERE answered IS NULL AND sheet IS NOT NULL ORDER BY id")]

    def fill_pool(self, background=True):
        """Make decoys until ``POOL`` are waiting (in a thread: each loads a visit's images)."""
        if not self.enabled or (self._filling and self._filling.is_alive()):
            return
        if len(self.pool()) >= POOL:
            return
        if not background:
            return self._fill()
        self._filling = threading.Thread(target=self._fill, daemon=True)
        self._filling.start()

    def _fill(self):
        tried = 0
        while len(self.pool()) < POOL and tried < 40:
            tried += 1
            try:
                if not self.make_decoy():
                    return
            except Exception as e:  # a bad visit: try another
                self.log(f"game: decoy failed: {type(e).__name__}: {e}")

    def _sources(self, n=60) -> list:
        with self.clock:
            rows = self.cdb.execute(
                "SELECT id, visit_dir, det, w4_score, score, n_frames, ra, dec, t_ref, rate, pa, mag, "
                "NULLIF(arc_arcsec, -1) arc_arcsec, NULLIF(span_hours, -1) span_hours FROM candidates "
                "WHERE status='known' AND rate >= ? AND n_frames >= 5 ORDER BY RANDOM() LIMIT ?",
                (DECOY_MIN_RATE, n)).fetchall()
        with self.glock:
            used = {r[0] for r in self.gdb.execute("SELECT src FROM decoys")}
        return [dict(r) for r in rows if r["id"] not in used]

    def make_decoy(self) -> bool:
        """One decoy from a catalogued asteroid whose visit still has its
        images: its track mirrored about the middle epoch (motion reversed),
        so the cutouts are centred where the asteroid isn't except near
        that epoch. False: no visit with images to make one from."""
        from neodetect.cli import _review_frames
        from neodetect.review import companion_frames, write_sheet
        for src in self._sources():
            vdir = Path(src["visit_dir"])
            try:
                doc = json.loads((vdir / "detections.json").read_text())
            except (OSError, ValueError):
                continue
            paths = [f["path"] for f in doc.get("frames", [])]
            if not paths or not all(Path(p).exists() for p in paths):
                continue
            d = mirror(doc["detections"][src["det"]])
            seq = _review_frames(doc, vdir)
            if not on_images(d, seq.frames):  # reversed, the track runs off the images
                continue
            with self.glock, self.gdb:
                cur = self.gdb.execute("INSERT INTO decoys (src, made) VALUES (?, ?)", (src["id"], _now()))
            did = cur.lastrowid
            dets = list(doc["detections"])
            dets[src["det"]] = d
            sheet = self.dir / "decoys" / f"d{did:05d}.png"
            write_sheet(seq.frames, dict(doc, detections=dets), src["det"], sheet, blind=True,
                        w4_frames=companion_frames(doc, vdir))  # like the real cards' sheets
            row = dict(src, id=-did, pa=d["pa_deg"], n_frames=d["n_frames_used"], verdict=None, note=None, reviewed=None, grp=None,
                       copies=[], decoy=True, sheet_url=f"/game/sheet/{did}.png",
                       in_frame=[bool(f.get("in_frame")) for f in d["frames"]])
            with self.glock, self.gdb:
                self.gdb.execute("UPDATE decoys SET row=?, sheet=? WHERE id=?", (json.dumps(row), str(sheet), did))
            self.log(f"game: decoy {did} from candidate {src['id']}")
            return True
        return False

    def track(self, did: int):
        """(detection, visit dir, ids to leave out) for decoy ``did``: the
        source's track mirrored, with the frames its sheet shows (for the
        flux strip and the near-track line on the review page). The source
        asteroid is left out of what crosses it (it passes the middle)."""
        with self.glock:
            r = self.gdb.execute("SELECT src, row FROM decoys WHERE id=?", (did,)).fetchone()
        if r is None or not r["row"]:
            raise KeyError(-did)
        row = json.loads(r["row"])
        vdir = Path(row["visit_dir"])
        doc = json.loads((vdir / "detections.json").read_text())
        src = doc["detections"][row["det"]]
        d = mirror(src)
        flags = row.get("in_frame")
        if flags is None:  # made before the flags were kept: as on its sheet
            from neodetect.cli import _review_frames
            on_images(d, _review_frames(doc, vdir).frames)
            row["in_frame"] = [bool(f.get("in_frame")) for f in d["frames"]]
            with self.glock, self.gdb:
                self.gdb.execute("UPDATE decoys SET row=? WHERE id=?", (json.dumps(row), did))
        else:
            for f, on in zip(d["frames"], flags):
                if not on:
                    f["in_frame"] = f["covered"] = f["used"] = False
        return d, vdir, [src.get("known_id"), (src.get("near_known") or {}).get("id")]

    def sheet(self, did: int):
        with self.glock:
            r = self.gdb.execute("SELECT sheet FROM decoys WHERE id=?", (did,)).fetchone()
        p = Path(r[0]) if r and r[0] else None
        return p.read_bytes() if p and p.exists() else None

    def interleave(self, rows: list) -> list:
        """The To review list with the waiting decoys in it (none when off)."""
        if not self.enabled:
            return rows
        self.fill_pool()
        out = list(rows)
        for k, dc in enumerate(self.pool()):
            pos = FIRST + EVERY * k
            if pos > len(out):
                break
            out.insert(pos, json.loads(dc["row"]))
        return out

    # ---- verdicts
    def on_verdict(self, cid: int, verdict, before, ids: list, reviewer: str = "") -> dict:
        """Score ``reviewer``'s verdict and say what the card was.
        ``before``: its verdict until now (only a first verdict scores);
        ``ids``: it and its copies. Undo (``verdict`` None) takes the
        reviewer's points for them back."""
        self._who = reviewer or ""
        if verdict is None:
            with self.glock, self.gdb:
                self.gdb.executemany("DELETE FROM events WHERE cid=? AND COALESCE(reviewer, '')=?",
                                     [(i, self._who) for i in ids])
            return {"stats": self.stats(reviewer)}
        if not self.enabled or before is not None:
            return {}
        if cid < 0:
            return self._decoy(-cid, verdict)
        with self.clock:
            c = dict(self.cdb.execute("SELECT id, status, known_name, near, grp FROM candidates WHERE id=?",
                                      (cid,)).fetchone())
        kind = c["status"] if c["status"] in POINTS else "suspect"
        pts = POINTS[kind] + PER_COPY * (len(ids) - 1)
        lines, test, correct = [], kind == "known", None
        if kind == "known":
            title = c["known_name"] or "a catalogued asteroid"
            correct = verdict in REAL
            lines.append("A catalogued asteroid: a test card. " +
                         ("Right: it's real." if correct else "It's real, so discarding it was a miss."))
        elif kind == "near-known":
            title = f"Near {c['near'] or 'a catalogued asteroid'}"
            lines.append("Close to a catalogued asteroid's predicted place, but not on it: it, with a poor "
                         "prediction, or something else.")
        else:
            title = "Nothing catalogued here"
            lines.append("A possible discovery: it's in the Not catalogued tab." if verdict in REAL else
                         "Not a catalogued asteroid, and you discarded it.")
        if len(ids) > 1:
            lines.append(f"Found in {len(ids)} searches: one verdict for all, and all their positions go "
                         "into one orbit.")
        pre = self._precovery(ids)
        if pre and kind == "known":
            pts += PRECOVERY[bool(pre.get("adds"))]
            lines.append(precovery_line(pre))
        if kind == "known":
            info = self._discoveries().get(_number(c["known_name"]))
            if info and _wise(info):
                lines.append(f"WISE itself discovered it, on {info.get('date')}: in these same images.")
        if test and correct:
            pts += TEST_BONUS["known"]
        rev = {"title": title, "lines": lines, "points": pts, "test": test, "correct": correct,
               "kind": kind}
        self._record(cid, verdict, kind, pts, test, correct, rev)
        return {"reveal": rev, "stats": self.stats(reviewer)}

    def _decoy(self, did: int, verdict) -> dict:
        with self.glock:
            r = self.gdb.execute("SELECT src, row FROM decoys WHERE id=?", (did,)).fetchone()
        if r is None:
            raise KeyError(-did)
        with self.clock:
            s = self.cdb.execute("SELECT known_name FROM candidates WHERE id=?", (r["src"],)).fetchone()
        correct = verdict == "rejected"
        pts = 1 + (TEST_BONUS["decoy"] if correct else 0)
        name = (s and s["known_name"]) or "a catalogued asteroid"
        rev = {"title": "A decoy", "kind": "decoy", "test": True, "correct": correct, "points": pts,
               "lines": [f"A test card: {name}'s track with its motion reversed, so nothing moves along it. "
                         + ("Right to discard it." if correct else
                            "Nothing was there to confirm: the score on the sheet is the real asteroid's.")]}
        with self.glock, self.gdb:
            self.gdb.execute("UPDATE decoys SET answered=? WHERE id=?", (_now(), did))
        self._record(-did, verdict, "decoy", pts, True, correct, rev)
        self.fill_pool()
        return {"reveal": rev, "stats": self.stats(self._who)}

    def _record(self, cid, verdict, kind, pts, test, correct, rev):
        with self.glock, self.gdb:
            self.gdb.execute("INSERT OR REPLACE INTO events (cid, at, verdict, kind, points, test, correct, reveal, "
                             "reviewer) VALUES (?,?,?,?,?,?,?,?,?)",
                             (cid, _now(), verdict, kind, pts, int(test), None if correct is None else int(correct),
                              json.dumps(rev), getattr(self, "_who", "") or ""))

    def _precovery(self, ids):
        from . import precovery
        try:
            recs = precovery.load(self.out)
        except (OSError, ValueError):
            return None
        for i in ids:
            r = recs.get(str(i))
            if r and r.get("new") and r.get("earlier") and r.get("ident") != "inconsistent":
                return r
        return None

    def _discoveries(self) -> dict:
        """number -> SBDB discovery info (``plots.discovery_cache``), reread at most every ``DISC_TTL`` s."""
        from . import plots
        t, cache = self._disc
        if time.time() - t > DISC_TTL:
            cache = plots.discovery_cache(self.out)
            self._disc = (time.time(), cache)
        return cache

    def wise_share(self) -> dict:
        """Of the catalogued asteroids confirmed or called likely (each once):
        how many WISE itself discovered in 2010-11, of those with a credited discovery."""
        from . import plots
        t, share = getattr(self, "_wise", (0.0, None))
        if share is None or time.time() - t > DISC_TTL:  # ~1 s over tens of thousands: not on every poll
            cache = self._discoveries()
            with self.clock:
                share = plots.wise_share(self.cdb, cache)
            self._wise = (time.time(), share)
        return share

    # ---- the score
    def stats(self, reviewer: str = None) -> dict:
        """The score: ``reviewer``'s own, or everyone's (None)."""
        today = datetime.now().strftime("%Y-%m-%d")
        who, wa = ("COALESCE(reviewer, '')=?", (reviewer,)) if reviewer is not None else ("1", ())
        with self.glock:
            q = lambda s, *a: self.gdb.execute(s, a).fetchone()  # noqa: E731
            total, n = q(f"SELECT COALESCE(SUM(points), 0), COUNT(*) FROM events WHERE {who}", *wa)
            t_pts, t_n = q(f"SELECT COALESCE(SUM(points), 0), COUNT(*) FROM events WHERE at >= ? AND {who}",
                           today, *wa)
            acc = {}
            for k in ("known", "decoy"):
                right, of = q(f"SELECT COALESCE(SUM(correct), 0), COUNT(*) FROM events WHERE test=1 AND kind=? "
                              f"AND {who}", k, *wa)
                lr, lof = q("SELECT COALESCE(SUM(correct), 0), COUNT(*) FROM (SELECT correct FROM events "
                            f"WHERE test=1 AND kind=? AND {who} ORDER BY at DESC LIMIT ?)", k, *wa, RECENT)
                acc[k] = {"right": right, "of": of, "recent_right": lr, "recent_of": lof}
        return {"enabled": self.enabled, "points": total, "cards": n, "today_points": t_pts, "today_cards": t_n,
                "accuracy": acc, "decoys_ready": len(self.pool()), "wise": self.wise_share(), "reviewer": reviewer}

    def by_reviewer(self) -> dict:
        """initials -> points, cards and test-card accuracy."""
        out = {}
        with self.glock:
            for r in self.gdb.execute(
                    "SELECT COALESCE(reviewer, '') who, COALESCE(SUM(points), 0) pts, COUNT(*) n, "
                    "SUM(CASE WHEN test=1 AND kind='known' THEN correct END) kr, SUM(test=1 AND kind='known') kn, "
                    "SUM(CASE WHEN test=1 AND kind='decoy' THEN correct END) dr, SUM(test=1 AND kind='decoy') dn "
                    "FROM events GROUP BY who"):
                out[r["who"]] = {"points": r["pts"], "cards": r["n"],
                                 "known": {"right": r["kr"] or 0, "of": r["kn"] or 0},
                                 "decoy": {"right": r["dr"] or 0, "of": r["dn"] or 0}}
        return out


def mirror(d: dict) -> dict:
    """``d`` with its motion reversed: every frame's position reflected
    through the track's middle-epoch position."""
    m = json.loads(json.dumps(d))
    ra0, dec0 = d["ra_deg"], d["dec_deg"]
    for f in m["frames"]:
        dra = (f["ra_deg"] - ra0 + 180.0) % 360.0 - 180.0
        f["ra_deg"] = (ra0 - dra) % 360.0
        f["dec_deg"] = dec0 - (f["dec_deg"] - dec0)
    m["pa_deg"] = (d["pa_deg"] + 180.0) % 360.0
    return m


def on_images(d: dict, frames, margin: int = 20, min_frames: int = 5) -> bool:
    """Leave out (``in_frame`` False) the frames a decoy's track is off or
    near the edge of, as the search does for a real track: blank panels
    would give it away. False if fewer than ``min_frames`` used are left."""
    import numpy as np
    from neodetect.io import world2pix
    for f, fr in zip(d["frames"], frames):
        if not f.get("in_frame"):
            continue
        x, y = world2pix(fr.wcs, np.array([f["ra_deg"]]), np.array([f["dec_deg"]]))
        x, y = float(np.ravel(x)[0]), float(np.ravel(y)[0])
        h, w = fr.shape
        inside = margin <= x < w - margin and margin <= y < h - margin
        if inside:
            iy, ix = int(round(y)), int(round(x))
            inside = bool(np.isfinite(fr.data[iy - 2:iy + 3, ix - 2:ix + 3]).all())
        if not inside:
            f["in_frame"] = f["covered"] = f["used"] = False
    n = sum(f.get("in_frame") and f.get("used") for f in d["frames"])
    d["n_frames_used"] = d["n_frames_covered"] = n
    return n >= min_frames


def precovery_line(r: dict) -> str:
    first = r.get("mpc", {}).get("first") or ""
    try:
        yrs = (datetime.strptime(first[:10], "%Y-%m-%d") - datetime(1858, 11, 17)).days - r["mjd"]
        yrs = f"{yrs / 365.25:.1f} years "
    except (ValueError, KeyError, TypeError):
        yrs = ""
    s = f"A precovery: {yrs}before the MPC's first observation ({first[:10] or 'unknown'}), and not in its record."
    if r.get("adds"):
        s += " JPL's orbit doesn't pin down where it was in 2010, so your detection improves it."
    else:
        s += " JPL already knows where it was in 2010 to better than our track, so it adds little to the orbit."
    if r.get("ident") == "skybot-only":
        s += " (Identified by SkyBoT; Horizons couldn't check it.)"
    return s


def _number(known_name) -> str:
    from .plots import _known
    return _known(known_name)[0]


def _wise(info) -> bool:
    from .plots import wise_discovery
    return wise_discovery(info)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")

