"""Blind review page for a campaign's detections: ``neowise reviewer OUT``.

A small local web server (http://127.0.0.1:8765 by default) over
``OUT/campaign.sqlite``. Every detection, catalogued asteroid or not, comes
up in a random order with its blind cutout sheet (``campaign.BLIND_DIR``:
nothing from the catalogue on it), to confirm, call likely or discard.
The catalogue match is withheld from the To review tab, in the page and
the API alike; once a detection has a verdict, the other tabs show it
(which asteroid it is, or that it is not catalogued). Verdicts go
to the database and to the visit's ``review.json`` (``neodetect.review``,
so ``neodetect review --ades`` sees the confirmed ones too).
``OUT/confirmed.csv``, the final list (confirmed and likely, with the
catalogue match), is rewritten after every verdict. "Export for MPC"
writes the confirmed detections not catalogued (and, if asked, the likely
ones) as an ADES PSV file for submission, ``OUT/mpc/neofind_*.psv``, with
a CSV beside it naming each tracklet's detection (``export_mpc``). A
visit's W3 FITS files, whose headers this needs, are kept until all its
detections not catalogued have a verdict, and after that if one is
confirmed or likely. The Sky map and Plots tabs (``skymap``, ``plots``)
show the results. The page also shows the campaign's state and can
pause or resume it.

Several reviewers can share it: each gives their initials in their own
browser tab, and every verdict is kept with them (the ``reviews`` table;
``review.json`` and the exports name them too). The first verdict on a
detection takes it off everyone's list; a detection on someone's screen
is held for them (``CLAIM_S``) so another tab gets a different one. Two
verdicts given at about the same time are combined (``_combine``): a
confirmation wins, and if they differ the detection is "disputed" (its
own tab). The Reviewers tab, and the reviewer filter on the result tabs
and the sky map, show who found what.
"""

import csv
import json
import os
import re
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import campaign as C

BLIND = f"sheet LIKE '%/{C.BLIND_DIR}/%'"  # visits searched before the review was blind wait for theirs
VIEWS = {
    # one detection per object found more than once (``repeats``): its
    # strongest still waiting; none once any of them has a verdict
    "all": f"verdict IS NULL AND {BLIND} AND (grp IS NULL OR (id = (SELECT r.id FROM candidates r WHERE "
            f"r.grp=candidates.grp AND r.verdict IS NULL AND r.{BLIND} ORDER BY r.score DESC, r.id LIMIT 1) "
            f"AND NOT EXISTS (SELECT 1 FROM candidates r WHERE r.grp=candidates.grp AND r.verdict IS NOT NULL)))",
    "confirmed": "verdict='confirmed'",
    "likely": "verdict='likely'",
    "notcat": "verdict IN ('confirmed','likely') AND COALESCE(status, '') != 'known'",  # possible discoveries
    "rejected": "verdict='rejected'",
    "results": "verdict IS NOT NULL",
    "disputed": "disputed=1",  # reviewers disagree
}
VERDICTS = ("confirmed", "likely", "rejected")
CATALOGUED_LIKELY = "confirmed"  # what "likely" on a catalogued asteroid is recorded as
CSV_DELAY = 1.0  # s: the service rewrites confirmed.csv this long after a verdict, once for a burst
STATE_TTL = 15.0  # s: how long the counts in the status line and on the tabs are reused

AUTO_CONFIRM_SCORE = 35.0  # catalogued detections scoring above this, found on more than
AUTO_CONFIRM_FRAMES = 4  # this many frames, are confirmed without review (50, any frames, until 2026-12-10)
AUTO_CONFIRM_NOTE = f"auto: catalogued, score > {AUTO_CONFIRM_SCORE:g}, > {AUTO_CONFIRM_FRAMES} frames"
AUTO_DISCARD_P = 0.5  # uncatalogued detections waiting with P(real) below this are discarded without review
AUTO_DISCARD_NOTE = f"auto: P(real) < {AUTO_DISCARD_P:g}"  # (since 2026-12-14); undone if P(real) rises again
SHUFFLE = "(id * 2654435761) % 4294967296"  # a fixed random order, not grouped by visit or score
ORDER = {"all": SHUFFLE, "results": "reviewed DESC",
         "notcat": "COALESCE(p_real, -1) DESC, score DESC",  # possible discoveries: likeliest real first (``rank``)
         "likely": "COALESCE(p_real, -1) DESC, score DESC"}
BLIND_VIEWS = ("todo", "all")  # no catalogue match shown
FOUND = "(SELECT v.searched_at FROM visits v WHERE v.dir=candidates.visit_dir)"  # when the search found it
SORTS = {  # the page's "Order" menu (not in To review): key -> ORDER BY, highest / newest first
    "score": "score DESC, id",
    "p_real": "p_real IS NULL, p_real DESC, score DESC",
    "found": f"COALESCE({FOUND}, -1) DESC, id DESC",  # the subquery once a row: ~10x faster than twice
    "found_old": f"COALESCE({FOUND}, 1e18), id",
    "reviewed": "reviewed IS NULL, reviewed DESC",
    "reviewed_old": "reviewed IS NULL, reviewed",
    "observed": "t_ref",
    "rate": "rate DESC",
    "frames": "n_frames DESC, score DESC",
    "w4": "w4_score IS NULL, w4_score DESC",
    "bright": "mag IS NULL, mag",
}
BLIND_SORTS = ("score", "found", "found_old", "observed", "rate", "frames")  # All: nothing the blind view withholds
KNOWN_PER_UNKNOWN = 2  # "To review": the catalogued detections kept per one not catalogued
CLAIM_S = 600  # s: a detection on a reviewer's screen is held for them this long
RANK_EVERY = 300  # s: how often the result tabs score new detections with the ranking model
INITIALS = re.compile(r"[A-Z]{2,4}")


def initials(s) -> str:
    """A reviewer's initials, checked: 2 to 4 letters, upper case."""
    s = (s or "").strip().upper()
    if not INITIALS.fullmatch(s):
        raise ValueError("reviewer initials must be 2 to 4 letters")
    return s


def _pick(cid: int) -> float:
    """A fixed pseudo-random number in [0, 1) for a detection, unrelated
    to the queue's order (``SHUFFLE``): which catalogued ones "To review"
    keeps, spread evenly through the queue."""
    import hashlib
    return int.from_bytes(hashlib.blake2b(f"pick{cid}".encode(), digest_size=8).digest(), "big") / 2.0 ** 64
COLUMNS = ("id", "visit_dir", "det", "w4_score", "score", "n_frames", "ra", "dec",
           "t_ref", "rate", "pa", "mag", "verdict", "note", "reviewed",
           "NULLIF(arc_arcsec, -1) arc_arcsec", "NULLIF(span_hours, -1) span_hours", "grp", "reviewers", "disputed")
UNBLINDED = ("status", "near", "gate", "known_name", "p_real", "known_v")  # once there is a verdict: not in the blind views
MPC_DIR = "mpc"
MPC_SETTINGS = "mpc.json"
MPC_DEFAULTS = {"submitter": "", "institution": "", "observers": [], "measurers": [], "include_likely": False,
                "include_precoveries": True, "include_skybot_only": False, "include_all_precoveries": False,
                "comments": ["Archival WISE single-exposure (L1b) W3 and W4 images, 2010",
                             "Found by shift-and-stack, tracklets reviewed by eye"]}


def _chosen(q) -> object:
    """What the sky map, plots and report show, from the page's query:
    ``all=1`` every detection not discarded (``plots.ALL``), else confirmed
    and, with ``likely=1`` (the default), likely."""
    from .plots import ALL
    if q.get("all", ["0"])[0] == "1":
        return ALL
    return q.get("likely", ["1"])[0] == "1"


class Reviewer:
    def __init__(self, out):
        self.out = Path(out).resolve()
        if not (self.out / C.DB_NAME).exists():
            raise SystemExit(f"{self.out} has no {C.DB_NAME}: not a campaign directory")
        self.db = C.connect(self.out)
        self.lock = threading.RLock()
        self._disc_thread = None
        self.mpl_lock = threading.Lock()
        self._plot_lock = threading.Lock()
        self._plot_cache = {}
        self.claims = {}  # cid -> (initials, time.time()): on whose screen
        self.csv_background = False  # True (the service): confirmed.csv rewritten in a thread, not in the request
        self._csv_due = threading.Event()
        self._csv_thread = None
        self._near = None  # neartrack.NearTrack, made on first use
        self._det_cache, self._det_lock = {}, threading.Lock()
        self._counts = (0.0, None, None)  # (when, status summary, counts per tab): state() reuses them STATE_TTL s
        self._ranked = 0.0  # when detections found since the ranking model was made were last scored
        C.fill_known_names(self.db)
        C.fill_arcs(self.db)
        C.fill_variability(self.db)
        C.fill_known_v(self.db)
        from . import repeats
        with self.lock:
            repeats.assign(self.db)
        self.propagate_verdicts()
        self.confirm_catalogued_likely()
        self.confirm_strong_catalogued()
        from .game import Game
        self.game = Game(self.out, self.db, self.lock, log=lambda m: print(m, flush=True))
        self.game.fill_pool()

    def todo_ids(self) -> set:
        """"To review": of the detections waiting ("all"), every one not
        catalogued and exactly ``KNOWN_PER_UNKNOWN`` catalogued ones for
        each, the waiting ones with the lowest ``_pick`` (a fixed random
        draw). As the ones not catalogued get their verdicts, catalogued
        ones drop out (those picked last first); none
        are left once no uncatalogued one waits. They stay in "All".
        Possible precoveries (``precovery_ids``) are always kept."""
        with self.lock:
            rows = self.db.execute(f"SELECT id, status FROM candidates WHERE {VIEWS['all']}").fetchall()
        known = [r["id"] for r in rows if r["status"] == "known"]
        n_unknown = len(rows) - len(known)
        picked = sorted(known, key=_pick)[:KNOWN_PER_UNKNOWN * n_unknown]
        pre = self.precovery_ids()
        return ({r["id"] for r in rows if r["status"] != "known"} | set(picked)
                | {i for i in known if i in pre})

    def precovery_ids(self) -> set:
        """The catalogued detections that are possible precoveries
        (``precovery.json``: seen before the asteroid's first observation and
        not inconsistent with it): always in "To review"."""
        p = self.out / "precovery.json"
        try:
            mt = p.stat().st_mtime
        except OSError:
            return set()
        if getattr(self, "_pre", (None,))[0] != mt:
            from . import precovery
            try:
                recs = precovery.load(self.out)
            except (OSError, ValueError):
                recs = {}
            self._pre = (mt, {int(k) for k, r in recs.items()
                              if r.get("new") and r.get("earlier") and r.get("ident") != "inconsistent"})
        return self._pre[1]

    def candidates(self, view: str, reviewer: str = None, by: str = None, sort: str = None):
        """The detections in ``view``; the catalogue match in all but the
        blind views. ``reviewer``: who is asking (the blind views put the
        ones on another reviewer's screen last); ``by``: only those this
        reviewer judged (the other views), with every reviewer's verdict;
        ``sort``: a ``SORTS`` order instead of the view's own (not in To
        review; in All only ``BLIND_SORTS``)."""
        view = view if view in VIEWS or view == "todo" else "todo"
        self.propagate_verdicts()  # repeats found since their object was reviewed
        self.confirm_strong_catalogued()  # catalogued and strong: no review needed
        blind = view in BLIND_VIEWS
        if time.time() - self._ranked > RANK_EVERY:  # P(real) of detections found since
            self._ranked = time.time()
            if (self.out / "rank" / "model.json").exists():  # in the background: "To review" doesn't wait
                threading.Thread(target=self._rank_new, daemon=True).start()
            elif not blind:
                self._rank_new()
        cols = COLUMNS + (UNBLINDED if not blind else ())
        keep = self.todo_ids() if view == "todo" else None
        q = "all" if view == "todo" else view
        cond, args = VIEWS[q], ()
        if by and not blind:
            cond, args = f"({cond}) AND id IN (SELECT cid FROM reviews WHERE reviewer=?)", (by,)
        order = ORDER.get(q, "reviewed DESC")
        if sort in SORTS and view != "todo" and (not blind or sort in BLIND_SORTS):
            order = SORTS[sort]
        with self.lock:
            rows = self.db.execute(f"SELECT {', '.join(cols)} FROM candidates WHERE {cond} "
                                   f"ORDER BY {order}", args).fetchall()
            rows = [dict(r) for r in rows if keep is None or r["id"] in keep]
            if not blind:
                revs = {}
                for x in self.db.execute("SELECT cid, reviewer, verdict, note, at FROM reviews ORDER BY at"):
                    revs.setdefault(x["cid"], []).append(dict(x, cid=None))
                for r in rows:
                    r["reviews"] = [{k: v for k, v in x.items() if k != "cid"} for x in revs.get(r["id"], [])]
            grps = {r["grp"] for r in rows if r["grp"] is not None}
            copies = {}
            for g in grps:
                copies[g] = [dict(x) for x in self.db.execute(
                    "SELECT id, visit_dir, det, t_ref, score, n_frames, verdict FROM candidates WHERE grp=? ORDER BY t_ref",
                    (g,))]
        for r in rows:  # the other detections of the same object
            r["copies"] = [x for x in copies.get(r["grp"], []) if x["id"] != r["id"]]
        if blind and reviewer:  # those on someone else's screen last
            held = self.held_by_others(reviewer)
            rows = [r for r in rows if r["id"] not in held] + [r for r in rows if r["id"] in held]
        return self.game.interleave(rows) if blind else rows

    # ---- several reviewers
    def held_by_others(self, reviewer: str) -> set:
        now = time.time()
        with self.lock:
            return {c for c, (who, t) in self.claims.items() if who != reviewer and now - t < CLAIM_S}

    def claim(self, cid: int, reviewer: str) -> dict:
        """Hold detection ``cid`` for ``reviewer`` while it is on their
        screen (each reviewer holds one at a time). Not ok if it already
        has a verdict or another reviewer holds it: the page moves on."""
        if cid < 0:  # a decoy
            return {"ok": True}
        now = time.time()
        with self.lock:
            r = self.db.execute("SELECT verdict, reviewers FROM candidates WHERE id=?", (cid,)).fetchone()
            if r is None:
                raise KeyError(cid)
            if r["verdict"] is not None:
                return {"ok": False, "verdict": r["verdict"], "by": r["reviewers"] or ""}
            who = self.claims.get(cid)
            if who and who[0] != reviewer and now - who[1] < CLAIM_S:
                return {"ok": False, "by": who[0]}
            for c in [c for c, (w, _) in self.claims.items() if w == reviewer or now - _ >= CLAIM_S]:
                del self.claims[c]
            self.claims[cid] = (reviewer, now)
        return {"ok": True}

    def reviewers(self) -> dict:
        """Each reviewer's verdicts (counts, possible discoveries, the last
        30 days), their score and accuracy on the test cards, and how often
        two reviewers who judged the same detection agreed."""
        from datetime import date, timedelta
        days = [(date.today() - timedelta(days=k)).isoformat() for k in range(29, -1, -1)]
        out = {}
        with self.lock:
            for r in self.db.execute(
                    "SELECT v.reviewer, v.verdict, COUNT(*) n, SUM(COALESCE(c.status, '') != 'known') notcat, "
                    "MIN(v.at) first, MAX(v.at) last FROM reviews v JOIN candidates c ON c.id=v.cid "
                    "GROUP BY v.reviewer, v.verdict"):
                o = out.setdefault(r["reviewer"], {"reviewer": r["reviewer"], "confirmed": 0, "likely": 0,
                                                   "rejected": 0, "notcat": 0, "first": r["first"],
                                                   "last": r["last"], "per_day": {}})
                o[r["verdict"]] = r["n"]
                if r["verdict"] in ("confirmed", "likely"):
                    o["notcat"] += r["notcat"]
                o["first"], o["last"] = min(o["first"], r["first"]), max(o["last"], r["last"])
            for r in self.db.execute("SELECT reviewer, substr(at, 1, 10) d, COUNT(*) n FROM reviews "
                                     "WHERE at >= ? GROUP BY reviewer, d", (days[0],)):
                out[r["reviewer"]]["per_day"][r["d"]] = r["n"]
            pairs = {}
            multi = self.db.execute("SELECT cid FROM reviews GROUP BY cid HAVING COUNT(*) > 1").fetchall()
            for (cid,) in multi:
                vs = self.db.execute("SELECT reviewer, verdict FROM reviews WHERE cid=? ORDER BY reviewer",
                                     (cid,)).fetchall()
                for i, a in enumerate(vs):
                    for b in vs[i + 1:]:
                        p = pairs.setdefault(f"{a[0]}+{b[0]}", {"a": a[0], "b": b[0], "n": 0, "same": 0})
                        p["n"] += 1
                        p["same"] += a[1] == b[1]
            disputed = self.db.execute("SELECT COUNT(*) FROM candidates WHERE disputed=1").fetchone()[0]
        game = self.game.by_reviewer()
        for k, o in out.items():
            o["per_day"] = [o["per_day"].get(d, 0) for d in days]
            o["total"] = o["confirmed"] + o["likely"] + o["rejected"]
            o["game"] = game.get(k)
        return {"reviewers": sorted(out.values(), key=lambda o: -o["total"]), "days": days,
                "pairs": list(pairs.values()), "disputed": disputed}

    def group_ids(self, cid: int) -> list:
        """``cid`` and the other detections of the same object."""
        r = self.db.execute("SELECT grp FROM candidates WHERE id=?", (cid,)).fetchone()
        if r is None:
            raise KeyError(cid)
        if r["grp"] is None:
            return [cid]
        return [x[0] for x in self.db.execute("SELECT id FROM candidates WHERE grp=? ORDER BY id", (r["grp"],))]

    def propagate_verdicts(self) -> int:
        """Give a detection found after its object was reviewed (a repeat in
        a visit searched later) that object's verdict; how many."""
        with self.lock:
            rows = self.db.execute(
                "SELECT c.id, (SELECT r.id FROM candidates r WHERE r.grp=c.grp AND r.verdict IS NOT NULL "
                "ORDER BY r.reviewed DESC LIMIT 1) src FROM candidates c WHERE c.verdict IS NULL AND c.grp IS NOT NULL"
            ).fetchall()
            n = 0
            for cid, src in rows:
                if src is None:
                    continue
                with self.db:
                    self.db.execute("INSERT OR REPLACE INTO reviews SELECT ?, reviewer, verdict, note, at FROM reviews "
                                    "WHERE cid=?", (cid, src))
                    if not self.db.execute("SELECT 1 FROM reviews WHERE cid=?", (cid,)).fetchone():  # unattributed
                        self.db.execute("INSERT INTO reviews SELECT ?, '', verdict, note, reviewed FROM candidates "
                                        "WHERE id=?", (cid, src))
                self._combine(cid)
                n += 1
            if n:
                self.final_list_changed()
        return n

    def results(self, by: str = None) -> dict:
        """Verdict against catalogue match, counts (the Results tab); ``by``:
        only the detections that reviewer judged, with their own verdict."""
        with self.lock:
            if by:
                rows = self.db.execute("SELECT v.verdict v, c.status, COUNT(*) n FROM reviews v JOIN candidates c "
                                       "ON c.id=v.cid WHERE v.reviewer=? GROUP BY v.verdict, c.status", (by,)).fetchall()
            else:
                rows = self.db.execute("SELECT COALESCE(verdict, 'unreviewed') v, status, COUNT(*) n FROM candidates "
                                       f"WHERE {BLIND} OR verdict IS NOT NULL GROUP BY v, status").fetchall()
        out = {}
        for r in rows:
            out.setdefault(r["v"], {})[r["status"] or "unchecked"] = r["n"]
        return out

    def state(self, reviewer: str = None) -> dict:
        self.confirm_strong_catalogued()  # so the counts leave them out
        live = {}
        p = self.out / C.STATUS_NAME
        if p.exists():
            try:
                live = json.loads(p.read_text())
            except ValueError:
                pass
        running = bool(live.get("pid")) and C._is_campaign(live["pid"]) and live.get("state") not in ("stopped", "done")
        t, summary, counts = self._counts
        if time.time() - t > STATE_TTL:  # ~1 s of counting with the lock held: not for every poll of every tab
            with self.lock:
                summary = C.status_summary(self.out, db=self.db, lock=self.lock)
                counts = {v: self.db.execute(f"SELECT COUNT(*) FROM candidates WHERE {w}").fetchone()[0]
                          for v, w in VIEWS.items()}
                counts["waiting"] = self.db.execute(f"SELECT COUNT(*) FROM candidates WHERE NOT ({BLIND})").fetchone()[0]
            counts["todo"] = len(self.todo_ids())
            self._counts = (time.time(), summary, counts)
        counts = dict(counts)
        return {"running": running, "state": live.get("state") if running else "not running",
                "reason": live.get("reason", "") if running else "", "current": live.get("current", []) if running else [],
                "control": C.read_control(self.out), "summary": summary, "counts": counts, "out": str(self.out),
                "game": self.game.stats(reviewer), "reviewer_names": self.reviewer_names()}

    def reviewer_names(self) -> list:
        with self.lock:
            return [r[0] for r in self.db.execute("SELECT DISTINCT reviewer FROM reviews WHERE reviewer != '' "
                                                  "ORDER BY reviewer")]

    def track(self, cid: int) -> dict:
        """The flux strip and near-track line of detection ``cid`` (a decoy
        when negative): ``neartrack.NearTrack.info``."""
        from . import neartrack
        if self._near is None:
            self._near = neartrack.NearTrack(self.out, background=True)
        if cid < 0:
            d, vdir, exclude = self.game.track(-cid)
        else:
            with self.lock:
                r = self.db.execute("SELECT visit_dir, det FROM candidates WHERE id=?", (cid,)).fetchone()
            if r is None:
                raise KeyError(cid)
            vdir = Path(r["visit_dir"])
            d = self._detections(vdir)[r["det"]]
            exclude = [d.get("known_id"), (d.get("near_known") or {}).get("id")]
        try:
            known = json.loads((vdir / "known.json").read_text())
        except (OSError, ValueError):
            known = {}
        return self._near.info(d, known, exclude)

    def _detections(self, vdir: Path) -> list:
        """A visit's detections (``detections.json``), the last few kept."""
        k = (str(vdir), (vdir / "detections.json").stat().st_mtime)
        with self._det_lock:
            if k in self._det_cache:
                return self._det_cache[k]
        dets = json.loads((vdir / "detections.json").read_text())["detections"]
        with self._det_lock:
            self._det_cache[k] = dets
            while len(self._det_cache) > 8:
                self._det_cache.pop(next(iter(self._det_cache)))
        return dets

    def sheet(self, cid: int, w4: bool = False):
        """The detection's blind sheet; ``w4``: the one with the W4 stacks
        (``campaign.w4_sheet``) where there is one, and only once the
        detection has a verdict, so the blind look is W3 alone."""
        with self.lock:
            r = self.db.execute("SELECT sheet, verdict FROM candidates WHERE id=?", (cid,)).fetchone()
        p = Path(r[0]) if r and r[0] else None
        if p and w4 and r[1] is not None and C.w4_sheet(p).exists():
            p = C.w4_sheet(p)
        return p.read_bytes() if p and p.exists() else None

    def verdict(self, cid: int, verdict, note: str = "", reviewer: str = None) -> dict:
        """``reviewer``'s ``verdict`` (None: undo theirs) for detection
        ``cid`` and every other detection of the same object (``repeats``).
        ``others``: who had already given one (another tab got there first)."""
        if verdict not in VERDICTS + (None,):
            raise ValueError(verdict)
        reviewer = reviewer or ""
        if cid < 0:  # a decoy (``game``): scored, never recorded as a verdict
            return {"ok": True, "n": 1, "game": self.game.on_verdict(cid, verdict, None, [cid], reviewer)}
        with self.lock:
            ids = self.group_ids(cid)
            before = self.db.execute("SELECT verdict FROM candidates WHERE id=?", (cid,)).fetchone()[0]
            others = [dict(r) for r in self.db.execute(
                "SELECT reviewer, verdict FROM reviews WHERE cid=? AND reviewer != ?", (cid, reviewer))]
            for i in ids:
                self._review(i, reviewer, verdict, note)
            self.claims.pop(cid, None)
        self.final_list_changed()
        return {"ok": True, "n": len(ids), "others": others,
                "game": self.game.on_verdict(cid, verdict, before, ids, reviewer)}

    def _rank_new(self) -> None:
        """Every ``RANK_EVERY``: predicted V of the catalogued detections found
        since, P(real) of all those found since, and the unlikely ones
        discarded (``discard_unlikely``)."""
        from . import rank
        try:
            with self.lock:
                C.fill_known_v(self.db)
            self.confirm_catalogued_likely()  # catalogued since they were called likely
            rank.score_missing(self.out, self.db, self.lock)
            self.discard_unlikely()
        except Exception as e:  # never in the way of the review
            print(f"rank: {type(e).__name__}: {e}", flush=True)

    def discard_unlikely(self) -> tuple:
        """Uncatalogued detections waiting with P(real) below
        ``AUTO_DISCARD_P``: discarded (unattributed, noted
        ``AUTO_DISCARD_NOTE``), an object at a time and only when every one
        of its detections is waiting and below it. An object discarded so
        whose P(real) has risen since (a new model, or a new detection of
        it) goes back to the queue, unless a reviewer has judged it.
        (discarded, restored)."""
        with self.lock:
            rows = [dict(r) for r in self.db.execute(
                "SELECT id, grp, verdict, p_real, status, note, "
                "(SELECT COUNT(*) FROM reviews r WHERE r.cid=c.id AND (r.reviewer != '' OR COALESCE(r.note, '') != ?)) "
                "judged FROM candidates c WHERE COALESCE(status, '') != 'known'", (AUTO_DISCARD_NOTE,))]
        objs = {}
        for r in rows:
            objs.setdefault(("g", r["grp"]) if r["grp"] is not None else ("i", r["id"]), []).append(r)
        low = lambda r: r["p_real"] is not None and r["p_real"] < AUTO_DISCARD_P
        auto = lambda r: r["verdict"] == "rejected" and r["note"] == AUTO_DISCARD_NOTE and not r["judged"]
        discard, restore = [], []
        for rs in objs.values():
            if all(r["verdict"] is None and low(r) for r in rs):
                discard += [r["id"] for r in rs]
            elif any(auto(r) for r in rs) and all(auto(r) or r["verdict"] is None for r in rs) \
                    and any(r["p_real"] is not None and r["p_real"] >= AUTO_DISCARD_P for r in rs):
                restore += [r["id"] for r in rs if auto(r)]
        with self.lock:
            for i in discard:
                self._review(i, "", "rejected", AUTO_DISCARD_NOTE)
            for i in restore:
                self._review(i, "", None)
        if discard or restore:
            self.final_list_changed()
            print(f"reviewer: {len(discard)} discarded with P(real) < {AUTO_DISCARD_P:g}, {len(restore)} back "
                  f"to the queue", flush=True)
        return len(discard), len(restore)

    def confirm_catalogued_likely(self) -> int:
        """The catalogued detections called likely (catalogued since, or
        reviewed before ``CATALOGUED_LIKELY``): confirmed, each reviewer's
        verdict and the combined one; how many."""
        with self.lock:
            ids = [r[0] for r in self.db.execute(
                "SELECT DISTINCT r.cid FROM reviews r JOIN candidates c ON c.id=r.cid "
                "WHERE r.verdict='likely' AND c.status='known'")]
            with self.db:
                self.db.executemany("UPDATE reviews SET verdict=? WHERE cid=? AND verdict='likely'",
                                    [(CATALOGUED_LIKELY, i) for i in ids])
            for i in ids:
                self._combine(i)
            if ids:
                self.final_list_changed()
        return len(ids)

    def confirm_strong_catalogued(self) -> int:
        """The catalogued detections still waiting with a score above
        ``AUTO_CONFIRM_SCORE`` on more than ``AUTO_CONFIRM_FRAMES`` frames: confirmed (unattributed, noted
        ``AUTO_CONFIRM_NOTE``), and the other detections of their objects
        with them; how many."""
        with self.lock:
            ids = [r[0] for r in self.db.execute(
                "SELECT id FROM candidates WHERE verdict IS NULL AND status='known' AND score > ? AND n_frames > ? "
                "ORDER BY id", (AUTO_CONFIRM_SCORE, AUTO_CONFIRM_FRAMES))]
            for i in ids:
                if self.db.execute("SELECT verdict FROM candidates WHERE id=?", (i,)).fetchone()[0] is None:
                    self._review(i, "", "confirmed", AUTO_CONFIRM_NOTE)  # a repeat of an earlier one: done
            if ids:
                self.propagate_verdicts()
                self.final_list_changed()
        return len(ids)

    def _review(self, cid: int, reviewer: str, verdict, note: str = "", at: str = None) -> None:
        """Record (or, ``verdict`` None, remove) one reviewer's verdict, then
        the combined one. "Likely" on a catalogued asteroid is recorded as
        confirmed: the catalogue settles that it's real (``CATALOGUED_LIKELY``)."""
        with self.lock, self.db:
            if verdict == "likely" and self.db.execute(
                    "SELECT 1 FROM candidates WHERE id=? AND status='known'", (cid,)).fetchone():
                verdict = CATALOGUED_LIKELY
            if verdict is None:
                self.db.execute("DELETE FROM reviews WHERE cid=? AND reviewer=?", (cid, reviewer))
            else:
                self.db.execute("INSERT OR REPLACE INTO reviews VALUES (?,?,?,?,?)",
                                (cid, reviewer, verdict, note or None,
                                 at or datetime.now().isoformat(timespec="seconds")))
        self._combine(cid)

    def _combine(self, cid: int) -> None:
        """The detection's verdict from its reviewers' (``reviews``): a
        confirmation wins, else the latest; disputed if they differ. Into
        the database and the visit's ``review.json``."""
        from neodetect import review
        from neodetect.evaluate import MATCH_TOL_PX
        with self.lock:
            r = self.db.execute("SELECT visit_dir, det FROM candidates WHERE id=?", (cid,)).fetchone()
            if r is None:
                raise KeyError(cid)
            revs = [dict(x) for x in self.db.execute(
                "SELECT reviewer, verdict, note, at FROM reviews WHERE cid=? ORDER BY at, reviewer", (cid,))]
            if revs:
                conf = [x for x in revs if x["verdict"] == "confirmed"]
                top = conf[0] if conf else revs[-1]
                verdict, at = top["verdict"], top["at"]
                notes = [x for x in revs if x["note"]]
                note = ((notes[0]["note"] if notes else None) if len(revs) == 1 else
                        "; ".join(f"{x['reviewer'] or '?'}: {x['note']}" for x in notes)) or None
                names = ",".join(x["reviewer"] for x in revs if x["reviewer"]) or None
                disputed = int(len({x["verdict"] for x in revs}) > 1)
            else:
                verdict = note = at = names = None
                disputed = 0
            vdir = Path(r["visit_dir"])
            doc = json.loads((vdir / "detections.json").read_text())
            verdicts = review.load_verdicts(vdir)
            if verdict is None:  # undone
                d = doc["detections"][r["det"]]
                tol = MATCH_TOL_PX * doc["stats"]["pixel_scale_arcsec"]
                verdicts = [v for v in verdicts if not review._same_object(v, d, tol)]
            else:
                review.set_verdict(verdicts, doc, r["det"], verdict, note or "", reviewer=names or "",
                                   reviews=revs if len(revs) > 1 else None)
            review.save_verdicts(vdir, verdicts)
            with self.db:
                self.db.execute("UPDATE candidates SET verdict=?, note=?, reviewed=?, reviewers=?, disputed=? "
                                "WHERE id=?", (verdict, note, at, names, disputed, cid))
            C.settle_fits(self.db, vdir)

    def final_list_changed(self) -> None:
        """A verdict changed: ``confirmed.csv`` again, now, or (``csv_background``)
        by the writer thread, once for a burst of verdicts."""
        if not self.csv_background:
            self.write_final_list()
            return
        if self._csv_thread is None or not self._csv_thread.is_alive():
            self._csv_thread = threading.Thread(target=self._csv_writer, daemon=True)
            self._csv_thread.start()
        self._csv_due.set()

    def _csv_writer(self) -> None:
        while True:
            self._csv_due.wait()
            time.sleep(CSV_DELAY)  # more verdicts in the meantime: one rewrite for all
            self._csv_due.clear()  # cleared before writing: a verdict during the write is caught next time
            try:
                self.write_final_list()
            except Exception as e:
                print(f"reviewer: confirmed.csv not written: {type(e).__name__}: {e}", flush=True)

    def write_final_list(self) -> Path:
        """``confirmed.csv``: the confirmed and likely detections, with their
        catalogue match ("suspect": nothing catalogued there)."""
        rows = [c for c in self.candidates("results") if c["verdict"] in ("confirmed", "likely")]
        rows.sort(key=lambda c: (c["verdict"] != "confirmed", c["status"] == "known", c["ra"]))
        path = self.out / "confirmed.csv"
        tmp = path.with_suffix(f".csv.{os.getpid()}.{threading.get_ident()}.part")  # two writers never share one
        with open(tmp, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["verdict", "catalogue", "near", "ra_deg", "dec_deg", "t_ref_mjd", "rate_deg_day", "pa_deg",
                        "arc_arcsec", "span_hours", "w3_mag", "score", "w4_score", "gate", "n_frames", "note", "reviewed", "visit_dir",
                        "detection", "reviewers", "disputed", "p_real", "v_predicted"])
            for c in rows:
                w.writerow([c["verdict"], c["status"], c["near"] or "",
                            f"{c['ra']:.5f}", f"{c['dec']:+.5f}", f"{c['t_ref']:.5f}", f"{c['rate']:.4f}",
                            f"{c['pa']:.1f}", "" if c["arc_arcsec"] is None else f"{c['arc_arcsec']:.1f}",
                            "" if c["span_hours"] is None else f"{c['span_hours']:.3f}", "" if c["mag"] is None else f"{c['mag']:.2f}", f"{c['score']:.1f}",
                            "" if c["w4_score"] is None else f"{c['w4_score']:.1f}", c["gate"], c["n_frames"],
                            c["note"] or "", c["reviewed"], c["visit_dir"], c["det"], c["reviewers"] or "",
                            "yes" if c["disputed"] else "", "" if c.get("p_real") is None else f"{c['p_real']:.3f}",
                            "" if c.get("known_v") is None else f"{c['known_v']:.1f}"])
        tmp.replace(path)
        return path

    # ---- sky map
    def skymap(self, uncatalogued_only=False, include_likely=True, by: str = None) -> dict:
        from .skymap import points
        with self.lock:
            return points(self.db, uncatalogued_only, include_likely, reviewer=by)

    def skymap_png(self, uncatalogued_only=False, include_likely=True) -> bytes:
        import tempfile
        from .skymap import write_skymap
        with tempfile.TemporaryDirectory() as tmp:
            return write_skymap(self.out, Path(tmp) / "skymap.png", uncatalogued_only, include_likely).read_bytes()

    # ---- result plots
    def plot_data(self, include_likely=True) -> dict:
        """``plots.data``, computed at most every ``PLOT_TTL`` s (~7 s each):
        the Plots tab asks for it and then for each figure's PNG."""
        import time
        from . import plots as P
        key = (str(include_likely), self._plot_stamp())
        with self._plot_lock:
            hit = self._plot_cache.get(key[0])
            if hit and hit[1] == key[1] and time.time() - hit[0] < PLOT_TTL:
                return hit[2]
            with self.lock:
                d = P.data(self.out, self.db, include_likely)
            self._plot_cache[key[0]] = (time.time(), key[1], d)
            return d

    def _plot_stamp(self) -> tuple:
        """What the plots' data depends on that changes here: this page's own
        writes (verdicts), and the files the lookups write. The campaign's
        new visits show after ``PLOT_TTL``."""
        def mtime(name):
            try:
                return (self.out / name).stat().st_mtime
            except OSError:
                return None
        with self.lock:
            changes = self.db.total_changes
        return (changes,) + tuple(mtime(n) for n in ("discovery_cache.json", "precovery.json", "precovery_jpl.json",
                                                     "wise_assoc.json", "neowise_diameters.json", "game/game.sqlite"))

    def plots(self, include_likely=True) -> dict:
        d = self.plot_data(include_likely)
        if d["discovery"]["pending"]:
            self.fetch_discoveries()
        d["discovery"]["fetching"] = self._disc_thread is not None and self._disc_thread.is_alive()
        return d

    def fetch_discoveries(self):
        """Look up the discovery dates not cached yet, in the background
        (JPL's Small-Body Database, one at a time: a few minutes for a
        thousand); the Plots tab polls ``discovery()`` meanwhile."""
        from . import plots as P
        if self._disc_thread is not None and self._disc_thread.is_alive():
            return
        self._disc_thread = threading.Thread(target=P.fetch_discoveries, args=(self.out,), daemon=True)
        self._disc_thread.start()

    def discovery(self, include_likely=True) -> dict:
        from . import plots as P
        with self.lock:
            d = P.discovery_lag(self.db, P.discovery_cache(self.out), include_likely)
        d["fetching"] = self._disc_thread is not None and self._disc_thread.is_alive()
        return d

    def plot_png(self, name: str, include_likely=True):
        import tempfile
        from . import plots as P
        if name not in P.PLOTS:
            return None
        d = self.plot_data(include_likely)
        with self.lock, self.mpl_lock, tempfile.TemporaryDirectory() as tmp:  # pyplot isn't thread-safe
            return P.render(name, d, self.db, Path(tmp) / f"{name}.png").read_bytes()

    def report_pdf(self, include_likely=True) -> bytes:
        """The PDF report (``report.py``), made with its own database
        connection so the review page carries on meanwhile (~10 s)."""
        import tempfile
        from . import report as R
        with self.mpl_lock, tempfile.TemporaryDirectory() as tmp:
            path = R.write_report(self.out, Path(tmp) / "report.pdf", include_likely, lookup=False)
            data = path.read_bytes()
        if R.P.discovery_lag(self.db, R.P.discovery_cache(self.out), include_likely)["pending"]:
            self.fetch_discoveries()  # for the next one
        return data

    # ---- MPC submission
    def mpc_settings(self) -> dict:
        """Who to name in the ADES header, kept in ``OUT/mpc.json``."""
        try:
            saved = json.loads((self.out / MPC_SETTINGS).read_text())
        except (OSError, ValueError):
            saved = {}
        return {**MPC_DEFAULTS, **saved}

    def save_mpc_settings(self, body: dict) -> dict:
        st = self.mpc_settings()
        for k in MPC_DEFAULTS:
            if k in body:
                v = body[k]
                st[k] = [n.strip() for n in v if n.strip()] if isinstance(MPC_DEFAULTS[k], list) else v
        (self.out / MPC_SETTINGS).write_text(json.dumps(st, indent=1))
        return st

    def export_mpc(self, include_likely: bool = None, include_precoveries: bool = None,
                   include_skybot_only: bool = None, include_all_precoveries: bool = None) -> dict:
        """The confirmed detections not catalogued (and the likely ones,
        with ``include_likely``) as an ADES PSV file to submit to the MPC:
        one tracklet each, its trkSub ``NF`` and the detection's id in base
        36 (the same in every export; for an object found more than once,
        the lowest of its detections' ids, and each exposure once), the spacecraft's position from the
        frame headers, no photometry (W3/W4 aren't ADES bands).

        With ``include_precoveries``, also the precoveries of catalogued
        asteroids (``neowise precovery``; ``precovery.reportable``) under
        their permID / provID: confirmed (or likely), earlier than the MPC's
        record and not in it, the identification verified by JPL Horizons
        (or, with ``include_skybot_only``, resting on SkyBoT's match alone),
        and improving the orbit (all of them with ``include_all_precoveries``).
        Their spacecraft positions come from what the orbit step saved, so
        they need no FITS."""
        from neodetect.cli import _review_frames
        from neodetect.report import ades_rows, check_ades, write_ades_psv
        st = self.mpc_settings()
        if include_likely is None:
            include_likely = st["include_likely"]
        if include_precoveries is None:
            include_precoveries = st["include_precoveries"]
        if include_skybot_only is None:
            include_skybot_only = st["include_skybot_only"]
        if include_all_precoveries is None:
            include_all_precoveries = st["include_all_precoveries"]
        wanted = ("confirmed", "likely") if include_likely else ("confirmed",)
        cands = [c for c in self.candidates("notcat") if c["verdict"] in wanted]
        by_visit = {}
        for c in cands:
            by_visit.setdefault(c["visit_dir"], {})[c["det"]] = c
        rows, listed, skipped = [], [], []
        times = {}  # trkSub -> exposure times already in it: an exposure two fields share is reported once
        for vdir, dets in sorted(by_visit.items()):
            doc = json.loads((Path(vdir) / "detections.json").read_text())
            try:
                seq = _review_frames(doc, Path(vdir))
            except (Exception, SystemExit) as e:  # FITS files deleted or moved
                skipped.append(f"{vdir}: {e}")
                continue
            heads = [f.header for f in seq.frames]
            for det, c in sorted(dets.items()):
                one = dict(doc, detections=[doc["detections"][det]])
                trk = trksub(c["grp"] or c["id"])  # one tracklet per object found more than once
                seen = times.setdefault(trk, set())
                new = [dict(r, trkSub=trk, permID="", provID="", mag="", rmsMag="", band="")
                       for r in ades_rows(one, heads, positions="measured") if r["obsTime"] not in seen]
                seen.update(r["obsTime"] for r in new)
                rows += new
                listed.append({"trkSub": trk, "id": c["id"], "verdict": c["verdict"], "catalogue": c["status"],
                               "near": c["near"] or "", "observations": len(new), "positions": _source(new), "ra_deg": c["ra"],
                               "dec_deg": c["dec"], "t_ref_mjd": c["t_ref"], "rate_deg_day": c["rate"],
                               "note": c["note"] or "", "visit_dir": vdir, "det": det,
                               "reviewers": c["reviewers"] or "", "p_real": c.get("p_real")})
        n_pre = 0
        if include_precoveries:
            from . import precovery as PC
            verdict_now = {r["id"]: r["verdict"] for r in self.db.execute(
                "SELECT id, verdict FROM candidates WHERE status='known'")}
            for rec in sorted(PC.load(self.out).values(), key=lambda r: r["id"]):
                rec = dict(rec, verdict=verdict_now.get(rec["id"]))  # as reviewed now
                if not (rec["verdict"] in wanted and rec["new"] and rec["earlier"]):
                    continue
                doc = json.loads((Path(rec["visit_dir"]) / "detections.json").read_text())
                d = doc["detections"][rec["det"]]
                rec["spacecraft"] = PC.has_spacecraft(d, doc.get("frames") or [])  # saved since the check?
                if not PC.reportable(rec, wanted, include_skybot_only, include_all_precoveries):
                    continue
                des = rec["desig"]
                perm, prov = (des, "") if des.isdigit() else ("", des)
                new = [dict(r, permID=perm, provID=prov, trkSub="", mag="", rmsMag="", band="")
                       for r in ades_rows(dict(doc, detections=[d]), PC.ades_headers(doc["frames"]),
                                          positions="measured")]
                rows += new
                n_pre += 1
                listed.append({"trkSub": "", "id": rec["id"], "verdict": rec["verdict"], "catalogue": "known",
                               "near": "", "observations": len(new), "positions": _source(new),
                               "ra_deg": d["ra_deg"], "dec_deg": d["dec_deg"],
                               "t_ref_mjd": d["t_ref_mjd"], "rate_deg_day": d["rate_deg_day"],
                               "note": f"precovery of {rec['name']} ({rec['ident']}; MPC record from "
                                       f"{rec['mpc']['first']})", "visit_dir": rec["visit_dir"], "det": rec["det"],
                               "reviewers": self._names(rec["id"]), "p_real": None})
        submitter = st["submitter"].strip()
        measurers = st["measurers"] or ([submitter] if submitter else [])
        problems = check_ades(rows, submitter, measurers) if rows else []
        out = {"path": None, "observations": len(rows), "objects": len(listed), "skipped": skipped,
               "problems": problems, "precoveries": n_pre}
        if not rows or problems:
            return out
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        d = self.out / MPC_DIR
        d.mkdir(exist_ok=True)
        path = write_ades_psv(rows, d / f"neofind_C51_{stamp}.psv", observatory="C51", submitter=submitter,
                              institution=st["institution"].strip(), observers=st["observers"],
                              measurers=measurers, software={"objectDetection": "NEOfind shift-and-stack"},
                              comments=[c for c in st["comments"] if c])
        with open(path.with_suffix(".csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(listed[0]))
            w.writeheader()
            w.writerows(listed)
        out["path"] = str(path)
        out["file"] = path.name
        return out

    def _names(self, cid) -> str:
        r = self.db.execute("SELECT reviewers FROM candidates WHERE id=?", (cid,)).fetchone()
        return (r and r[0]) or ""

    def mpc_file(self, name: str):
        if not re.fullmatch(r"neofind_C51_\d{8}T\d{6}\.(psv|csv)", name):
            return None
        p = self.out / MPC_DIR / name
        return p.read_bytes() if p.exists() else None


def attribute(out, who: str, log=print) -> dict:
    """Give every verdict that names no reviewer (those from before there
    were several) to ``who``: in the ``reviews`` table, keeping its time,
    in the visits' ``review.json`` (where the login name stood) and in the
    game's record. Run with the review page stopped; once is enough."""
    import getpass
    from neodetect import review
    who = initials(who)
    out = Path(out)
    db = C.connect(out)
    login = getpass.getuser()
    with db:
        n = db.execute("INSERT INTO reviews SELECT id, ?, verdict, note, reviewed FROM candidates c WHERE "
                       "verdict IS NOT NULL AND NOT EXISTS (SELECT 1 FROM reviews r WHERE r.cid=c.id)", (who,)).rowcount
        n_blank = db.execute("UPDATE reviews SET reviewer=? WHERE reviewer='' AND NOT EXISTS "
                             "(SELECT 1 FROM reviews r WHERE r.cid=reviews.cid AND r.reviewer=?)", (who, who)).rowcount
        db.execute("UPDATE candidates SET reviewers=?, disputed=0 WHERE verdict IS NOT NULL AND "
                   "COALESCE(reviewers, '') IN ('', ?)", (who, who))
    files = 0
    for (vdir,) in db.execute("SELECT DISTINCT visit_dir FROM candidates WHERE verdict IS NOT NULL").fetchall():
        vs = review.load_verdicts(vdir)
        changed = False
        for v in vs:
            if v.get("reviewer") in (None, "", login):
                v["reviewer"] = who
                changed = True
        if changed:
            review.save_verdicts(vdir, vs)
            files += 1
    db.close()
    g = out / "game" / "game.sqlite"
    n_game = 0
    if g.exists():
        from . import game as G
        gdb = G.connect(g)
        with gdb:
            n_game = gdb.execute("UPDATE events SET reviewer=? WHERE COALESCE(reviewer, '')=''", (who,)).rowcount
        gdb.close()
    r = {"reviews": n + n_blank, "review_json": files, "game_events": n_game}
    log(f"attributed to {who}: {r['reviews']} verdicts, {files} review.json files, {n_game} game cards")
    return r


def _source(rows) -> str:
    """How a tracklet's positions were made (``report.ades_rows``): "measured"
    on each frame, or "track" (a few on the fitted path: too few measured)."""
    return "/".join(sorted({r["_positions"] for r in rows})) or ""


def trksub(cid: int) -> str:
    """``NF`` and the detection's id in base 36: 8 characters, unique in the campaign."""
    digits, s, n = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", "", int(cid)
    while True:
        n, r = divmod(n, 36)
        s = digits[r] + s
        if not n:
            break
    return "NF" + s.rjust(6, "0")


def _who(q, key):
    """Initials from the query string, or None (absent or not initials)."""
    try:
        return initials(q.get(key, [""])[0]) if q.get(key, [""])[0] else None
    except ValueError:
        return None


def make_handler(rv: Reviewer):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body, ctype="application/json"):
            if not isinstance(body, (bytes, bytearray)):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            me, by = _who(q, "reviewer"), _who(q, "by")
            if u.path == "/api/state":
                return self._send(200, rv.state(me))
            if u.path == "/api/candidates":
                return self._send(200, rv.candidates(q.get("view", ["todo"])[0], me, by, q.get("sort", [None])[0]))
            if u.path == "/api/results":
                return self._send(200, rv.results(by))
            if u.path == "/api/reviewers":
                return self._send(200, rv.reviewers())
            if u.path in ("/api/skymap", "/skymap.png"):
                only = q.get("uncatalogued", ["0"])[0] == "1"
                likely = _chosen(q)
                if u.path == "/api/skymap":
                    return self._send(200, rv.skymap(only, likely, by))
                return self._send(200, rv.skymap_png(only, likely), "image/png")
            if u.path == "/api/discovery":
                return self._send(200, rv.discovery(_chosen(q)))
            if u.path == "/api/plots":
                return self._send(200, rv.plots(_chosen(q)))
            if u.path.startswith("/plots/") and u.path.endswith(".png"):
                png = rv.plot_png(u.path[len("/plots/"):-4], _chosen(q))
                return self._send(200, png, "image/png") if png else self._send(404, {"error": "no such plot"})
            if u.path == "/api/mpc":
                return self._send(200, rv.mpc_settings())
            if u.path.startswith("/mpc/"):
                name = u.path.split("/")[2]
                data = rv.mpc_file(name)
                if data is None:
                    return self._send(404, {"error": "no such file"})
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return self.wfile.write(data)
            if u.path == "/report.pdf":
                data = rv.report_pdf(_chosen(q))
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Disposition",
                                 f'attachment; filename="neofind_report_{datetime.now():%Y%m%d_%H%M}.pdf"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return self.wfile.write(data)
            if u.path == "/api/track":
                try:
                    return self._send(200, rv.track(int(q.get("id", ["0"])[0])))
                except (KeyError, ValueError, OSError, IndexError) as e:
                    return self._send(404, {"error": f"{type(e).__name__}: {e}"})
            if u.path.startswith("/game/sheet/"):
                png = rv.game.sheet(int(u.path.split("/")[3].split(".")[0]))
                return self._send(200, png, "image/png") if png else self._send(404, {"error": "no sheet"})
            if u.path.startswith("/sheet/"):
                png = rv.sheet(int(u.path.split("/")[2].split(".")[0]), w4="w4=1" in (u.query or ""))
                return self._send(200, png, "image/png") if png else self._send(404, {"error": "no sheet"})
            self._send(404, {"error": "not found"})

        def do_POST(self):
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if u.path == "/api/verdict":
                    try:
                        who = initials(body.get("reviewer"))
                    except ValueError as e:
                        return self._send(400, {"error": str(e)})
                    return self._send(200, rv.verdict(int(body["id"]), body.get("verdict"), body.get("note", ""), who))
                if u.path == "/api/claim":
                    return self._send(200, rv.claim(int(body["id"]), initials(body.get("reviewer"))))
                if u.path == "/api/game":
                    return self._send(200, rv.game.set_enabled(bool(body.get("enabled"))))
                if u.path == "/api/control":
                    a = body.get("action")
                    if a == "pause":
                        C.set_control(rv.out, paused=True, reason="paused from the review page")
                    elif a == "resume":
                        C.set_control(rv.out, paused=False, reason="")
                    else:
                        return self._send(400, {"error": f"unknown action {a}"})
                    return self._send(200, {"ok": True})
                if u.path == "/api/export":
                    rv.save_mpc_settings(body)
                    return self._send(200, rv.export_mpc())
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            self._send(404, {"error": "not found"})
    return Handler


def serve(out, host="127.0.0.1", port=8765):
    rv = Reviewer(out)
    rv.write_final_list()
    rv.csv_background = True
    srv = ThreadingHTTPServer((host, port), make_handler(rv))
    print(f"reviewing {rv.out}: open http://{host}:{port}/  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


PLOT_TTL = 60.0  # s: the plots' data is reused this long

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NEOfind blind review</title>
<style>
:root{--bg:#f6f7f9;--panel:#fff;--ink:#1d2330;--mute:#5d6678;--line:#dde1e8;--accent:#2f6fde;
 --ok:#1f8a4c;--bad:#c23b3b;--warn:#b7791f;--chip:#eef1f6;--cat:#2a78d6;--new:#eb6834;--aqua:#1baf7a;--field:#d6d4cc;--idle:rgba(137,135,129,.13);--idle2:rgba(137,135,129,.26);color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#12151b;--panel:#1a1f27;--ink:#e6e9ef;--mute:#9aa3b5;
 --line:#2c3340;--accent:#6c9cff;--ok:#4cc38a;--bad:#ff6b6b;--warn:#e0a84a;--chip:#232a35;--cat:#3987e5;--new:#d95926;--aqua:#199e70;--field:#3a4250;--idle:rgba(137,135,129,.12);--idle2:rgba(137,135,129,.24);color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
header{position:sticky;top:0;z-index:2;background:var(--panel);border-bottom:1px solid var(--line);
 padding:10px 16px;display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center}
h1{font-size:16px;margin:0;font-weight:650}
.state{display:flex;gap:8px;align-items:center;color:var(--mute)}
.dot{width:9px;height:9px;border-radius:50%;background:var(--mute)}
.dot.running{background:var(--ok)}.dot.paused,.dot.yielding{background:var(--warn)}
.tabs{display:flex;gap:4px;flex-wrap:wrap}
.tabs button{border:1px solid var(--line);background:var(--chip);color:var(--ink);border-radius:999px;
 padding:4px 12px;cursor:pointer;font:inherit}
.tabs button.on{background:var(--accent);border-color:var(--accent);color:#fff}
button.act{border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:8px;
 padding:6px 12px;cursor:pointer;font:inherit}
button.act:hover{border-color:var(--accent)}
.spacer{flex:1}
#sky{padding:16px}#sky[hidden],main[hidden]{display:none}
#sky .bar{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
#sky .bar label{display:flex;gap:6px;align-items:center;cursor:pointer}
#sky .leg{display:flex;gap:16px;flex-wrap:wrap;color:var(--mute);font-size:12px;align-items:center}
#sky .leg i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
#skyWrap{position:relative;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:8px}
#skySvg{width:100%;height:auto;display:block}
#skySvg .grid{fill:none;stroke:var(--line);stroke-width:1}
#skySvg .ecl{fill:none;stroke:var(--mute);stroke-width:1.5}#skySvg .band{fill:none;stroke:var(--mute);stroke-width:1;stroke-dasharray:3 4}
#skySvg .lab{fill:var(--mute);font-size:11px}
#skySvg .pt{cursor:pointer}#skySvg .pt:hover .dot{stroke-width:3}
#skyTip{position:absolute;pointer-events:none;background:var(--ink);color:var(--bg);font-size:12px;padding:6px 9px;
 border-radius:7px;white-space:nowrap;display:none;z-index:3}
#skyTable{margin-top:12px}#skyTable table{border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
#skyTable th,#skyTable td{border-bottom:1px solid var(--line);padding:3px 10px;text-align:left}
#plots{padding:16px;position:relative}#plots[hidden]{display:none}
#me{display:flex;gap:6px;align-items:center;font-size:12px;color:var(--mute)}#me b{color:var(--ink);font-size:14px;letter-spacing:.04em}
#me button{font-size:12px;padding:2px 9px}
#byTog,#sortTog{display:flex;gap:5px;align-items:center;font-size:12px;color:var(--mute)}#byTog[hidden],#sortTog[hidden]{display:none}
#byTog select,#sortTog select{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:2px 4px}
#revs{padding:16px}#revs[hidden]{display:none}
#revs table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums;margin-top:10px}
#revs td,#revs th{border-bottom:1px solid var(--line);padding:5px 10px;text-align:right;vertical-align:middle}
#revs th{color:var(--mute);font-weight:600;font-size:12px}#revs td:first-child,#revs th:first-child{text-align:left}
#revs td a{color:var(--accent);text-decoration:none}#revs .s{color:var(--mute);font-size:11px}
svg.spark{display:block}svg.spark rect{fill:var(--cat)}svg.spark rect.z{fill:var(--line)}
.who{color:var(--mute);font-size:11px;margin-left:4px}
#meErr{color:var(--bad);font-size:13px;min-height:1.2em;margin-top:6px}
#plots .bar{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
#plots .bar label{display:flex;gap:6px;align-items:center;cursor:pointer}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:16px}
.card h2{font-size:15px;margin:0 0 2px}.card .hint{margin-top:2px}
.card .charts{display:flex;flex-wrap:wrap;gap:14px;margin-top:10px}
.card .charts>div{flex:1 1 380px;min-width:0}.card .charts h3{font-size:12px;font-weight:600;margin:0 0 4px;color:var(--mute)}
.card a.act{text-decoration:none;font-size:12px;padding:4px 10px;border:1px solid var(--line);border-radius:8px;color:var(--ink);background:var(--panel)}
.card a.act:hover{border-color:var(--accent)}
.leg{display:flex;gap:16px;flex-wrap:wrap;color:var(--mute);font-size:12px;align-items:center;margin-top:6px}
.leg i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px;vertical-align:-1px}
.leg i.heatkey,#sky .leg i.heatkey{width:34px;border-radius:2px;background:linear-gradient(90deg,color-mix(in srgb,var(--cat) 14%,transparent),var(--cat))}
.leg i.heatkey.viridis,#sky .leg i.heatkey.viridis{background:linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725)}
.leg i.heatkey.grey{background:linear-gradient(90deg,color-mix(in srgb,var(--mute) 10%,transparent),color-mix(in srgb,var(--mute) 55%,transparent))}
svg.chart{width:100%;height:auto;display:block;overflow:visible}
svg.chart .grid{stroke:var(--line);stroke-width:1}svg.chart .axis{stroke:var(--mute);stroke-width:1}
svg.chart .lab{fill:var(--mute);font-size:11px}svg.chart .ttl{fill:var(--ink);font-size:11px}
svg.chart .ref{fill:none;stroke:var(--mute);stroke-width:1.2;stroke-dasharray:4 4}
svg.chart [data-k]{cursor:default}svg.chart .click{cursor:pointer}
#plotTip{position:absolute;pointer-events:none;background:var(--ink);color:var(--bg);font-size:12px;padding:6px 9px;
 border-radius:7px;white-space:nowrap;display:none;z-index:3}
.gal{display:grid;gap:12px;margin-top:10px}
.gcard{border:1px solid var(--line);border-radius:8px;overflow:hidden;cursor:pointer}
.gcard:hover{border-color:var(--accent)}
.gcard .gh{padding:6px 10px;display:flex;gap:6px 14px;flex-wrap:wrap;font-size:13px;font-variant-numeric:tabular-nums;align-items:baseline}
.gcard .gh b{font-size:14px}.gcard .gh .sig{color:var(--ink);font-weight:600}
.gcard .sheet{background:none;border-radius:0}.gcard .sheet img{max-width:100%;height:auto}
#plots nav{display:flex;gap:6px 14px;flex-wrap:wrap;font-size:13px}#plots nav a{color:var(--accent);text-decoration:none}
#plots h2.group{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--mute);margin:22px 0 8px}
.mult h3{margin:6px 0 0!important}
#plots img.vimg{display:block;max-width:100%;height:auto;margin:10px 0;background:#fff;border-radius:6px}
#plots table{border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}
#plots td,#plots th{border-bottom:1px solid var(--line);padding:3px 10px;text-align:right}
main{display:grid;grid-template-columns:minmax(220px,300px) 1fr;gap:16px;padding:16px;align-items:start}
@media (max-width:800px){main{grid-template-columns:1fr}}
#list{background:var(--panel);border:1px solid var(--line);border-radius:10px;max-height:calc(100vh - 110px);
 overflow:auto}
.item{padding:8px 12px;border-bottom:1px solid var(--line);cursor:pointer;display:grid;
 grid-template-columns:1fr auto;gap:2px 8px}
.item:hover{background:var(--chip)}.item.sel{background:var(--chip);box-shadow:inset 3px 0 var(--accent)}
.item .t{font-weight:600;font-variant-numeric:tabular-nums}.item .s{color:var(--mute);font-size:12px}
.item .cat{grid-column:1/-1;color:var(--ink)}
.pill{font-size:11px;padding:1px 7px;border-radius:999px;background:var(--chip);color:var(--mute);
 white-space:nowrap;align-self:start}
.pill.pass{color:var(--ok)}.pill.no-w4{color:var(--warn)}.pill.fail{color:var(--bad)}
.pill.confirmed{background:var(--ok);color:#fff}.pill.rejected{background:var(--bad);color:#fff}
.pill.likely{background:var(--warn);color:#fff}
table.res{border-collapse:collapse;margin:4px 0 16px;font-variant-numeric:tabular-nums}
table.res th,table.res td{border:1px solid var(--line);padding:4px 10px;text-align:right}
table.res th{color:var(--mute);font-weight:600}table.res td:first-child,table.res th:first-child{text-align:left}
#detail{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px;min-width:0}
.sheet{overflow-x:auto;background:#000;border-radius:6px}
.sheet img{display:block;image-rendering:pixelated;max-width:none}
dl{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px 16px;margin:14px 0}
dt{color:var(--mute);font-size:12px}dd{margin:0;font-variant-numeric:tabular-nums}
.verdict{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:8px}
.big{font-size:15px;padding:9px 18px;border-radius:9px;border:0;cursor:pointer;color:#fff;font-weight:600}
.big.ok{background:var(--ok)}.big.mid{background:var(--warn)}.big.bad{background:var(--bad)}.big.skip{background:var(--mute)}
input[type=text]{flex:1;min-width:180px;padding:8px 10px;border-radius:8px;border:1px solid var(--line);
 background:var(--bg);color:var(--ink);font:inherit}
.hint{color:var(--mute);font-size:12px;margin-top:10px}
.copies{margin-top:10px;font-size:12px}.copies summary{cursor:pointer;color:var(--ink)}
.copies .copy{margin-top:8px}.copies .s{color:var(--mute);margin-bottom:3px}
.hint.sheetkey{margin-top:6px}.sheetkey .sw{display:inline-block;width:11px;height:11px;border:2px solid;margin:0 4px 0 1px;vertical-align:-1px;box-sizing:border-box}
.empty{color:var(--mute);padding:30px;text-align:center}
#toast{position:fixed;bottom:16px;left:50%;transform:translateX(-50%);background:var(--ink);color:var(--bg);
 padding:8px 14px;border-radius:8px;opacity:0;transition:opacity .2s;pointer-events:none;max-width:90vw}
#toast.show{opacity:1}
dialog{background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:12px;padding:18px 20px;
 width:min(560px,calc(100vw - 32px))}
dialog::backdrop{background:rgba(0,0,0,.45)}
dialog h2{margin:0 0 4px;font-size:17px}
dialog label{display:block;margin:10px 0 3px;font-size:13px;color:var(--mute)}
dialog input[type=text],dialog textarea{width:100%;box-sizing:border-box;padding:7px 9px;border-radius:8px;
 border:1px solid var(--line);background:var(--bg);color:var(--ink);font:inherit}
dialog .row{display:flex;gap:10px;justify-content:flex-end;margin-top:14px;flex-wrap:wrap}
#score{display:flex;gap:10px;align-items:center;font-size:12px;color:var(--mute);font-variant-numeric:tabular-nums}
#score b{color:var(--ink)}#allTog{display:flex;gap:5px;align-items:center;font-size:12px;color:var(--mute);cursor:pointer}#gameTog{display:flex;gap:5px;align-items:center;font-size:12px;color:var(--mute);cursor:pointer}
.reveal{border:1px solid var(--line);border-left:4px solid var(--accent);background:var(--chip);border-radius:8px;
 padding:9px 12px;margin-bottom:12px}
.reveal.ok{border-left-color:var(--ok)}.reveal.miss{border-left-color:var(--bad)}
.reveal .rt{display:flex;gap:10px;align-items:baseline}.reveal .rt b{font-size:15px}.reveal .rt .pts{margin-left:auto;font-weight:700;color:var(--ok)}
.reveal .rl{color:var(--mute);font-size:13px;margin-top:3px}.reveal .rh{font-size:11px;color:var(--mute);text-transform:uppercase;letter-spacing:.05em}
#mpcOut{margin-top:10px;font-size:13px}#mpcOut .bad{color:var(--bad)}#mpcOut a{color:var(--accent)}
.zoom{display:flex;gap:6px;align-items:center;color:var(--mute);font-size:12px;margin:8px 0}
.track{margin:8px 0 4px}.track .strips{display:flex;flex-wrap:wrap;gap:10px}
.track .strip{flex:1 1 280px;max-width:420px;min-width:0;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:6px 8px}
.track .strip h4{margin:0 0 2px;font-size:12px;font-weight:600;color:var(--mute)}
.track svg{width:100%;height:auto;display:block}.track svg text{fill:var(--mute);font-size:10px}
.track svg .ax{stroke:var(--line);stroke-width:1}.track svg .med{stroke:var(--mute);stroke-width:1;stroke-dasharray:3 3}
.track svg .eb{stroke-width:1.5}.track svg .bg{fill:var(--mute);opacity:.18}.track svg .bgl{stroke:var(--mute);stroke-width:1.5}.track .note{font-size:12px;color:var(--mute);margin-top:4px}
.track .note b{color:var(--ink);font-weight:600}.track .near{font-size:13px;margin-top:4px}
.track .near .warn{color:var(--warn);font-weight:600}
</style></head><body>
<header>
 <h1>NEOfind blind review</h1>
 <div id="me" title="Your initials go with every verdict you give in this tab. Someone else taking over this computer: Switch, or open a new tab."><span>Reviewer</span><b id="meName">–</b><button class="act" id="meBtn">Switch</button></div>
 <div class="state"><span class="dot" id="dot"></span><span id="stateText">…</span></div>
 <button class="act" id="pauseBtn" hidden></button>
 <div class="spacer"></div>
 <div id="score" hidden></div>
 <label id="gameTog" title="After each verdict, show what the detection was and score it; now and then a decoy test card. Off: none of this (points so far are kept)"><input type="checkbox" id="gameOn"> Score &amp; reveal</label>
 <div class="tabs" id="tabs">
  <button data-v="todo" class="on" title="Every detection not catalogued still waiting, with 2 catalogued ones not yet reviewed for each, picked at random and every possible precovery, mixed in a random order (blind: which is which shows after the verdict)">To review <span></span></button>
  <button data-v="all" title="Every detection still waiting, catalogued or not (blind)">All <span></span></button>
  <button data-v="confirmed">Confirmed <span></span></button>
  <button data-v="likely" title="Kept as likely: likeliest real first (P(real))">Likely <span></span></button>
  <button data-v="notcat" title="Confirmed or likely, and no catalogued asteroid there: possible discoveries, likeliest real first (P(real))">Not catalogued <span></span></button>
  <button data-v="rejected">Discarded <span></span></button>
  <button data-v="results" title="Every detection with a verdict, and the verdicts against the catalogue">Results <span></span></button>
  <button data-v="disputed" title="Detections two reviewers judged differently (a confirmation wins): worth a decision">Disputed <span></span></button>
  <button data-v="reviewers" title="Who reviewed what: each reviewer's verdicts, test-card accuracy and agreement">Reviewers <span></span></button>
  <button data-v="skymap" title="Where the confirmed (and likely) asteroids are on the sky">Sky map <span></span></button>
  <button data-v="plots" title="Completeness, motion, the detections not catalogued, and astrometry">Plots <span></span></button>
 </div>
 <label id="byTog" hidden title="Only the detections this reviewer judged (the result tabs and the sky map); each detection shows every reviewer's verdict"><span>Judged by</span><select id="bySel"><option value="">everyone</option></select></label>
 <label id="sortTog" hidden title="The order of the list in this tab (each tab remembers its own). In All, only orders that give nothing away: no P(real) or verdict order there"><span>Order</span><select id="sortSel"></select></label>
 <label id="allTog" title="Show every detection not discarded in the sky map, plots and PDF report, including the ones not reviewed yet (catalogued ones drawn as confirmed, the others as likely). This shows which of them are catalogued, so it gives away the answer for cards still waiting. Off: only confirmed (and likely) ones."><input type="checkbox" id="allOn"> Include not reviewed</label>
 <a class="act" id="reportBtn" href="/report.pdf?likely=1" download title="A PDF of the results and the significant findings: summary, the detections not catalogued, every plot, the asteroids seen before discovery">PDF report</a>
 <button class="act" id="exportBtn" title="ADES PSV file of the confirmed detections not catalogued, to submit to the MPC">Export for MPC</button>
</header>
<main>
 <div id="list"></div>
 <section id="detail"><div class="empty">Loading…</div></section>
</main>
<section id="sky" hidden>
 <div class="bar">
  <label><input type="checkbox" id="skyNew"> Only not catalogued</label>
  <label><input type="checkbox" id="skyLikely" checked> Include likely</label>
  <span class="leg"><span><i style="background:var(--new)"></i>not catalogued</span><span class="catdot"><i style="background:var(--cat)"></i>catalogued</span><span class="heatleg"></span>
   <span><i style="border:2px solid var(--mute);box-sizing:border-box"></i>ring: likely</span><span><i style="background:var(--field);border-radius:2px"></i>field searched</span>
   <span>— ecliptic, ┄ edge of the band</span></span>
  <span id="skyCount" class="hint" style="margin:0"></span>
  <a class="act" id="skyPng" download>Download PNG</a>
 </div>
 <div id="skyWrap"><svg id="skySvg" viewBox="0 0 1000 520" role="img" aria-label="Sky map of the asteroid detections"></svg><div id="skyTip"></div></div>
 <details id="skyTable"><summary>Table</summary><div></div></details>
</section>
<section id="plots" hidden>
 <div class="bar">
  <label><input type="checkbox" id="plLikely" checked> Include likely</label>
  <span id="plCount" class="hint" style="margin:0"></span>
 </div>
 <nav>Results: <a href="#pl-completeness">Completeness</a><a href="#pl-motion">Motion</a>
  <a href="#pl-orbits">Orbits</a><a href="#pl-astrometry">Astrometry</a><a href="#pl-discovery">Before discovery</a> · Worth: <!--VALUENAV--> · Checks: <a href="#pl-scores">Scores</a><a href="#pl-brightness">Brightness</a>
  <a href="#pl-galactic">Galactic latitude</a><a href="#pl-ecliptic">Along the ecliptic</a><a href="#pl-solar">Solar system</a><a href="#pl-progress">Progress</a> · <a href="#pl-gallery">Cutout sheets</a></nav>
 <h2 class="group">Results</h2>
 <div class="card" id="pl-completeness"><h2>Completeness</h2>
  <div class="hint">Of the catalogued asteroids that crossed a searched field on at least <span class="minfr">3</span> frames, the fraction
   found: against the signal the detector measures on the asteroid's predicted track (what a perfect search would score), then, for those
   with a signal of at least <span class="floor">10</span>, by rate and by orbit class. Bars: 68% interval.</div>
  <div class="charts"><div><h3 id="cTitle"></h3><svg class="chart" id="cSnr" viewBox="0 0 440 290"></svg></div>
   <div><h3>By rate</h3><svg class="chart" id="cRate" viewBox="0 0 440 290"></svg></div>
   <div><h3>By orbit class</h3><svg class="chart" id="cClass" viewBox="0 0 440 290"></svg></div></div>
  <details><summary>Table</summary><div id="cTable"></div></details>
  <div class="leg"><a class="act" data-png="completeness" download>Download PNG</a></div>
 </div>
 <div class="card" id="pl-motion"><h2>Motion</h2>
  <div class="hint">Each confirmed or likely detection's motion along and across the ecliptic. Catalogued main-belt asteroids form the
   clump (dashed: 5σ of it); a detection not catalogued far from it doesn't move like a main-belt asteroid. Hover for details, click to open.</div>
  <div class="leg" id="mLeg"><span><i style="background:var(--new)"></i>not catalogued</span><span class="catdot"><i style="background:var(--cat)"></i>catalogued</span><span class="heatleg"></span>
   <span><i style="border:2px solid var(--mute);box-sizing:border-box"></i>ring: likely</span><span>┄ 5σ of the main belt</span></div>
  <div class="charts"><div><h3>All</h3><svg class="chart" id="mAll" viewBox="0 0 520 420"></svg></div>
   <div><h3>Close up of the main belt</h3><svg class="chart" id="mZoom" viewBox="0 0 520 420"></svg></div></div>
  <div class="leg"><a class="act" data-png="motion" download>Download PNG</a></div>
 </div>
 <div class="card" id="pl-orbits"><h2>Orbits of the detections not catalogued</h2>
  <div class="hint">Each detection's orbit from its ~1-day arc, by systematic ranging (trial distances and radial speeds, each fitted to the
   per-frame positions) weighted by the catalogued asteroids' orbits (population prior) and, where W4 was measured, by the W3/W4 thermal
   colour. A day's arc pins down distance and inclination; a and e follow mostly from the prior. Where the prior can't place an orbit
   (median e above 0.6), the flat-prior fit is shown instead. Left: each one's most probable orbit and its sample orbits' positions at the
   time, from ecliptic north; right: medians with 68% ranges over the catalogued asteroids' orbits (grey). Hover for details, click to open.</div>
  <div class="leg"><span><i style="background:var(--new)"></i>good fit</span><span><i style="border:2px solid var(--new);box-sizing:border-box"></i>fair or poor fit</span>
   <span class="catdot"><i style="background:var(--field)"></i>catalogued asteroids</span><span class="heatleg"></span><span>┄ perihelion 1.3 AU (NEO to the left)</span></div>
  <div class="charts"><div><h3 id="oTitle">From ecliptic north</h3><svg class="chart" id="oTop" viewBox="0 0 520 520"></svg></div>
   <div><h3>Eccentricity</h3><svg class="chart" id="oAE" viewBox="0 0 520 250"></svg><h3>Inclination</h3><svg class="chart" id="oAI" viewBox="0 0 520 250"></svg></div></div>
  <div class="leg"><a class="act" data-png="orbits" download>Download PNG</a></div>
  <h3>The fits</h3><div class="hint">Most likely NEOs first. Fit: χ² per degree of freedom of the positions (about 1 when the fit matches their errors); good: ≤3 on
   5+ frames, fair: ≤10. Prior: the fit shown (pop.: population prior; +th: with the thermal colour). Ranges: 68%. P(NEO): perihelion below 1.3 AU,
   with the population prior and with the flat prior (which doesn't pull unusual orbits toward the main belt); labelled on the map: above 50% with both.</div>
  <div id="oTable" style="overflow-x:auto"></div>
  <h3>How well such fits work: the catalogued asteroids</h3><div class="hint">The same fits of the catalogued asteroids found, against their catalogued
   orbits (JPL's Small-Body Database): median error of the median, and how often the catalogued value is inside the 68% and 95% ranges (68% and
   95% if the ranges are right). False NEO: main-belt and other non-NEO asteroids given P(NEO) above 50%.</div>
  <div id="oVal" style="overflow-x:auto"></div>
 </div>
 <div class="card" id="pl-astrometry"><h2>Astrometry</h2>
  <div class="hint" id="aStats"></div>
  <div class="leg" id="aLeg"><span class="catdot"><i style="background:var(--field)"></i>each observation</span><span class="catdot"><i style="background:var(--cat)"></i>each detection (median of its frames)</span>
   <span class="heatleg"></span><span><i style="border:2px solid var(--cat);box-sizing:border-box"></i>ring: likely</span><span>┄ 1 pixel</span></div>
  <div class="charts"><div><h3>Measured − catalogue position (arcsec; east to the left)</h3><svg class="chart" id="aSky" viewBox="0 0 460 440"></svg></div>
   <div><h3>Each detection's offset against its track score</h3><svg class="chart" id="aScore" viewBox="0 0 460 440"></svg></div></div>
  <div class="leg"><a class="act" data-png="astrometry" download>Download PNG</a></div>
 </div>
 <div class="card" id="pl-discovery"><h2>Before discovery</h2>
  <div class="hint">For each catalogued asteroid confirmed<span class="lk"> or likely</span>: its discovery date minus the date of the earliest WISE image
   it was found on. Right of the line, WISE saw it before anyone discovered it. Numbered asteroids use their credited discovery (JPL's Small-Body
   Database); unnumbered ones have none, so the date their provisional designation encodes (to a half month) stands in. <b id="dSum"></b></div>
  <div class="leg"><span><i style="background:var(--cat);border-radius:2px"></i>credited discovery date</span>
   <span><i style="background:var(--aqua);border-radius:2px"></i>no credited discovery (unnumbered): provisional designation date</span><span id="dNote"></span></div>
  <svg class="chart" id="dHist" viewBox="0 0 1000 340"></svg>
  <details><summary>Seen before discovery</summary><div id="dTable"></div></details>
  <div class="leg"><a class="act" data-png="discovery" download>Download PNG</a></div>
 </div>
 <!--VALUE-->
 <h2 class="group">Checks on the search</h2>
 <div class="card" id="pl-scores"><h2>Scores</h2>
  <div class="hint">Detections by track score and verdict, and per score the fraction of those reviewed judged real (confirmed or likely).
   The review goes in a random order, so the reviewed are a fair sample: <b id="sExp"></b></div>
  <div class="charts"><div class="mult"><h3>Confirmed</h3><svg class="chart" id="sR0" viewBox="0 0 640 120"></svg>
    <h3>Likely</h3><svg class="chart" id="sR1" viewBox="0 0 640 120"></svg><h3>Discarded</h3><svg class="chart" id="sR2" viewBox="0 0 640 120"></svg>
    <h3>Not reviewed</h3><svg class="chart" id="sR3" viewBox="0 0 640 150"></svg></div>
   <div><h3>Judged real, of those reviewed</h3><svg class="chart" id="sFrac" viewBox="0 0 460 420"></svg></div></div>
  <div class="leg"><a class="act" data-png="scores" download>Download PNG</a></div>
 </div>
 <div class="card" id="pl-brightness"><h2>Brightness</h2>
  <div class="hint">W3 magnitudes of the confirmed and likely detections: the catalogued as a histogram, each one not catalogued as a dot
   (click to open). Dashed: the medians.</div>
  <div class="leg"><span><i style="background:var(--cat);border-radius:2px"></i>catalogued</span><span><i style="background:var(--new)"></i>not catalogued</span><span id="bMed"></span></div>
  <svg class="chart" id="bHist" viewBox="0 0 1000 340"></svg>
  <div class="leg"><a class="act" data-png="brightness" download>Download PNG</a></div>
 </div>
 <div class="card" id="pl-galactic"><h2>Galactic latitude</h2>
  <div class="hint">Detections per visit by the field's galactic latitude, every detection whatever its verdict. Crowded star fields near the
   plane make false tracks: more detections not catalogued there, fewer catalogued ones found.</div>
  <div class="charts"><div><h3>Catalogued asteroids found per visit</h3><svg class="chart" id="gCat" viewBox="0 0 460 280"></svg></div>
   <div><h3>Detections not catalogued per visit</h3><svg class="chart" id="gNew" viewBox="0 0 460 280"></svg></div></div>
  <div class="leg"><a class="act" data-png="galactic" download>Download PNG</a></div>
 </div>
 <div class="card" id="pl-ecliptic"><h2>Along the ecliptic</h2>
  <div class="hint">Each visit by its field's ecliptic longitude. Shaded: where the ecliptic is within 10° of the galactic plane.</div>
  <div class="mult"><h3>Catalogued asteroids on the field (on ≥3 frames)</h3><svg class="chart" id="eCross" viewBox="0 0 1000 170"></svg>
   <h3>Catalogued asteroids found</h3><svg class="chart" id="eCat" viewBox="0 0 1000 170"></svg>
   <h3>Detections not catalogued</h3><svg class="chart" id="eNew" viewBox="0 0 1000 190"></svg></div>
  <div class="leg"><a class="act" data-png="ecliptic" download>Download PNG</a></div>
 </div>
 <div class="card" id="pl-solar"><h2>Solar system</h2>
  <div class="hint">Where the catalogued confirmed and likely detections' asteroids were, seen from ecliptic north (x toward the vernal equinox),
   from their catalogued distances; grey, every catalogued asteroid on a searched field. Black: the Earth, and WISE with it, during the visits.</div>
  <div class="leg" id="ssLeg"><span class="catdot"><i style="background:var(--cat)"></i>main belt</span><span class="heatleg"></span><span><i style="background:var(--aqua)"></i>Cybele, Hilda</span><span><i style="background:var(--ink)"></i>Jupiter Trojans</span>
   <span><i style="background:var(--new)"></i>NEA, Mars-crosser</span><span><i style="border:2px solid var(--mute);box-sizing:border-box"></i>ring: likely</span><span class="catdot"><i style="background:var(--field)"></i>on a searched field</span></div>
  <svg class="chart" id="solar" viewBox="0 0 640 640" style="max-width:720px"></svg>
  <div class="leg"><a class="act" data-png="solar_system" download>Download PNG</a></div>
 </div>
 <div class="card" id="pl-progress"><h2>Progress</h2>
  <div class="hint">From the campaign's log, in your local time: visits searched and their detections. Shaded: the campaign wasn't searching
   (hover for why). A stretch running but flat is the campaign retrying a download or redoing visits' sheets.</div>
  <div class="mult"><h3 id="pV"></h3><svg class="chart" id="prV" viewBox="0 0 1000 170"></svg><h3 id="pC"></h3><svg class="chart" id="prC" viewBox="0 0 1000 170"></svg>
   <h3 id="pN"></h3><svg class="chart" id="prN" viewBox="0 0 1000 190"></svg></div>
  <div class="leg"><a class="act" data-png="progress" download>Download PNG</a></div>
 </div>
 <h2 class="group">Cutout sheets</h2>
 <div class="card" id="pl-gallery"><h2>Not catalogued: cutout sheets</h2>
  <div class="hint">The confirmed and likely detections with no catalogued asteroid there, the most unusual motion first
   (σ: distance from the main-belt clump in Motion). Click one to open it.</div>
  <div class="hint sheetkey"><i class="sw" style="border-color:#ffb400"></i><b>Orange border:</b> the search left this frame out. Either its flux on the track was much brighter than the other frames' (a star, cosmic ray or latent image on the track), or the position is off the image or masked (dark blue pixels). Only frames without an orange border count toward the score, the <i class="sw" style="border-color:#3cdc5a"></i>green stack and the orbit fit. Worth a second look: the object plainly visible in an orange frame (a real detection dropped, which costs the orbit a position), or most frames orange (the detection rests on very few frames).<br><i class="sw" style="border-color:#3cdc5a"></i><b>Green border:</b> the stack of the used frames, smoothed to the PSF and stretched by its own noise, so a mover too faint for any one frame shows as a blob on the crosshair. Smoothing makes noise and artefacts look like blobs too, so check the <i class="sw" style="border-color:#3ca0dc"></i><b>blue-bordered</b> half-stacks (even and odd frames apart): a real mover sits on the crosshair in both; a blob in one half only, or off the crosshair, comes from one or two frames.<br><i class="sw" style="border-color:#c878ff"></i><b>Purple border</b> (not in the blind tabs, To review and All: shown once a detection has a verdict, so W4 can settle likely against confirmed; for visits whose W4 images could be had): the same three stacks in W4, from the W4 exposures of the same frames. W4 is a separate detector, so an artefact of the W3 one (a latent, a ghost, a bad pixel) doesn't show there, while an asteroid is usually as bright or brighter at 22 µm. W4's PSF is twice as wide and noisier, so a faint mover can be missing in W4 and still be real: a W4 blob on the crosshair supports it, an empty W4 stack on a bright W3 one is suspicious.</div>
  <div class="gal" id="gal"></div>
  <div class="leg"><a class="act" data-png="gallery" download>Download PNG</a></div>
 </div>
 <div id="plotTip"></div>
</section>
<section id="revs" hidden></section>
<div id="toast"></div>
<dialog id="meDlg"><form method="dialog" id="meForm">
 <h2>Who is reviewing?</h2>
 <div class="hint">Your initials (2 to 4 letters) go with every verdict you give in this browser tab. Each new tab asks again, so the next person to use this computer opens a new tab, or clicks Switch.</div>
 <label for="meIn">Initials</label><input type="text" id="meIn" maxlength="4" autocomplete="off" list="meList" style="text-transform:uppercase"><datalist id="meList"></datalist>
 <div id="meErr"></div>
 <div class="row"><button class="big ok" id="meGo" type="submit">Start reviewing</button></div>
</form></dialog>
<dialog id="mpcDlg"><form method="dialog" id="mpcForm">
 <h2>Export for the MPC</h2>
 <div class="hint">An ADES PSV file (station C51, WISE) of the confirmed detections that are not catalogued, one tracklet each
  (and, if ticked below, precoveries of catalogued asteroids under their designations),
  to submit at minorplanetcenter.net (it can be checked first with their PSV test page). The names go in the file's header.</div>
 <label for="mSub">Submitter name (required, e.g. J. Smith)</label><input type="text" id="mSub">
 <label for="mInst">Institution</label><input type="text" id="mInst">
 <label for="mMeas">Measurers, one per line (default: the submitter)</label><textarea id="mMeas" rows="2"></textarea>
 <label for="mObs">Observers, one per line (optional)</label><textarea id="mObs" rows="2"></textarea>
 <label for="mCom">Comment lines</label><textarea id="mCom" rows="2"></textarea>
 <label><input type="checkbox" id="mLikely"> Include the ones marked likely</label>
 <label><input type="checkbox" id="mPre"> Include precoveries of catalogued asteroids (earlier than the MPC's record, not in it, checked against JPL Horizons; run <code>neowise precovery</code> first)</label>
 <label><input type="checkbox" id="mAllPre"> … also those that barely improve the orbit (JPL already knows the 2010 position to better than 0.5″)</label>
 <label><input type="checkbox" id="mSky"> … also those only SkyBoT's match identifies (Horizons can't check them: JPL's orbit too uncertain in 2010)</label>
 <div id="mpcOut"></div>
 <div class="row"><button class="act" value="cancel">Close</button><button class="big ok" id="mpcGo" type="button">Write file</button></div>
</form></dialog>
<script>
const isBlind=v=>v==="todo"||v==="all";
let view="todo", items=[], sel=0, zoom=1, reveal=null, game=null, me=null, claimSkips=0;
try{me=sessionStorage.getItem("neofind.me")}catch(e){}
const enc=encodeURIComponent, byV=()=>$("#bySel").value, byQ=()=>byV()?"&by="+enc(byV()):"", meQ=()=>me?"&reviewer="+enc(me):"";
const RESULT_VIEWS=["confirmed","likely","notcat","rejected","results","disputed","skymap"];
const SORT_VIEWS=["all","confirmed","likely","notcat","rejected","results","disputed"]; // not To review
const SORTS=[["score","score, highest first"],["p_real","P(real), highest first"],["found","found, newest first"],["found_old","found, oldest first"],
 ["reviewed","verdict given, newest first"],["reviewed_old","verdict given, oldest first"],["observed","observation date"],["rate","rate, fastest first"],
 ["frames","frames, most first"],["w4","W4 score, highest first"],["bright","W3 magnitude, brightest first"]];
const BLIND_SORTS=["score","found","found_old","observed","rate","frames"]; // as the server's: nothing the blind All tab withholds
const SORT_DEFAULT={all:"random (default)",likely:"P(real) (default)",notcat:"P(real) (default)"};
const sortKey=v=>"neofind.sort."+v;
function fillSort(){
 const on=SORT_VIEWS.includes(view); $("#sortTog").hidden=!on; if(!on)return;
 const opts=SORTS.filter(([k])=>view!=="all"||BLIND_SORTS.includes(k));
 $("#sortSel").innerHTML=`<option value="">${SORT_DEFAULT[view]||"verdict given, newest first (default)"}</option>`+opts.map(([k,l])=>`<option value="${k}">${l}</option>`).join("");
 let v=""; try{v=localStorage.getItem(sortKey(view))||""}catch(e){}
 $("#sortSel").value=opts.some(([k])=>k===v)?v:"";
}
const sortQ=()=>SORT_VIEWS.includes(view)&&$("#sortSel").value?"&sort="+enc($("#sortSel").value):"";
const VNAME={confirmed:"confirmed",likely:"likely",rejected:"discarded"};
const vname=o=>o.unreviewed?"not reviewed":VNAME[o.verdict];
const $=s=>document.querySelector(s);
const fmt=(x,d)=>x==null?"–":Number(x).toFixed(d);
// arc (first to last frame used) and the time it spans: 1871″ -> 31.2′
const fmtArc=a=>a==null?"–":a>=60?`${(a/60).toFixed(1)}′`:`${a.toFixed(1)}″`;
const fmtSpan=h=>h==null?"–":h>=48?`${(h/24).toFixed(1)} days`:`${h.toFixed(1)} h`;
const arcSpan=c=>c.arc_arcsec==null?"–":`${fmtArc(c.arc_arcsec)} over ${fmtSpan(c.span_hours)}`;
function toast(m){const t=$("#toast");t.textContent=m;t.classList.add("show");clearTimeout(t._h);t._h=setTimeout(()=>t.classList.remove("show"),2600)}
async function api(path,body){const r=await fetch(path,body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{});
 const j=await r.json(); if(!r.ok) throw new Error(j.error||r.status); return j}
function catLabel(c){return c.status==="known"?(c.known_name||"catalogued asteroid"):c.status==="near-known"?"near "+(c.near||"a catalogued asteroid"):"not catalogued"}
function w4Label(c){return c.w4_score==null?"no W4":`W4 ${fmt(c.w4_score,1)}`}
async function refreshState(){
 // one at a time: polls that pile up on a busy server take the browser's few connections from the sheets and verdicts
 if(refreshState.busy) return; refreshState.busy=true;
 try{const s=await api("/api/state"+(me?"?reviewer="+enc(me):""));
  const st=s.state, dot=$("#dot"); dot.className="dot "+st.replace(/ /g,"-");
  let txt=st==="not running"?"Campaign not running":st[0].toUpperCase()+st.slice(1)+(s.reason?` — ${s.reason}`:"");
  const v=s.summary.visits||{}; txt+=` · ${(v.done||0)} visits searched`;
  if(s.summary.projected_days!=null) txt+=` · ~${s.summary.projected_days} days left`;
  else if(s.summary.projected_active_hours!=null) txt+=` · ~${s.summary.projected_active_hours.toLocaleString()} active hours left${s.summary.bands?" near the ecliptic":""}`;
  const wp=s.summary.wide_projection;
  if(wp) txt+=` · ~${wp.projected_active_hours.toLocaleString()} beyond it (${(100*wp.fraction_done).toFixed(1)}% done)`;
  if(s.counts.waiting) txt+=` · ${s.counts.waiting} detections waiting for blind sheets`;
  $("#stateText").textContent=txt;
  const b=$("#pauseBtn"); const paused=!!(s.control&&s.control.paused);
  b.hidden=false; b.textContent=paused?"Resume campaign":"Pause campaign"; b.dataset.a=paused?"resume":"pause";
  showScore(s.game); setNames(s.reviewer_names||[]);
  document.querySelectorAll("#tabs button").forEach(x=>x.querySelector("span").textContent=s.counts[x.dataset.v]==null?"":`(${s.counts[x.dataset.v]})`);
 }catch(e){$("#stateText").textContent="Review server unreachable"}
 finally{refreshState.busy=false}
}
function setNames(ns){
 const sel=$("#bySel"), cur=sel.value, want=["",...ns];
 if([...sel.options].map(o=>o.value).join()!==want.join()){
  sel.innerHTML=want.map(n=>`<option value="${esc(n)}">${n?esc(n):"everyone"}</option>`).join(""); sel.value=want.includes(cur)?cur:""}
 $("#meList").innerHTML=ns.map(n=>`<option value="${esc(n)}">`).join("")}
function setMe(v){me=v; try{sessionStorage.setItem("neofind.me",v)}catch(e){} $("#meName").textContent=v; if($("#meDlg").open) $("#meDlg").close(); reveal=null; refreshState(); if(isBlind(view)) load(false)}
function askMe(){$("#meIn").value=me||""; $("#meErr").textContent=""; $("#meDlg").showModal(); $("#meIn").focus()}
$("#meForm").onsubmit=e=>{const v=$("#meIn").value.trim().toUpperCase();
 if(!/^[A-Z]{2,4}$/.test(v)){e.preventDefault(); $("#meErr").textContent="Initials: 2 to 4 letters."; return}
 setMe(v); toast(`Reviewing as ${v}`)};
$("#meDlg").addEventListener("cancel",e=>{if(!me)e.preventDefault()});
$("#meBtn").onclick=askMe;
function accPct(a){return a.of?`${Math.round(100*a.right/a.of)}% of ${a.of}`:"none yet"}
function showScore(g){
 if(!g)return; game=g; $("#gameOn").checked=g.enabled; const el=$("#score"); el.hidden=!g.enabled; if(!g.enabled)return;
 const k=g.accuracy.known, d=g.accuracy.decoy;
 el.innerHTML=`<span title="Your points (${esc(me||"")}) for every card reviewed with Score & reveal on, by what it was worth to the search; more for a test card answered right"><b>${g.points}</b> pts · today <b>${g.today_points}</b> (${g.today_cards} cards)</span>
  <span title="Test cards answered right. Catalogued asteroids (right: confirm or likely): ${k.recent_right}/${k.recent_of} of the last ${k.recent_of}. Decoys (right: discard): ${d.recent_right}/${d.recent_of} of the last ${d.recent_of}.">Real ones kept: <b>${accPct(k)}</b> · Decoys caught: <b>${accPct(d)}</b></span>${wiseSpan(g.wise)}`}
function wiseSpan(w){
 if(!w||!w.of)return "";
 return ` <span title="Of the catalogued asteroids you confirmed or called likely (each counted once), how many WISE itself discovered in its 2010-11 survey: credited to WISE in JPL's Small-Body Database. Out of the ${w.of.toLocaleString()} with a credited discovery (numbered asteroids)${w.pending?`; ${w.pending.toLocaleString()} still to look up (Plots tab)`:""}.">WISE's own discoveries: <b>${w.wise.toLocaleString()}</b> (${(100*w.wise/w.of).toFixed(1)}%)</span>`}
function revealHtml(){
 if(!reveal||!isBlind(view)||!(game&&game.enabled))return "";
 const r=reveal, cls=r.correct===true?"ok":r.correct===false?"miss":"";
 return `<div class="reveal ${cls}"><div class="rh">The last card was</div><div class="rt"><b>${esc(r.title)}</b>
  ${r.test?`<span>${r.correct?"✓ right":"✗ miss"}</span>`:""}<span class="pts">+${r.points}</span></div>
  ${r.lines.map(l=>`<div class="rl">${esc(l)}</div>`).join("")}</div>`}
async function load(keep){
 const cur=items[sel]&&items[sel].id;
 const tok=load.tok=(load.tok||0)+1;
 const got=await api("/api/candidates?view="+view+meQ()+(isBlind(view)?"":byQ())+sortQ());
 if(tok!==load.tok) return; // a newer load (another tab or filter) replaced this one
 items=got;
 if(keep&&cur!=null){const i=items.findIndex(x=>x.id===cur); sel=i>=0?i:Math.min(sel,items.length-1)} else sel=Math.min(sel,Math.max(0,items.length-1));
 renderList(); renderDetail(); refreshState();
}
function renderList(){
 const L=$("#list");
 if(!items.length){L.innerHTML=`<div class="empty">${view==="todo"?"Nothing left to review here; any detections still waiting are in All.":view==="all"?"Nothing left to review.":"None yet."}</div>`;return}
 L.innerHTML=items.map((c,i)=>`<div class="item${i===sel?" sel":""}" data-i="${i}">
  <span class="t">${fmt(c.ra,4)} ${c.dec>=0?"+":""}${fmt(c.dec,4)}</span>
  <span class="pill ${c.verdict||""}">${c.verdict?VNAME[c.verdict]+(c.disputed?" ⚑":""):w4Label(c)}</span>
  <span class="s">score ${fmt(c.score,1)} · ${c.n_frames} fr · ${fmt(c.rate,3)}°/d${(c.copies||[]).length?` · found ${c.copies.length+1}×`:""}</span>${!isBlind(view)?`<span class="s cat">${catLabel(c)}${c.status!=="known"&&c.p_real!=null?` · <span title="P(real): how likely a real detection, from how its signal is spread over the frames">P ${fmt(c.p_real,2)}</span>`:""}${c.reviewers?`<span class="who">${esc(c.reviewers)}</span>`:""}</span>`:""}</div>`).join("");
 L.querySelectorAll(".item").forEach(e=>e.onclick=()=>{sel=+e.dataset.i;renderList();renderDetail()});
 const s=L.querySelector(".sel"); s&&s.scrollIntoView({block:"nearest"});
}
let resTable="";
async function loadResults(){
 const r=await api("/api/results"+(byV()?"?by="+enc(byV()):"")), cols=["known","near-known","suspect","unchecked"], rowsV=["confirmed","likely","rejected","unreviewed"];
 resTable=`<table class="res"><tr><th>Verdict \\ catalogue</th>${cols.map(c=>`<th>${c==="suspect"?"not catalogued":c}</th>`).join("")}</tr>`+
  rowsV.map(v=>`<tr><td>${VNAME[v]||v}</td>${cols.map(c=>`<td>${(r[v]||{})[c]||0}</td>`).join("")}</tr>`).join("")+"</table>";
}
function renderDetail(){
 const D=$("#detail"), c=items[sel];
 const head=(view==="results"?resTable:"")+revealHtml();
 if(!c){D.innerHTML=head+`<div class="empty">${isBlind(view)?"Nothing left to review. New detections appear as the campaign searches, and as blind sheets are made for visits searched earlier.":"Nothing here."}</div>`;return}
 const date=new Date((c.t_ref-40587)*86400000).toISOString().replace("T"," ").slice(0,16);
 D.innerHTML=head+`
 <div class="zoom">Zoom <button class="act" data-z="-1">−</button><button class="act" data-z="1">+</button>
  <span>${sel+1} of ${items.length}</span></div>
 <div class="sheet"><img id="img" alt="cutout sheet"></div>
 <div class="track" id="track"><div class="note">Flux in each frame: loading…</div></div>
 <dl>
  <div><dt>Position (J2000)</dt><dd>${fmt(c.ra,5)} ${c.dec>=0?"+":""}${fmt(c.dec,5)}</dd></div>
  <div><dt>Epoch (UTC)</dt><dd>${date}</dd></div>
  <div><dt>Rate · PA</dt><dd>${fmt(c.rate,3)} °/day · ${fmt(c.pa,1)}°</dd></div>
  <div><dt>Arc · time span</dt><dd title="first to last of the ${c.n_frames} frames the track was measured on${c.arc_arcsec!=null?": "+fmt(c.arc_arcsec,1)+"″ in "+fmt(c.span_hours,2)+" h":""}">${arcSpan(c)}</dd></div>
  <div><dt>W3 magnitude</dt><dd>${fmt(c.mag,2)}</dd></div>
  <div><dt>Track score (W3+W4)</dt><dd>${fmt(c.score,1)} on ${c.n_frames} frames</dd></div>
  ${!isBlind(view)&&c.p_real!=null?`<div><dt title="How likely this is a real detection, beyond its score: from the frames in the stack, how evenly the signal is spread over them, the agreement of their fluxes and of the even and odd half-stacks, and the frame-to-frame noise along the track. Learnt from catalogued asteroids, time-scrambled copies of the visits and the review (neowise rank).">P(real)</dt><dd>${fmt(c.p_real,2)}${c.status==="known"?' <span class="who">catalogued: a check</span>':""}</dd></div>`:""}
  <div><dt>W4 track score</dt><dd>${c.w4_score==null?"no W4 frames":fmt(c.w4_score,1)}</dd></div>
  ${!isBlind(view)?`<div><dt>Catalogue</dt><dd>${catLabel(c)}</dd></div>`:""}
  <div><dt>Verdict</dt><dd>${verdictHtml(c)}</dd></div>
 </dl>
 <div class="hint">${c.visit_dir} #${c.det}</div>
 ${copiesHtml(c)}
 <div class="verdict">
  <button class="big ok" id="bOk">Confirm (C)</button>
  <button class="big mid" id="bMid">Likely (L)</button>
  <button class="big bad" id="bBad">Discard (D)</button>
  ${mine(c)?'<button class="big skip" id="bUndo" title="Take back your own verdict">Undo (U)</button>':'<button class="big skip" id="bSkip">Skip (S)</button>'}
  <input type="text" id="note" placeholder="Note (optional)" value="${myNote(c).replace(/"/g,"&quot;")}">
 </div>
 <div class="hint">${isBlind(view)?"Blind: whether this is a catalogued asteroid is shown once it has a verdict.":"The catalogue match is shown because this detection has a verdict."} Upper row: each frame, stars and all. Lower row: the other frames' median subtracted. Green panel: the frames stacked along the track; blue: the even and odd frames stacked apart.
  Keys: C confirm · L likely · D discard · S/→ next · ← previous · U undo · +/− zoom.</div>
 <div class="hint sheetkey"><i class="sw" style="border-color:#ffb400"></i><b>Orange border:</b> the search left this frame out. Either its flux on the track was much brighter than the other frames' (a star, cosmic ray or latent image on the track), or the position is off the image or masked (dark blue pixels). Only frames without an orange border count toward the score, the <i class="sw" style="border-color:#3cdc5a"></i>green stack and the orbit fit. Worth a second look: the object plainly visible in an orange frame (a real detection dropped, which costs the orbit a position), or most frames orange (the detection rests on very few frames).<br><i class="sw" style="border-color:#3cdc5a"></i><b>Green border:</b> the stack of the used frames, smoothed to the PSF and stretched by its own noise, so a mover too faint for any one frame shows as a blob on the crosshair. Smoothing makes noise and artefacts look like blobs too, so check the <i class="sw" style="border-color:#3ca0dc"></i><b>blue-bordered</b> half-stacks (even and odd frames apart): a real mover sits on the crosshair in both; a blob in one half only, or off the crosshair, comes from one or two frames.<br><i class="sw" style="border-color:#c878ff"></i><b>Purple border</b> (not in the blind tabs, To review and All: shown once a detection has a verdict, so W4 can settle likely against confirmed; for visits whose W4 images could be had): the same three stacks in W4, from the W4 exposures of the same frames. W4 is a separate detector, so an artefact of the W3 one (a latent, a ghost, a bad pixel) doesn't show there, while an asteroid is usually as bright or brighter at 22 µm. W4's PSF is twice as wide and noisier, so a faint mover can be missing in W4 and still be real: a W4 blob on the crosshair supports it, an empty W4 stack on a bright W3 one is suspicious.</div>`;
 const img=$("#img"); img.onload=()=>{img.style.width=img.naturalWidth*zoom+"px"}; showSheet(c); showTrack(c);
 $("#bOk").onclick=()=>decide("confirmed"); $("#bMid").onclick=()=>decide("likely"); $("#bBad").onclick=()=>decide("rejected");
 $("#bSkip")&&($("#bSkip").onclick=()=>move(1)); $("#bUndo")&&($("#bUndo").onclick=()=>decide(null));
 D.querySelectorAll("[data-z]").forEach(b=>b.onclick=()=>setZoom(+b.dataset.z));
 if(isBlind(view)&&!c.decoy&&me) claimCur(c);
}
const mine=c=>(c.reviews||[]).some(x=>x.reviewer===me);
const myNote=c=>{const r=c.reviews||[]; if(!r.length) return c.note||""; const m=r.find(x=>x.reviewer===me); return (m&&m.note)||""};
function verdictHtml(c){
 if(!c.verdict) return "none";
 const rs=c.reviews||[], when=t=>(t||"").slice(0,16).replace("T"," ");
 let h=VNAME[c.verdict]+(c.disputed?' <span class="pill fail" title="Reviewers disagree; a confirmation wins">disputed</span>':"");
 if(rs.length<=1) return h+(rs[0]&&rs[0].reviewer?` by <b>${esc(rs[0].reviewer)}</b> <span class="who">${when(rs[0].at)}</span>`:"")+(c.note?" — "+esc(c.note):"");
 return h+rs.map(x=>`<br><b>${esc(x.reviewer||"?")}</b>: ${VNAME[x.verdict]}${x.note?" — "+esc(x.note):""} <span class="who">${when(x.at)}</span>`).join("")}
async function claimCur(c){
 // hold this detection while it is on screen; if someone has it open or judged it, move on
 let r; try{r=await api("/api/claim",{id:c.id,reviewer:me})}catch(e){return}
 if(r.ok){claimSkips=0; return}
 const i=items.indexOf(c); if(i<0||items[sel]!==c) return;
 items.splice(i,1);
 if(r.verdict) toast(`Already judged by ${r.by||"someone"} (${VNAME[r.verdict]}): taken off your list`);
 else{items.push(c); toast(`${r.by} has this one open: moved to the end of your list`)}
 if(++claimSkips>items.length){claimSkips=0; toast("Everything left is open in someone else's tab"); return}
 if(sel>=items.length) sel=0; renderList(); renderDetail()}
// The sheets of the detections next to the one on screen, fetched while it is being judged and kept as
// object URLs (the server sends no-store, so the browser's own cache can't be relied on).
const sheetCache=new Map(), sheetReady=new Map(), SHEET_KEEP=16;
// W4 stacks only off the blind tabs (once there's a verdict): the first look is W3 alone
const sheetUrl=c=>c.sheet_url||`/sheet/${c.id}.png${isBlind(view)?"":"?w4=1"}`;
function preload(url){
 if(!sheetCache.has(url)) sheetCache.set(url, fetch(url).then(r=>r.ok?r.blob():Promise.reject(r.status))
  .then(b=>{const u=URL.createObjectURL(b); sheetReady.set(url,u); return u})
  .catch(()=>{sheetCache.delete(url); return url}));
 return sheetCache.get(url)}
function preloadAround(){
 if(!items.length) return;
 const near=[0,1,2,-1].map(d=>items[(sel+d+items.length)%items.length]).filter(Boolean).map(sheetUrl);
 near.slice(1).forEach(preload);
 if(sheetCache.size<=SHEET_KEEP) return;
 const keep=new Set(near);
 for(const [u,p] of [...sheetCache]){
  if(sheetCache.size<=SHEET_KEEP) break;
  if(keep.has(u)) continue;
  sheetCache.delete(u); sheetReady.delete(u); p.then(x=>x.startsWith("blob:")&&URL.revokeObjectURL(x))}}
// Each frame's W3 and W4 flux along the track, and what else lies on it (/api/track), fetched like the sheets.
const trackCache=new Map();
function getTrack(c){
 if(!trackCache.has(c.id)) trackCache.set(c.id, api("/api/track?id="+c.id).catch(e=>{trackCache.delete(c.id); return {error:e.message}}));
 if(trackCache.size>SHEET_KEEP*2) trackCache.delete(trackCache.keys().next().value);
 return trackCache.get(c.id)}
function showTrack(c){
 getTrack(c).then(t=>{const el=$("#track"); if(el&&items[sel]===c) el.innerHTML=trackHtml(t);
  // the AllWISE lookup runs on the server in the background: asked again while this one is on screen
  if(t&&t.stars_pending){trackCache.delete(c.id); setTimeout(()=>{if(items[sel]===c) showTrack(c)},5000)}});
 if(items.length) [1,2,-1].map(d=>items[(sel+d+items.length)%items.length]).filter(Boolean).forEach(getTrack)}
const median=a=>{const s=[...a].sort((x,y)=>x-y), n=s.length; return n?(n%2?s[(n-1)/2]:(s[n/2-1]+s[n/2])/2):null};
function stripSvg(fs,key,col){
 const pts=fs.filter(f=>f[key]!=null); if(!pts.length) return "";
 const W=300,H=110,L=40,R=8,T=14,B=20, e=f=>f[key+"e"]||0;
 const t0=Math.min(...fs.map(f=>f.t_h)), t1=Math.max(...fs.map(f=>f.t_h)), dt=(t1-t0)||1;
 let lo=Math.min(0,...pts.map(f=>f[key]-e(f))), hi=Math.max(...pts.map(f=>f[key]+e(f))); if(hi<=lo) hi=lo+1; hi+=0.08*(hi-lo);
 const X=t=>L+(W-L-R)*(fs.length>1?(t-t0)/dt:0.5), Y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo));
 const med=median(pts.filter(f=>f.used).map(f=>f[key]));
 const tick=v=>`<line class="ax" x1="${L-3}" x2="${L}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${L-5}" y="${Y(v)+3}" text-anchor="end">${Math.round(v)}</text>`;
 // the background: the sky and anything static there are subtracted before the flux is measured, so it lies at 0;
 // the band above it is each frame's noise (1 sigma): a point above it sits above the background
 const xs=pts.map(f=>X(f.t_h)), n=xs.length, gap=n>1?(xs[n-1]-xs[0])/(n-1):20;
 const x0=i=>i?(xs[i-1]+xs[i])/2+1:Math.max(L,xs[0]-gap/2), x1=i=>i<n-1?(xs[i]+xs[i+1])/2-1:Math.min(W-R,xs[n-1]+gap/2);
 let g=pts.map((f,i)=>e(f)&&x1(i)>x0(i)?`<rect class="bg" x="${x0(i)}" width="${x1(i)-x0(i)}" y="${Y(e(f))}" height="${Y(0)-Y(e(f))}"><title>frame ${f.k}: the background's noise, 1σ = ${Math.round(e(f))}</title></rect>`:"").join("");
 g+=`<line class="bgl" x1="${L}" x2="${W-R}" y1="${Y(0)}" y2="${Y(0)}"><title>background (sky and static sources subtracted): 0</title></line><line class="ax" x1="${L}" x2="${L}" y1="${T}" y2="${H-B}"/>`+tick(0)+tick(hi/1.08>0?Math.round(hi/1.08):hi);
 if(med!=null) g+=`<line class="med" x1="${L}" x2="${W-R}" y1="${Y(med)}" y2="${Y(med)}"><title>median of the frames used: ${Math.round(med)}</title></line>`;
 for(const f of pts){const x=X(f.t_h), y=Y(f[key]);
  g+=`<g><title>frame ${f.k}${f.used?"":" (left out by the search)"}: ${key.toUpperCase()} ${Math.round(f[key])} ± ${Math.round(e(f))}${f.z!=null&&key==="w3"?" · z "+f.z.toFixed(1):""} · ${f.t_h.toFixed(2)} h</title>
   <line class="eb" stroke="${col}" x1="${x}" x2="${x}" y1="${Y(f[key]-e(f))}" y2="${Y(f[key]+e(f))}"/>
   <circle cx="${x}" cy="${y}" r="${f.used?4:4.5}" fill="${f.used?col:"var(--panel)"}" stroke="${col}" stroke-width="${f.used?1:2}"/>
   <circle cx="${x}" cy="${y}" r="10" fill="transparent"/>
   ${fs.length<=16?`<text x="${x}" y="${H-B+12}" text-anchor="middle">${f.k}</text>`:""}</g>`}
 return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${key.toUpperCase()} flux in each frame">${g}<text x="${W-R}" y="10" text-anchor="end">by frame, in time order →</text></svg>`}
function jumps(fs){
 // frames well off the others: more than 4 sigma and a factor 1.5 from the median of the frames used
 const out=[], m3=median(fs.filter(f=>f.used&&f.w3!=null).map(f=>f.w3)), m4=median(fs.filter(f=>f.used&&f.w4!=null).map(f=>f.w4));
 const mag=(a,b)=>a>0&&b>0?-2.5*Math.log10(a/b):null, s=x=>x==null?"–":Math.abs(x).toFixed(1)+" mag "+(x<0?"brighter":"fainter");
 for(const f of fs){
  if(f.w3==null||!m3||!f.w3e) continue;
  if(Math.abs(f.w3-m3)>4*f.w3e&&(f.w3>1.5*m3||f.w3<m3/1.5)){
   const w4=f.w4!=null&&m4?(Math.abs(f.w4-m4)>3*(f.w4e||1e9)?s(mag(f.w4,m4)):"no change"):"no W4";
   out.push(`frame ${f.k}: W3 ${s(mag(f.w3,m3))}, W4 ${w4}`)}}
 return out}
function trackHtml(t){
 if(!t||t.error) return `<div class="note">Flux in each frame: not available${t&&t.error?" ("+esc(t.error)+")":""}.</div>`;
 const fs=t.frames||[];
 let h="";
 if(fs.length){
  const w4=fs.some(f=>f.w4!=null);
  h+=`<div class="strips"><div class="strip"><h4>W3 flux in each frame</h4>${stripSvg(fs,"w3","var(--cat)")}</div>`+
   (w4?`<div class="strip"><h4>W4 flux in each frame${t.w4_snr!=null?` · stacked SNR ${t.w4_snr.toFixed(1)}`:""}</h4>${stripSvg(fs,"w4","var(--aqua)")}</div>`:"")+`</div>`;
  const j=jumps(fs);
  h+=`<div class="note">Filled: frames the search used; hollow: left out (orange border on the sheet). Dashed: median of the frames used. Solid line at 0: the background (sky and static sources are subtracted before the flux is measured); grey band: its noise (1σ) in each frame. A W4 frame is seldom 3σ on its own: W4 is detected by adding the frames (stacked SNR in its heading).`+
   (j.length?` <b>Off the others:</b> ${j.join("; ")}. Both bands up: usually something warm on the track (another asteroid); W3 alone: a star or an artefact.`:"")+`</div>`;
 } else h+=`<div class="note">No per-frame photometry for this detection.</div>`;
 const cr=(t.crossing||[]).map(x=>`<span class="warn">${esc(x.name)}</span> crosses it in frame ${x.frame} (${x.sep}″${x.v!=null?", V "+x.v.toFixed(1):""})`);
 const st=t.stars==null?[]:t.stars.map(x=>`${esc(x.name)} ${x.sep}″ off in frame ${x.frame} (W3 ${x.w3!=null?x.w3.toFixed(1):"–"}${x.w3snr!=null&&x.w3snr<5?" lim":""}, W4 ${x.w4!=null?x.w4.toFixed(1):"–"}${x.w4snr!=null&&x.w4snr<5?" lim":""})`);
 const stTxt=t.stars_pending?"AllWISE: looking up…":t.stars==null?`AllWISE not looked up${t.stars_error?" ("+esc(t.stars_error)+"; tried again next time)":""}`:
  (st.length?st.join("; "):`no AllWISE source detected in W3 or W4 within ${t.star_arcsec}″`);
 h+=`<div class="near"><b>Near the track:</b> ${cr.length?cr.join("; "):`no other catalogued asteroid within ${t.cross_arcsec}″ in any frame`} · ${stTxt}.</div>`;
 return h}
function showSheet(c){
 const img=$("#img"); if(!img) return;
 const url=sheetUrl(c), ready=sheetReady.get(url);
 if(ready) img.src=ready; else preload(url).then(u=>{if(items[sel]===c&&$("#img")===img) img.src=u});
 preloadAround()}
function putReveal(){
 const D=$("#detail"), old=D.querySelector(".reveal"), h=revealHtml();
 if(old) old.outerHTML=h; else if(h) D.insertAdjacentHTML("afterbegin",h)}
function setZoom(d){zoom=Math.min(3,Math.max(0.5,zoom+d*0.25));const i=$("#img");i&&(i.style.width=i.naturalWidth*zoom+"px")}
function move(d){if(!items.length)return; sel=(sel+d+items.length)%items.length; renderList(); renderDetail()}
function copiesHtml(c){
 const cp=c.copies||[]; if(!cp.length) return "";
 const when=t=>new Date((t-40587)*86400000).toISOString().replace("T"," ").slice(0,16);
 const field=d=>{const p=d.split("/"); return p[p.length-2].replace(/_s[\d.]+_w3$/,"")};
 return `<details class="copies"><summary>Also found in ${cp.length} other search${cp.length>1?"es":""}: the same object by position and motion.
  Your verdict applies to all ${cp.length+1}, and all their positions go into one orbit fit.</summary>
  ${cp.map(x=>`<div class="copy"><div class="s">${field(x.visit_dir)} #${x.det} · ${when(x.t_ref)} UTC · score ${fmt(x.score,1)} on ${x.n_frames} fr</div>
   <div class="sheet"><img loading="lazy" src="/sheet/${x.id}.png${isBlind(view)?"":"?w4=1"}" alt="cutout sheet of the copy"></div></div>`).join("")}</details>`;
}
async function decide(v){
 const c=items[sel]; if(!c)return;
 if(!me){askMe(); return}
 if(c.decoy&&!v)return;
 const note=($("#note")||{}).value||"";
 if(isBlind(view)&&v) return decideAhead(c,v,note);
 try{const res=await api("/api/verdict",{id:c.id,verdict:v,note,reviewer:me});
  if(res.game&&res.game.stats)showScore(res.game.stats);
  reveal=res.game&&res.game.reveal||null;
  const nc=(c.copies||[]).length, all=nc?` (all ${nc+1} copies)`:"";
  const oth=(res.others||[]).map(x=>`${x.reviewer||"?"} (${VNAME[x.verdict]})`).join(", ");
  toast((v==="confirmed"?"Confirmed — added to confirmed.csv":v==="likely"?"Likely — added to confirmed.csv":v==="rejected"?"Discarded":"Your verdict removed")+all+
   (v&&oth?` · also judged by ${oth}`:""));
  if(view==="results") await loadResults();
  if(isBlind(view)&&v){items.splice(sel,1); if(sel>=items.length)sel=Math.max(0,items.length-1); renderList(); renderDetail(); refreshState()}
  else await load(true);
 }catch(e){toast("Error: "+e.message)}
}
async function decideAhead(c,v,note){
 // the next card goes up now (its sheet already fetched); the verdict is saved behind it
 const i=items.indexOf(c), was=view, seq=decideAhead.seq=(decideAhead.seq||0)+1;
 items.splice(i,1); if(sel>=items.length) sel=Math.max(0,items.length-1);
 reveal=null; renderList(); renderDetail();
 try{const res=await api("/api/verdict",{id:c.id,verdict:v,note,reviewer:me});
  if(res.game&&res.game.stats) showScore(res.game.stats);
  if(seq===decideAhead.seq){reveal=res.game&&res.game.reveal||null; if(view===was) putReveal()}
  const nc=(c.copies||[]).length, all=nc?` (all ${nc+1} copies)`:"";
  const oth=(res.others||[]).map(x=>`${x.reviewer||"?"} (${VNAME[x.verdict]})`).join(", ");
  toast((v==="confirmed"?"Confirmed — added to confirmed.csv":v==="likely"?"Likely — added to confirmed.csv":"Discarded")+all+
   (oth?` · also judged by ${oth}`:""));
  refreshState();
 }catch(e){
  if(view===was&&!items.includes(c)){items.splice(Math.min(i,items.length),0,c); renderList()}
  toast("Not saved ("+e.message+"): put back in the list")}
}
document.addEventListener("keydown",e=>{
 if(e.target.id==="note"){if(e.key==="Enter")decide("confirmed");if(e.key==="Escape")e.target.blur();return}
 if(view==="skymap"||view==="plots"||view==="reviewers"||$("#mpcDlg").open||$("#meDlg").open||/^(INPUT|TEXTAREA)$/.test(e.target.tagName))return;
 const k=e.key.toLowerCase();
 if(k==="c")decide("confirmed");else if(k==="l")decide("likely");else if(k==="d")decide("rejected");else if(k==="u")decide(null);
 else if(k==="s"||k==="arrowright"||k==="j")move(1);else if(k==="arrowleft"||k==="k")move(-1);
 else if(k==="+"||k==="=")setZoom(1);else if(k==="-")setZoom(-1);
});
function showTab(v){
 document.querySelectorAll("#tabs button").forEach(x=>x.classList.toggle("on",x.dataset.v===v));
 view=v; sel=0; $("main").hidden=v==="skymap"||v==="plots"||v==="reviewers"; $("#sky").hidden=v!=="skymap"; $("#plots").hidden=v!=="plots";
 $("#revs").hidden=v!=="reviewers"; $("#byTog").hidden=!RESULT_VIEWS.includes(v); fillSort()}
document.querySelectorAll("#tabs button").forEach(b=>b.onclick=async()=>{
 showTab(b.dataset.v); if(view==="skymap") return drawSky(); if(view==="plots") return drawPlots(); if(view==="reviewers") return drawReviewers();
 if(view==="results") await loadResults(); load(false)});
$("#sortSel").onchange=()=>{try{localStorage.setItem(sortKey(view),$("#sortSel").value)}catch(e){} sel=0; load(false)};
$("#bySel").onchange=async()=>{if(view==="skymap") return drawSky(); if(view==="results") await loadResults(); if(RESULT_VIEWS.includes(view)) load(false)};
async function drawReviewers(){
 const R=await api("/api/reviewers"), el=$("#revs");
 const pct=a=>a&&a.of?`${Math.round(100*a.right/a.of)}% <span class="s">of ${a.of}</span>`:"–";
 const n=x=>(x||0).toLocaleString(), day=t=>t?t.slice(0,10):"–";
 const spark=v=>{const mx=Math.max(1,...v), W=150, H=28, bw=W/v.length;
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="verdicts per day, last 30 days">`+v.map((k,i)=>{const h=k?Math.max(2,H*k/mx):1;
   return `<rect x="${(i*bw+0.5).toFixed(1)}" y="${(H-h).toFixed(1)}" width="${Math.max(1,bw-1.5).toFixed(1)}" height="${h.toFixed(1)}" rx="1"${k?"":' class="z"'}><title>${R.days[i]}: ${k} verdict${k===1?"":"s"}</title></rect>`}).join("")+"</svg>"};
 let h=`<div class="card"><h2>Reviewers</h2><div class="hint">Each reviewer's own verdicts (a detection two people judged counts for both). Possible discoveries: confirmed or likely and not catalogued. Real ones kept and decoys caught: the test cards, with Score &amp; reveal on. Click the initials for that reviewer's results.</div>`;
 h+=R.reviewers.length?`<table><tr><th>Reviewer</th><th>Confirmed</th><th>Likely</th><th>Discarded</th><th>Total</th><th>Possible discoveries</th><th>Real ones kept</th><th>Decoys caught</th><th>Points</th><th>First</th><th>Last</th><th>Last 30 days</th></tr>`+
  R.reviewers.map(o=>`<tr><td>${o.reviewer?`<a href="#" data-by="${esc(o.reviewer)}"><b>${esc(o.reviewer)}</b></a>`:"(no initials)"}</td><td>${n(o.confirmed)}</td><td>${n(o.likely)}</td><td>${n(o.rejected)}</td><td><b>${n(o.total)}</b></td><td>${n(o.notcat)}</td>
   <td>${pct(o.game&&o.game.known)}</td><td>${pct(o.game&&o.game.decoy)}</td><td>${o.game?n(o.game.points):"–"}</td><td>${day(o.first)}</td><td>${day(o.last)}</td><td>${spark(o.per_day)}</td></tr>`).join("")+"</table>"
  :`<div class="empty">No verdicts yet.</div>`;
 h+=`</div><div class="card"><h2>Agreement</h2><div class="hint">Detections two reviewers both judged (two tabs at the same moment, or a second look from a result tab), and how often they agreed. ${R.disputed?`${n(R.disputed)} disputed: see the Disputed tab.`:"None disputed."}</div>`+
  (R.pairs.length?`<table><tr><th>Reviewers</th><th>Both judged</th><th>Same verdict</th></tr>${R.pairs.map(p=>`<tr><td>${esc(p.a||"?")} &amp; ${esc(p.b||"?")}</td><td>${n(p.n)}</td><td>${Math.round(100*p.same/p.n)}%</td></tr>`).join("")}</table>`:"")+"</div>";
 el.innerHTML=h;
 el.querySelectorAll("[data-by]").forEach(a=>a.onclick=async e=>{e.preventDefault(); $("#bySel").value=a.dataset.by; showTab("results"); await loadResults(); load(false)})}
// ---- sky map: Hammer-Aitoff, RA 180 in the middle, increasing to the left
const R2=Math.SQRT2, SW=1000, SH=520, SX=SW/2/(2*R2)*0.97, SY=SX;
function hammer(ra,dec){const l=-(((ra%360)+360)%360-180)*Math.PI/180, p=dec*Math.PI/180, d=Math.sqrt(1+Math.cos(p)*Math.cos(l/2));
 return [SW/2+SX*2*R2*Math.cos(p)*Math.sin(l/2)/d, SH/2-SY*R2*Math.sin(p)/d]}
function eclPts(beta){const e=23.4392911*Math.PI/180, b=beta*Math.PI/180, out=[];
 for(let k=0;k<=360;k++){const L=k*Math.PI/180;
  const dec=Math.asin(Math.sin(b)*Math.cos(e)+Math.cos(b)*Math.sin(e)*Math.sin(L));
  const ra=Math.atan2(Math.sin(L)*Math.cos(e)-Math.tan(b)*Math.sin(e),Math.cos(L))*180/Math.PI;
  out.push([(ra+360)%360,dec*180/Math.PI])}return out}
function line(pts){let d="",prev=null;for(const [ra,dec] of pts){const [x,y]=hammer(ra,dec);
 d+=(prev==null||Math.abs(x-prev)>SW/3?"M":"L")+x.toFixed(1)+" "+y.toFixed(1);prev=x}return d}
let skyData=null;
async function drawSky(){
 const only=$("#skyNew").checked, likely=$("#skyLikely").checked, q=`uncatalogued=${only?1:0}&likely=${likely?1:0}${allQ()}${byQ()}`;
 $("#skyPng").href="/skymap.png?"+q;
 skyData=await api("/api/skymap?"+q); const D=skyData, svg=$("#skySvg");
 let g="";
 for(let ra=0;ra<360;ra+=30){const pts=[];for(let dec=-90;dec<=90;dec+=3)pts.push([ra===180?179.999:ra,dec]);g+=`<path class="grid" d="${line(pts)}"/>`}
 for(let dec=-60;dec<=60;dec+=30){const pts=[];for(let ra=0.001;ra<=360;ra+=3)pts.push([ra,dec]);g+=`<path class="grid" d="${line(pts)}"/>`}
 g+=`<ellipse class="grid" cx="${SW/2}" cy="${SH/2}" rx="${SX*2*R2}" ry="${SY*R2}" style="stroke:var(--mute)"/>`;
 for(let ra=0;ra<360;ra+=60){const [x,y]=hammer(ra===180?179.999:ra,0);g+=`<text class="lab" x="${x+3}" y="${y-4}">${ra}°</text>`}
 for(const dec of [-60,-30,30,60]){const [x,y]=hammer(180,dec);g+=`<text class="lab" x="${x+4}" y="${y-4}">${dec>0?"+":""}${dec}°</text>`}
 g+=`<path fill="var(--field)" d="${D.searched.map(([ra,dec])=>{const [x,y]=hammer(ra,dec);return `M${(x-2.5).toFixed(1)} ${(y-2.5).toFixed(1)}h5v5h-5z`}).join("")}"/>`;
 g+=`<path class="ecl" d="${line(eclPts(0))}"/>`;
 if(D.lat_max) g+=`<path class="band" d="${line(eclPts(D.lat_max))}"/><path class="band" d="${line(eclPts(-D.lat_max))}"/>`;
 const cc=D.objects.filter(isCatConf), heat=cc.length>HEAT_MIN, cells=heat?heatCells(cc,o=>hammer(o.ra,o.dec)[0],o=>hammer(o.ra,o.dec)[1],5):[];
 if(heat) g+=heatSvg(cells,5,"viridis");
 const objs=D.objects.filter(o=>!(heat&&isCatConf(o))).sort((a,b)=>(a.catalogue==="not catalogued")-(b.catalogue==="not catalogued"));
 g+=objs.map(o=>{const [x,y]=hammer(o.ra,o.dec), c=o.catalogue==="not catalogued"?"var(--new)":"var(--cat)";
  const dot=o.verdict==="likely"?ring(x,y,5,c,2)
   :`<circle class="dot" cx="${x}" cy="${y}" r="5" fill="${c}" stroke="var(--panel)" stroke-width="1.5"/>`;
  return `<g class="pt" data-id="${o.id}"><circle cx="${x}" cy="${y}" r="10" fill="transparent"/>${dot}</g>`}).join("");
 svg.innerHTML=g;
 heatLegend($("#sky .leg"),heat?[[catConfLabel(),cc.length,heatMax(cells)]]:[]);
 if(heat) heatTips(svg,cells,c=>heatNames(c,"confirmed catalogued detections"),"#skyTip","#skyWrap");
 const n=D.objects.length, nn=D.objects.filter(o=>o.catalogue==="not catalogued").length;
 $("#skyCount").textContent=`${n} shown (${nn} not catalogued) · ${D.searched.length} fields searched`;
 const tip=$("#skyTip"), byId=Object.fromEntries(D.objects.map(o=>[o.id,o]));
 const label=o=>o.catalogue==="not catalogued"?(o.near?"not catalogued, near "+o.near:"not catalogued"):(o.known_name||"catalogued asteroid");
 const when=o=>new Date((o.t_ref-40587)*86400000).toISOString().slice(0,16).replace("T"," ");
 svg.querySelectorAll(".pt").forEach(el=>{const o=byId[el.dataset.id];
  el.onmousemove=ev=>{const r=$("#skyWrap").getBoundingClientRect();
   tip.innerHTML=`<b>${esc(label(o))}</b><br>${vname(o)} · RA ${fmt(o.ra,3)} Dec ${o.dec>=0?"+":""}${fmt(o.dec,3)}<br>${when(o)} UTC · ${fmt(o.rate,3)}°/day<br><i>click to open</i>`;
   tip.style.display="block"; let lx=ev.clientX-r.left+14; if(lx>r.width-220) lx=ev.clientX-r.left-230;
   tip.style.left=lx+"px"; tip.style.top=(ev.clientY-r.top+12)+"px"};
  el.onmouseleave=()=>tip.style.display="none";
  el.onclick=()=>openCandidate(o)});
 $("#skyTable div").innerHTML=`<table><tr><th>Object</th><th>Verdict</th><th>RA</th><th>Dec</th><th>Epoch (UTC)</th><th>Rate °/day</th></tr>`+
  D.objects.map(o=>`<tr><td>${esc(label(o))}</td><td>${vname(o)}</td><td>${fmt(o.ra,4)}</td><td>${fmt(o.dec,4)}</td><td>${when(o)}</td><td>${fmt(o.rate,3)}</td></tr>`).join("")+"</table>";
}
async function openCandidate(o){
 $("#skyTip").style.display="none"; $("#plotTip").style.display="none";
 showTab(o.unreviewed?"all":o.catalogue==="not catalogued"?"notcat":o.verdict); await load(false);
 const i=items.findIndex(c=>c.id===o.id); if(i>=0){sel=i; renderList(); renderDetail()}}
$("#skyNew").onchange=drawSky; $("#skyLikely").onchange=drawSky;
// ---- plots: small SVG charts with a hover tip; points that are detections open them
function ticks(lo,hi,log){
 if(log){const t=[];for(let e=Math.floor(Math.log10(lo));e<=Math.ceil(Math.log10(hi));e++)for(const m of [1,2,5]){const v=m*10**e;if(v>=lo*0.999&&v<=hi*1.001)t.push(v)}return t}
 const p=10**Math.floor(Math.log10((hi-lo)/5||1)), step=[1,2,2.5,5,10].map(m=>m*p).find(s=>(hi-lo)/s<=6), t=[];
 for(let v=Math.ceil(lo/step-1e-9)*step;v<=hi+1e-9;v+=step)t.push(+v.toFixed(6));return t}
function frame(svg,o){ // o: x/y [lo,hi], xlog, ylog, flipX, xlab, ylab, ycats
 const [w,h]=svg.getAttribute("viewBox").split(" ").slice(2).map(Number), m={l:o.ycats?110:50,r:12,t:8,b:o.b??40}, W=w-m.l-m.r, H=h-m.t-m.b;
 const f=(v,[a,b],log)=>log?(Math.log10(v)-Math.log10(a))/(Math.log10(b)-Math.log10(a)):(v-a)/(b-a);
 const X=v=>m.l+W*(o.flipX?1-f(v,o.x,o.xlog):f(v,o.x,o.xlog)), Y=v=>m.t+H*(1-f(v,o.y,o.ylog));
 let g=`<defs><clipPath id="clip_${svg.id}"><rect x="${m.l}" y="${m.t}" width="${W}" height="${H}"/></clipPath></defs>`;
 const xt=o.xcats?o.xcats.map((c,i)=>[i,c]):(o.xticks||ticks(...o.x,o.xlog)).map(t=>[t,o.xfmt?o.xfmt(t):+t.toPrecision(3)]);
 for(const [t,l] of xt)g+=`<line class="grid" x1="${X(t)}" x2="${X(t)}" y1="${m.t}" y2="${m.t+H}"/><text class="lab" x="${X(t)}" y="${m.t+H+14}" text-anchor="middle">${esc(l)}</text>`;
 const yt=o.ycats?o.ycats.map((c,i)=>[i,c]):(o.yticks||ticks(...o.y,o.ylog)).map(t=>[t,+t.toPrecision(3)]);
 for(const [t,l] of yt)g+=`<line class="grid" x1="${m.l}" x2="${m.l+W}" y1="${Y(t)}" y2="${Y(t)}"/><text class="lab" x="${m.l-6}" y="${Y(t)+4}" text-anchor="end">${esc(l)}</text>`;
 g+=`<line class="axis" x1="${m.l}" x2="${m.l+W}" y1="${m.t+H}" y2="${m.t+H}"/><line class="axis" x1="${m.l}" x2="${m.l}" y1="${m.t}" y2="${m.t+H}"/>`;
 if(o.xlab)g+=`<text class="ttl" x="${m.l+W/2}" y="${h-4}" text-anchor="middle">${o.xlab}</text>`;
 if(o.ylab)g+=`<text class="ttl" transform="translate(12 ${m.t+H/2}) rotate(-90)" text-anchor="middle">${o.ylab}</text>`;
 return {X,Y,g,clip:`clip-path="url(#clip_${svg.id})"`}}
function tips(svg,items,label,click){
 svg.querySelectorAll("[data-k]").forEach(el=>{const it=items[+el.dataset.k], tip=$("#plotTip");
  el.onmousemove=ev=>{const r=$("#plots").getBoundingClientRect(); tip.innerHTML=label(it); tip.style.display="block";
   let lx=ev.clientX-r.left+14; if(lx>r.width-260) lx=ev.clientX-r.left-270;
   tip.style.left=lx+"px"; tip.style.top=(ev.clientY-r.top+12)+"px"};
  el.onmouseleave=()=>tip.style.display="none";
  if(click){el.classList.add("click"); el.onclick=()=>click(it)}})}
const pct=x=>x==null?"–":(100*x).toFixed(0)+"%";
// ---- heatmaps: more than HEAT_MIN points of one kind are drawn as their density, on a log scale:
// viridis (purple few, yellow many), or a grey background's one hue (more: darker)
const HEAT_MIN=500;
const VIRIDIS=["#440154","#482878","#3e4a89","#31688e","#26828e","#1f9e89","#35b779","#6ece58","#b5de2b","#fde725"];
function viridis(t){const x=Math.min(1,Math.max(0,t))*(VIRIDIS.length-1), k=Math.min(VIRIDIS.length-2,Math.floor(x)), f=x-k;
 const a=VIRIDIS[k], b=VIRIDIS[k+1], ch=(h,i)=>parseInt(h.slice(1+2*i,3+2*i),16);
 return "#"+[0,1,2].map(i=>Math.round(ch(a,i)+(ch(b,i)-ch(a,i))*f).toString(16).padStart(2,"0")).join("")}
function heatCells(pts,X,Y,cell){const m=new Map();
 for(const p of pts){const x=X(p),y=Y(p); if(!isFinite(x)||!isFinite(y))continue;
  const i=Math.floor(x/cell),j=Math.floor(y/cell),k=i+","+j; let c=m.get(k);
  if(!c){c={i,j,n:0,items:[]};m.set(k,c)} c.n++; if(c.items.length<3)c.items.push(p)}
 return [...m.values()]}
function heatMax(cells){let mx=1;for(const c of cells)mx=Math.max(mx,c.n);return mx}
function heatSvg(cells,cell,color,lo=0.14,hi=1,off=0){const L=Math.log(Math.max(2,heatMax(cells))); // off: where its cells start in heatTips' list
 return cells.map((c,h)=>{const t=Math.log(c.n)/L, f=color==="viridis"?`fill="${viridis(t)}"`:`fill="${color}" fill-opacity="${(lo+(hi-lo)*Math.log(1+c.n)/Math.log(1+heatMax(cells))).toFixed(2)}"`;
  return `<rect data-h="${h+off}" x="${(c.i*cell).toFixed(1)}" y="${(c.j*cell).toFixed(1)}" width="${cell}" height="${cell}" ${f}/>`}).join("")}
// a ring (a likely detection) with a halo in the panel's colour, to stand out on a heatmap
const ring=(x,y,r,c,w)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="none" stroke="var(--panel)" stroke-width="${w+2.4}"/><circle class="dot" cx="${x}" cy="${y}" r="${r}" fill="none" stroke="${c}" stroke-width="${w}"/>`;
function heatTips(svg,cells,label,tipSel,wrapSel){const tip=$(tipSel||"#plotTip"), wrap=$(wrapSel||"#plots");
 svg.querySelectorAll("[data-h]").forEach(el=>{const c=cells[+el.dataset.h];
  el.onmousemove=ev=>{const r=wrap.getBoundingClientRect(); tip.innerHTML=label(c); tip.style.display="block";
   let lx=ev.clientX-r.left+14; if(lx>r.width-260) lx=ev.clientX-r.left-270; tip.style.left=lx+"px"; tip.style.top=(ev.clientY-r.top+12)+"px"};
  el.onmouseleave=()=>tip.style.display="none"})}
const heatNames=(c,what)=>`<b>${c.n} ${what}</b>`+(c.items.length?"<br>"+c.items.map(o=>esc(o.known_name||"catalogued asteroid")).join("<br>")+(c.n>c.items.length?`<br>and ${c.n-c.items.length} more`:""):"");
// the legend: a shaded key in place of the dots when a heatmap is drawn
function heatLegend(leg,keys){if(!leg)return; leg.querySelectorAll(".catdot").forEach(e=>e.hidden=keys.length>0);
 const h=leg.querySelector(".heatleg"); if(h) h.innerHTML=keys.map(([what,n,mx,grey])=>`<i class="heatkey ${grey?"grey":"viridis"}"></i>${what} (${n}; number per cell, 1–${mx}${grey?"":": purple few, yellow many"})`).join(" &nbsp; ")}
const isCatConf=o=>o.catalogue!=="not catalogued"&&o.verdict==="confirmed";
function binLabel(b,unit){return b.lo==null?`below ${b.hi}${unit}`:b.hi==null?`${b.lo}${unit} and above`:`${b.lo}–${b.hi}${unit}`}
function fracChart(svg,bins,o){
 const F=frame(svg,o); let g=F.g, path="";
 bins.forEach((b,i)=>{const x=F.X(b.x),y=F.Y(100*b.frac); path+=(i?"L":"M")+x.toFixed(1)+" "+y.toFixed(1);
  g+=`<line x1="${x}" x2="${x}" y1="${F.Y(100*b.lo68)}" y2="${F.Y(100*b.hi68)}" stroke="var(--cat)" stroke-width="1.5"/>`});
 g+=`<path d="${path}" fill="none" stroke="var(--cat)" stroke-width="2"/>`;
 g+=bins.map((b,i)=>`<g data-k="${i}"><circle cx="${F.X(b.x)}" cy="${F.Y(100*b.frac)}" r="11" fill="transparent"/><circle cx="${F.X(b.x)}" cy="${F.Y(100*b.frac)}" r="4.5" fill="var(--cat)" stroke="var(--panel)" stroke-width="1.5"/></g>`).join("");
 svg.innerHTML=g; tips(svg,bins,b=>`<b>${o.what} ${binLabel(b,o.unit)}</b><br>${b.found} of ${b.n} ${o.verb||"found"} (${pct(b.frac)})<br>68% interval ${pct(b.lo68)}–${pct(b.hi68)}`)}
function catLabelM(o){return o.catalogue==="not catalogued"?(o.near?"not catalogued, near "+o.near:"not catalogued"):(o.known_name||"catalogued asteroid")}
function motionChart(svg,M,zoom){
 const ref=M.main_belt, os=M.objects; let x,y;
 if(zoom&&ref){x=[ref.vl-8*ref.sl,ref.vl+8*ref.sl]; y=[ref.vb-8*ref.sb,ref.vb+8*ref.sb]}
 else{const vx=os.map(o=>o.vl).concat([0]), vy=os.map(o=>o.vb).concat([0]), px=(Math.max(...vx)-Math.min(...vx))*0.06+0.05, py=(Math.max(...vy)-Math.min(...vy))*0.06+0.05;
  x=[Math.min(...vx)-px,Math.max(...vx)+px]; y=[Math.min(...vy)-py,Math.max(...vy)+py]}
 const F=frame(svg,{x,y,xlab:"along the ecliptic, dλ cos β / dt (°/day)",ylab:"across it, dβ / dt (°/day)"});
 let g=F.g+`<g ${F.clip}>`;
 if(x[0]<0&&x[1]>0)g+=`<line class="axis" x1="${F.X(0)}" x2="${F.X(0)}" y1="${F.Y(y[0])}" y2="${F.Y(y[1])}"/>`;
 if(y[0]<0&&y[1]>0)g+=`<line class="axis" x1="${F.X(x[0])}" x2="${F.X(x[1])}" y1="${F.Y(0)}" y2="${F.Y(0)}"/>`;
 if(ref){let d="";for(let k=0;k<=72;k++){const t=k/72*2*Math.PI;d+=(k?"L":"M")+F.X(ref.vl+5*ref.sl*Math.cos(t)).toFixed(1)+" "+F.Y(ref.vb+5*ref.sb*Math.sin(t)).toFixed(1)}g+=`<path class="ref" d="${d}"/>`}
 const cc=os.filter(isCatConf), heat=cc.length>HEAT_MIN, cells=heat?heatCells(cc,o=>F.X(o.vl),o=>F.Y(o.vb),5):[];
 if(heat) g+=heatSvg(cells,5,"viridis");
 const order=os.map((o,i)=>i).filter(i=>!(heat&&isCatConf(os[i]))).sort((a,b)=>(os[a].catalogue==="not catalogued")-(os[b].catalogue==="not catalogued"));
 for(const i of order){const o=os[i], X=F.X(o.vl), Y=F.Y(o.vb), nw=o.catalogue==="not catalogued", c=nw?"var(--new)":"var(--cat)", r=nw?5.5:3.2;
  const dot=o.verdict==="likely"?ring(X,Y,r,c,1.8):`<circle cx="${X}" cy="${Y}" r="${r}" fill="${c}" stroke="var(--panel)" stroke-width="1"/>`;
  g+=`<g data-k="${i}"><circle cx="${X}" cy="${Y}" r="${nw?11:7}" fill="transparent"/>${dot}</g>`;
  if(nw&&(o.sigma||0)>(zoom?1.4:5))g+=`<text class="ttl" x="${X+7}" y="${Y-6}">#${o.id}</text>`}
 svg.innerHTML=g+"</g>";
 tips(svg,os,o=>`<b>${esc(catLabelM(o))}</b> #${o.id}${o.class?" · "+o.class:""}<br>${vname(o)} · ${fmt(o.rate,3)}°/day at PA ${fmt(o.pa,0)}°<br>arc ${arcSpan(o)} (${o.n_frames} frames)<br>`+
  `${fmt(o.vl,3)}°/day along, ${fmt(o.vb,3)}°/day across the ecliptic`+(o.sigma!=null?`<br>${fmt(o.sigma,1)}σ from the main belt`:"")+"<br><i>click to open</i>",openCandidate);
 if(!heat) return null; // else the legend's key
 heatTips(svg,cells,c=>heatNames(c,"confirmed catalogued detections"));
 return [catConfLabel(),cc.length,heatMax(cells)]}
function astromCharts(A){
 const pix=A.pixel, lim=2.2*pix, os=A.objects.map(o=>({...o,catalogue:"catalogued"}));
 const cc=os.filter(isCatConf), heat=cc.length>HEAT_MIN, fheat=A.frames.length>HEAT_MIN, keys=[];
 let F=frame($("#aSky"),{x:[-lim,lim],y:[-lim,lim],flipX:true,xlab:"ΔRA cos Dec (″)",ylab:"ΔDec (″)"}), g=F.g+`<g ${F.clip}>`;
 let fcells=[], cells=[];
 if(fheat){fcells=heatCells(A.frames,f=>F.X(f[0]),f=>F.Y(f[1]),5); g+=heatSvg(fcells,5,"var(--mute)",0.08,0.55); keys.push(["each observation",A.frames.length,heatMax(fcells),true])}
 else g+=`<path fill="var(--field)" d="${A.frames.map(([a,b])=>`M${F.X(a).toFixed(1)} ${F.Y(b).toFixed(1)}h1.6v1.6h-1.6z`).join("")}"/>`;
 if(heat){cells=heatCells(cc,o=>F.X(o.dra),o=>F.Y(o.ddec),5); g+=heatSvg(cells,5,"viridis",0.14,1,fcells.length); keys.push(["each confirmed detection (median of its frames)",cc.length,heatMax(cells)])}
 let d="";for(let k=0;k<=72;k++){const t=k/72*2*Math.PI;d+=(k?"L":"M")+F.X(pix*Math.cos(t)).toFixed(1)+" "+F.Y(pix*Math.sin(t)).toFixed(1)}
 g+=`<path class="ref" d="${d}"/>`;
 const adot=(o,i,x,y)=>heat&&isCatConf(o)?"":o.verdict==="likely"?`<g data-k="${i}"><circle cx="${x}" cy="${y}" r="7" fill="transparent"/>${ring(x,y,3.2,"var(--cat)",1.5)}</g>`
  :`<g data-k="${i}"><circle cx="${x}" cy="${y}" r="7" fill="transparent"/><circle cx="${x}" cy="${y}" r="2.8" fill="var(--cat)" stroke="var(--panel)" stroke-width="0.8"/></g>`;
 g+=os.map((o,i)=>adot(o,i,F.X(o.dra),F.Y(o.ddec))).join("");
 $("#aSky").innerHTML=g+"</g>"; heatLegend($("#aLeg"),keys);
 if(fheat||heat){const all=[...fcells.map(c=>({...c,f:1})),...cells];
  heatTips($("#aSky"),all,c=>c.f?`<b>${c.n} observations</b>`:heatNames(c,"confirmed detections"))}
 const lab=o=>`<b>${esc(o.known_name||"catalogued asteroid")}</b> #${o.id}${o.class?" · "+o.class:""}<br>ΔRA ${fmt(o.dra,2)}″ ΔDec ${fmt(o.ddec,2)}″ (median of ${o.n_obs} frames)<br>track score ${fmt(o.score,1)} · ephemeris ±${fmt(o.eph_err,2)}″<br><i>click to open</i>`;
 tips($("#aSky"),os,lab,openCandidate);
 const sc=os.map(o=>o.score), ymax=Math.max(pix*1.3,...os.map(o=>o.sep)), xr=[Math.min(...sc,10)*0.9,Math.max(...sc,20)*1.1];
 F=frame($("#aScore"),{x:xr,xlog:true,y:[0,ymax],xlab:"track score",ylab:"offset (″)"}); g=F.g;
 g+=`<line class="ref" x1="${F.X(xr[0])}" x2="${F.X(xr[1])}" y1="${F.Y(pix)}" y2="${F.Y(pix)}"/>`;
 let scells=[];
 if(heat){scells=heatCells(cc,o=>F.X(o.score),o=>F.Y(o.sep),5); g+=heatSvg(scells,5,"viridis")}
 g+=os.map((o,i)=>adot(o,i,F.X(o.score),F.Y(o.sep))).join("");
 $("#aScore").innerHTML=g; tips($("#aScore"),os,lab,openCandidate);
 if(heat) heatTips($("#aScore"),scells,c=>heatNames(c,"confirmed detections"));
 const s=A.stats;
 $("#aStats").textContent=s?`The ${allOn()?"confirmed, likely and not reviewed":"confirmed"+($("#plLikely").checked?" and likely":"")} catalogued detections against the catalogue (SkyBoT, shifted to the spacecraft), ${s.n_obs} observations of ${os.length} detections: `+
  `median offset ΔRA ${s.median_dra>=0?"+":""}${s.median_dra}″, ΔDec ${s.median_ddec>=0?"+":""}${s.median_ddec}″; RMS ${s.rms_dra}″ and ${s.rms_ddec}″; 68% within ${s.p68}″, 95% within ${s.p95}″. `+
  `${A.loose_ephemeris} left out, their ephemeris worse than ${A.max_eph_err}″. These are the positions an MPC submission gives.`:"No catalogued detections with a verdict yet."}
function galleryCards(G){
 $("#gal").innerHTML=G.length?G.map((o,i)=>`<div class="gcard" data-g="${i}"><div class="gh"><b>#${o.id}</b><span class="pill ${o.verdict}">${vname(o)}</span>`+
  (o.sigma!=null?`<span class="sig">${fmt(o.sigma,0)}σ from the main belt</span>`:"")+
  `<span>${fmt(o.rate,3)}°/day at PA ${fmt(o.pa,0)}°</span><span>arc ${arcSpan(o)}</span><span>RA ${fmt(o.ra,4)} Dec ${o.dec>=0?"+":""}${fmt(o.dec,4)}</span>`+
  `<span>${new Date((o.t_ref-40587)*86400000).toISOString().slice(0,16).replace("T"," ")} UTC</span><span>score ${fmt(o.score,1)}</span>`+
  (o.near?`<span>near ${esc(o.near)}</span>`:"")+`</div><div class="sheet"><img loading="lazy" src="/sheet/${o.id}.png?w4=1" alt="cutout sheet of #${o.id}"></div></div>`).join("")
  :`<div class="empty">None yet.</div>`;
 $("#gal").querySelectorAll(".gcard").forEach(el=>el.onclick=()=>openCandidate(G[+el.dataset.g]))}
async function drawPlots(){
 const likely=$("#plLikely").checked;
 $("#plCount").textContent="Reading the visits…";
 document.querySelectorAll("#plots [data-png]").forEach(a=>a.href=`/plots/${a.dataset.png}.png?likely=${likely?1:0}${allQ()}`);
 const D=await api("/api/plots?likely="+(likely?1:0)+allQ()), C=D.completeness;
 document.querySelectorAll("#plots img.vimg").forEach(im=>{const n=im.dataset.v;
  im.src=`/plots/${n}.png?likely=${likely?1:0}${allQ()}&t=${Date.now()}`; $("#vh-"+n).textContent=(D.value_headlines||{})[n]||""});
 $("#plCount").textContent=`${D.visits} visits searched · ${D.motion.objects.length} confirmed${likely?" or likely":""} detections · ${D.gallery.length} not catalogued`;
 document.querySelectorAll("#plots .minfr").forEach(e=>e.textContent=C.min_frames); document.querySelectorAll("#plots .floor").forEach(e=>e.textContent=C.snr_floor);
 $("#cTitle").textContent=`All ${C.n} on ≥${C.min_frames} frames (${C.found} found), by signal`;
 if(C.by_snr.length){
  fracChart($("#cSnr"),C.by_snr,{x:[1,Math.max(200,...C.by_snr.map(b=>b.x*1.3))],xlog:true,y:[0,100],xlab:"signal on the predicted track",ylab:"found (%)",what:"signal",unit:""});
  fracChart($("#cRate"),C.by_rate,{x:[0,Math.max(0.5,...C.by_rate.map(b=>b.x*1.15))],y:[0,100],xlab:"rate (°/day)",ylab:"found (%)",what:"rate",unit:"°/day"});
  const B=C.by_class, F=frame($("#cClass"),{x:[0,100],y:[B.length-0.5,-0.5],ycats:B.map(b=>`${b.class} (${b.n})`),xlab:"found (%)"}); let g=F.g;
  g+=B.map((b,i)=>`<line x1="${F.X(100*b.lo68)}" x2="${F.X(100*b.hi68)}" y1="${F.Y(i)}" y2="${F.Y(i)}" stroke="var(--cat)" stroke-width="1.5"/>`+
   `<g data-k="${i}"><circle cx="${F.X(100*b.frac)}" cy="${F.Y(i)}" r="10" fill="transparent"/><circle cx="${F.X(100*b.frac)}" cy="${F.Y(i)}" r="4.5" fill="var(--cat)" stroke="var(--panel)" stroke-width="1.5"/></g>`).join("");
  $("#cClass").innerHTML=g; tips($("#cClass"),B,b=>`<b>${b.class}</b><br>${b.found} of ${b.n} found (${pct(b.frac)})<br>68% interval ${pct(b.lo68)}–${pct(b.hi68)}`);
  const row=(b,l)=>`<tr><td style="text-align:left">${l}</td><td>${b.n}</td><td>${b.found}</td><td>${pct(b.frac)}</td><td>${pct(b.lo68)}–${pct(b.hi68)}</td></tr>`;
  $("#cTable").innerHTML=`<table><tr><th style="text-align:left">Bin</th><th>Asteroids</th><th>Found</th><th>Fraction</th><th>68%</th></tr>`+
   C.by_snr.map(b=>row(b,"signal "+binLabel(b,""))).join("")+C.by_rate.map(b=>row(b,"rate "+binLabel(b,"°/day"))).join("")+B.map(b=>row(b,b.class)).join("")+"</table>"}
 const mk=motionChart($("#mAll"),D.motion,false); motionChart($("#mZoom"),D.motion,true); heatLegend($("#mLeg"),mk?[mk]:[]);
 galleryCards(D.gallery); orbitCharts(D.orbits); astromCharts(D.astrometry); discChart(D.discovery);
 document.querySelectorAll("#plots .lk").forEach(e=>e.style.display=likely?"":"none");
 scoreCharts(D.scores); brightChart(D.brightness); galChart(D.galactic); eclCharts(D.ecliptic); solarChart(D.solar_system); progressCharts(D.progress);
}
function discChart(Dd){
 const e=Dd.edges, a=Dd.discovery, b=Dd.designation, n=a.length, tot=a.map((v,i)=>v+b[i]), top=Math.max(1,...tot)*1.25, lo=Dd.lag_min;
 const F=frame($("#dHist"),{x:[e[0]-0.3,e[n]+0.3],y:[0,top],xticks:e.filter(t=>t%5===0),xfmt:t=>t===lo?"≤"+t:t>0?"+"+t:""+t,
  xlab:"discovery date − date of the WISE image it was found on (years)",ylab:"catalogued asteroids"});
 let g=F.g; const w=(F.X(1)-F.X(0))*0.86;
 g+=`<rect x="${F.X(0)}" y="${F.Y(top)}" width="${F.X(e[n]+0.3)-F.X(0)}" height="${F.Y(0)-F.Y(top)}" fill="var(--aqua)" opacity="0.07"/>`;
 tot.forEach((t,i)=>{const x=F.X(e[i])+(F.X(1)-F.X(0)-w)/2, ya=F.Y(a[i]), yt=F.Y(t);
  g+=`<g data-k="${i}"><rect x="${F.X(e[i])}" y="${F.Y(top)}" width="${F.X(1)-F.X(0)}" height="${F.Y(0)-F.Y(top)}" fill="transparent"/>`+
   (a[i]?`<rect x="${x}" y="${ya}" width="${w}" height="${F.Y(0)-ya}" fill="var(--cat)" rx="2"/>`:"")+
   (b[i]?`<rect x="${x}" y="${yt}" width="${w}" height="${Math.max(0,ya-yt-(a[i]?2:0))}" fill="var(--aqua)" rx="2"/>`:"")+"</g>"});
 g+=`<line x1="${F.X(0)}" x2="${F.X(0)}" y1="${F.Y(0)}" y2="${F.Y(top)}" stroke="var(--ink)" stroke-width="1.5"/>`;
 g+=`<text class="ttl" x="${F.X(0)+8}" y="${F.Y(top)+16}">seen by WISE before discovery →</text><text class="lab" x="${F.X(0)-8}" y="${F.Y(top)+16}" text-anchor="end">← discovered before the image</text>`;
 $("#dHist").innerHTML=g;
 const os=Dd.objects, span=i=>i===0?`${-e[1]} or more years before`:e[i]>=0?`${e[i]} to ${e[i+1]} years after`:`${-e[i+1]} to ${-e[i]} years before`;
 tips($("#dHist"),tot.map((t,i)=>i),i=>{const inBin=os.filter(o=>o.lag>=e[i]&&o.lag<e[i+1]);
  return `<b>discovered ${span(i)} the image</b><br>${tot[i]} asteroids: ${a[i]} by credited discovery, ${b[i]} by designation date`+
   (inBin.length?"<br>"+inBin.slice(0,6).map(o=>esc(o.known_name)).join("<br>")+(inBin.length>6?`<br>and ${inBin.length-6} more`:""):"")});
 $("#dSum").textContent=Dd.n?`${Dd.before} of ${Dd.n} (${pct(Dd.before/Dd.n)}) were seen by WISE before discovery`+
  (Dd.before?`, ${Dd.before_designation} of them dated by their designation; the earliest image came ${fmt(os[0].lag,1)} years before (${esc(os[0].known_name)}).`:".")+
  (Dd.unsure?` ${Dd.unsure} more were designated in the half month of their image, too close to tell.`:""):"";
 $("#dNote").textContent=Dd.pending?`${Dd.pending} discovery dates still to look up${Dd.fetching?" (looking them up now…)":""}`:
  (Dd.earliest!=null&&Dd.earliest<lo?`leftmost bar: ${-lo} or more years before (earliest ${fmt(-Dd.earliest,0)})`:"");
 $("#dTable").innerHTML=os.length?`<table><tr><th style="text-align:left">Asteroid</th><th>WISE image</th><th>Discovered</th><th>Years before</th><th style="text-align:left">Date from</th><th style="text-align:left">Discoverer</th></tr>`+
  os.map(o=>`<tr class="click" data-c="${o.id}" data-v="${o.verdict}"><td style="text-align:left">${esc(o.known_name)}</td><td>${o.image}</td><td>${o.discovered}</td><td>${fmt(o.lag,1)}</td><td style="text-align:left">${o.source==="discovery"?"credited discovery":"designation"}</td><td style="text-align:left">${esc(o.who||"")}</td></tr>`).join("")+"</table>":`<div class="empty">None yet.</div>`;
 $("#dTable").querySelectorAll("tr[data-c]").forEach(tr=>tr.onclick=()=>openCandidate({id:+tr.dataset.c,verdict:tr.dataset.v,catalogue:"catalogued"}));
 clearTimeout(discChart.t);
 if(Dd.pending&&Dd.fetching) discChart.t=setTimeout(async()=>discChart(await api("/api/discovery?likely="+($("#plLikely").checked?1:0)+allQ())),8000)}
function bars(svg,vals,o){ // o: cats, color, tip(i), fmt, b
 const n=vals.length, top=Math.max(1e-9,...vals)*1.18, F=frame(svg,{x:[-0.5,n-0.5],y:[0,top],xcats:o.cats,xlab:o.xlab,ylab:o.ylab,b:o.b});
 const w=(F.X(1)-F.X(0))*0.78; let g=F.g;
 vals.forEach((v,i)=>{g+=`<g data-k="${i}"><rect x="${F.X(i)-w/2}" y="${F.Y(top)}" width="${w}" height="${F.Y(0)-F.Y(top)}" fill="transparent"/>`+
  `<rect x="${F.X(i)-w/2}" y="${F.Y(v)}" width="${w}" height="${Math.max(0,F.Y(0)-F.Y(v))}" fill="${o.color}" rx="2"/>`+
  (v?`<text class="lab" x="${F.X(i)}" y="${F.Y(v)-3}" text-anchor="middle">${o.fmt?o.fmt(v):v}</text>`:"")+"</g>"});
 svg.innerHTML=g; tips(svg,vals.map((v,i)=>i),o.tip)}
function scoreCharts(S){
 const B=S.bins, cats=B.map(b=>b.lo==null?`<${b.hi}`:b.hi==null?`≥${b.lo}`:`${b.lo}–${b.hi}`), names=["confirmed","likely","discarded","not reviewed"];
 names.forEach((r,k)=>bars($("#sR"+k),B.map(b=>b[r]),{cats:k===3?cats:cats.map(()=>""),b:k===3?40:16,xlab:k===3?"track score":"",
  color:r==="not reviewed"?"var(--mute)":"var(--cat)",tip:i=>`<b>score ${cats[i]}: ${B[i][r]} ${r}</b><br>${names.map(x=>`${x} ${B[i][x]}`).join(" · ")}`}));
 const J=B.filter(b=>b.frac!=null&&b.reviewed>=5);
 fracChart($("#sFrac"),J.map(b=>({...b,n:b.reviewed,found:Math.round(b.frac*b.reviewed)})),{x:[Math.min(...J.map(b=>b.x))*0.9,Math.max(...J.map(b=>b.x))*1.15],xlog:true,
  y:[Math.max(0,Math.floor(Math.min(...J.map(b=>100*b.lo68))/10)*10-10),100],xlab:"track score",ylab:"judged real (%)",what:"score",unit:"",verb:"reviewed judged real"});
 $("#sExp").textContent=`about ${S.expected_real} of the ${S.not_reviewed} not yet reviewed are expected to be real.`}
function brightChart(Bd){
 const e=Bd.edges, n=Bd.catalogued, top=Math.max(1,...n)*1.35, F=frame($("#bHist"),{x:[e[0],e[e.length-1]],y:[0,top],xlab:"W3 magnitude (fainter →)",ylab:"detections"});
 let g=F.g; const w=F.X(e[1])-F.X(e[0]);
 n.forEach((v,i)=>{g+=`<g data-k="${i}"><rect x="${F.X(e[i])}" y="${F.Y(top)}" width="${w}" height="${F.Y(0)-F.Y(top)}" fill="transparent"/><rect x="${F.X(e[i])+1}" y="${F.Y(v)}" width="${w-2}" height="${F.Y(0)-F.Y(v)}" fill="var(--cat)" rx="2"/></g>`});
 for(const [m,c] of [[Bd.median_catalogued,"var(--cat)"],[Bd.median_new,"var(--new)"]]) if(m!=null) g+=`<line x1="${F.X(m)}" x2="${F.X(m)}" y1="${F.Y(0)}" y2="${F.Y(top)}" stroke="${c}" stroke-width="1.5" stroke-dasharray="4 4"/>`;
 const y0=Math.max(1,...n)*1.15, os=Bd.objects;
 g+=os.map((o,i)=>`<g data-o="${i}"><circle cx="${F.X(o.mag)}" cy="${F.Y(y0)}" r="10" fill="transparent"/><circle cx="${F.X(o.mag)}" cy="${F.Y(y0)}" r="5.5" fill="var(--new)" stroke="var(--panel)" stroke-width="1.2"/></g>`).join("");
 $("#bHist").innerHTML=g;
 tips($("#bHist"),n.map((v,i)=>i),i=>`<b>W3 ${e[i]}–${e[i+1]}</b><br>${n[i]} catalogued`);
 $("#bHist").querySelectorAll("[data-o]").forEach(el=>{el.dataset.k=el.dataset.o; delete el.dataset.o});
 const objTip=o=>`<b>#${o.id} ${esc(catLabelM(o))}</b><br>${vname(o)} · W3 ${fmt(o.mag,2)} · ${fmt(o.rate,3)}°/day · score ${fmt(o.score,1)}<br><i>click to open</i>`;
 [...$("#bHist").querySelectorAll("g[data-k]")].slice(n.length).forEach(el=>{const o=os[+el.dataset.k], tip=$("#plotTip");
  el.onmousemove=ev=>{const r=$("#plots").getBoundingClientRect(); tip.innerHTML=objTip(o); tip.style.display="block"; tip.style.left=(ev.clientX-r.left+14)+"px"; tip.style.top=(ev.clientY-r.top+12)+"px"};
  el.onmouseleave=()=>tip.style.display="none"; el.classList.add("click"); el.onclick=()=>openCandidate(o)});
 $("#bMed").textContent=Bd.median_catalogued!=null?`median ${fmt(Bd.median_catalogued,2)} catalogued`+(Bd.median_new!=null?`, ${fmt(Bd.median_new,2)} not catalogued`:""):""}
function galChart(G){
 const B=G.bins, cats=B.map(b=>`${b.lo}–${b.hi}°`);
 const tip=i=>`<b>|b| ${cats[i]}: ${B[i].visits} visits</b><br>catalogued found ${B[i].n_cat} (${B[i].cat} per visit)<br>not catalogued ${B[i].n_new} (${B[i].new} per visit)<br>discarded ${B[i].n_discarded}`;
 bars($("#gCat"),B.map(b=>b.cat),{cats,color:"var(--cat)",fmt:v=>v.toFixed(1),xlab:"|galactic latitude|",tip});
 bars($("#gNew"),B.map(b=>b.new),{cats,color:"var(--new)",fmt:v=>v.toFixed(2),xlab:"|galactic latitude|",tip})}
function eclCharts(E){
 const V=E.visits, date=m=>new Date((m-40587)*86400000).toISOString().slice(0,10);
 [["eCross","crossing","var(--mute)"],["eCat","cat","var(--cat)"],["eNew","new","var(--new)"]].forEach(([id,key,c],k)=>{
  const svg=$("#"+id), top=Math.max(1,...V.map(v=>v[key]))*1.1, F=frame(svg,{x:[0,360],xticks:[0,30,60,90,120,150,180,210,240,270,300,330,360],
   y:[0,top],b:k===2?40:16,xfmt:t=>k===2?t+"°":"",xlab:k===2?"ecliptic longitude of the field":""});
  let g=E.galactic_plane.map(([a,b])=>`<rect x="${F.X(a)}" y="${F.Y(top)}" width="${F.X(b)-F.X(a)}" height="${F.Y(0)-F.Y(top)}" fill="var(--idle2)"/>`).join("")+F.g;
  g+=V.map((v,i)=>`<g data-k="${i}"><circle cx="${F.X(v.elon)}" cy="${F.Y(v[key])}" r="6" fill="transparent"/><circle cx="${F.X(v.elon)}" cy="${F.Y(v[key])}" r="2.6" fill="${c}"/></g>`).join("");
  svg.innerHTML=g;
  tips(svg,V,v=>`<b>field ${v.field}</b> · ${date(v.mjd)}<br>λ ${fmt(v.elon,1)}° β ${fmt(v.elat,1)}° · galactic |b| ${fmt(v.glat,1)}°<br>${v.crossing} catalogued on the field · ${v.cat} found · ${v.new} not catalogued`)})}
const VSHORT={"population+thermal":"pop.+th","population":"pop.","flat+thermal":"flat+th","flat":"flat"};
const rng=(x,d)=>x?`${fmt(x[2],d)} <span class="hint" style="margin:0">${fmt(x[1],d)}–${fmt(x[3],d)}</span>`:"–";
function orbitCharts(O){
 const os=O.objects, lim=5.8; $("#oTitle").textContent=`From ecliptic north (${os.length} fitted`+(O.unfitted?`; ${O.unfitted} without positions saved`:"")+")";
 let F=frame($("#oTop"),{x:[-lim,lim],y:[-lim,lim],xlab:"x (AU, toward the vernal equinox)",ylab:"y (AU)"}), g=F.g+`<g ${F.clip}>`; const sc=F.X(1)-F.X(0);
 for(const [nm,r] of Object.entries(O.planets)) g+=`<circle cx="${F.X(0)}" cy="${F.Y(0)}" r="${r*sc}" fill="none" stroke="${nm==="Earth"?"var(--mute)":"var(--line)"}"/><text class="lab" x="${F.X(0)+4}" y="${F.Y(r)-3}">${nm}</text>`;
 g+=`<circle cx="${F.X(0)}" cy="${F.Y(0)}" r="6" fill="#eda100"/>`;
 const neo=o=>o.likely_neo;
 os.forEach((o,i)=>{ if(o.cloud) g+=`<path fill="var(--new)" opacity="0.35" d="${o.cloud.map(([x,y])=>`M${F.X(x).toFixed(1)} ${F.Y(y).toFixed(1)}m-1.5 0a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0`).join("")}"/>`;
  if(o.path&&o.path.length) g+=`<g data-k="${i}"><path d="${o.path.map(([x,y],k)=>(k?"L":"M")+F.X(x).toFixed(1)+" "+F.Y(y).toFixed(1)).join("")}" fill="none" stroke="transparent" stroke-width="8"/>`+
   `<path d="${o.path.map(([x,y],k)=>(k?"L":"M")+F.X(x).toFixed(1)+" "+F.Y(y).toFixed(1)).join("")}" fill="none" stroke="var(--new)" stroke-width="${neo(o)?2.2:1}" ${o.quality==="good"?"":'stroke-dasharray="4 3" opacity="0.6"'}/></g>`;
  if(neo(o)&&o.cloud) g+=`<text class="ttl" x="${F.X(o.cloud[0][0])+7}" y="${F.Y(o.cloud[0][1])-6}">#${o.id}</text>`});
 $("#oTop").innerHTML=g+"</g>";
 const tip=o=>`<b>#${o.id}</b> · ${vname(o)} · ${fmt(o.rate,3)}°/day<br>a ${fmt(o.a&&o.a[2],2)} AU, e ${fmt(o.e&&o.e[2],2)}, i ${fmt(o.i&&o.i[2],1)}°`+
  `<br>${fmt(o.r_helio&&o.r_helio[2],2)} AU from the Sun · P(NEO) ${pct(o.p_neo_pop)} with the population prior, ${pct(o.p_neo_flat)} flat<br>fit ${o.quality}: χ²/dof ${fmt(o.chi2/Math.max(o.dof,1),1)} on ${o.n} frames · ${VSHORT[o.variant]}`+(o.note?`<br>${o.note}`:"")+"<br><i>click to open</i>";
 tips($("#oTop"),os,tip,openCandidate);
 for(const [id,k,top0] of [["oAE","e",1],["oAI","i",null]]){
  const top=top0||180;  // inclination: prograde 0-90°, retrograde 90-180°
  F=frame($("#"+id),{x:[1,6],y:[0,top],xlab:id==="oAI"?"semi-major axis a (AU)":"",ylab:k==="e"?"e":"i (°)",b:id==="oAI"?40:22,
   ...(k==="i"?{yticks:[0,30,60,90,120,150,180]}:{})});
  const bgHeat=O.background.length>HEAT_MIN, bgCells=bgHeat?heatCells(O.background,b=>F.X(b[0]),b=>F.Y(k==="e"?b[1]:b[2]),5):[];
  g=F.g+`<g ${F.clip}>`+(bgHeat?heatSvg(bgCells,5,"var(--mute)",0.08,0.5)
   :`<path fill="var(--field)" d="${O.background.map(b=>`M${F.X(b[0]).toFixed(1)} ${F.Y(k==="e"?b[1]:b[2]).toFixed(1)}h1.5v1.5h-1.5z`).join("")}"/>`);
  if(id==="oAE") heatLegend($("#pl-orbits .leg"),bgHeat?[["catalogued asteroids",O.background.length,heatMax(bgCells),true]]:[]);
  if(k==="e"){let d="";for(let a=O.neo_q;a<=6.001;a+=0.05)d+=(d?"L":"M")+F.X(a).toFixed(1)+" "+F.Y(Math.max(0,1-O.neo_q/a)).toFixed(1);g+=`<path class="ref" d="${d}"/>`}
  else g+=`<line class="ref" x1="${F.X(1)}" x2="${F.X(6)}" y1="${F.Y(90)}" y2="${F.Y(90)}"/>`+
   `<text class="lab" x="${F.X(6)-4}" y="${F.Y(90)+12}" text-anchor="end">prograde</text><text class="lab" x="${F.X(6)-4}" y="${F.Y(90)-4}" text-anchor="end">retrograde</text>`;
  os.forEach((o,i)=>{const a=o.a,y=o[k]; if(!a||!y)return; const x=Math.min(a[2],5.95), yy=Math.min(y[2],top*0.99), fill=o.quality==="good";
   g+=`<line x1="${F.X(a[1])}" x2="${F.X(a[3])}" y1="${F.Y(y[2])}" y2="${F.Y(y[2])}" stroke="var(--new)" opacity="0.45"/><line x1="${F.X(a[2])}" x2="${F.X(a[2])}" y1="${F.Y(y[1])}" y2="${F.Y(y[3])}" stroke="var(--new)" opacity="0.45"/>`+
    `<g data-k="${i}"><circle cx="${F.X(x)}" cy="${F.Y(yy)}" r="9" fill="transparent"/><circle cx="${F.X(x)}" cy="${F.Y(yy)}" r="4.5" fill="${fill?"var(--new)":"var(--panel)"}" stroke="var(--new)" stroke-width="1.8"/></g>`});
  $("#"+id).innerHTML=g+"</g>"; tips($("#"+id),os,tip,openCandidate);
  if(bgHeat) heatTips($("#"+id),bgCells,c=>`<b>${c.n} catalogued asteroids</b>`)}
 $("#oTable").innerHTML=os.length?`<table><tr><th>#</th><th style="text-align:left">verdict</th><th>°/day</th><th>frames</th><th>arc</th><th>fit χ²/dof</th><th style="text-align:left">quality</th><th style="text-align:left">prior</th>`+
  `<th>a (AU)</th><th>e</th><th>i (°)</th><th>q (AU)</th><th>from Sun (AU)</th><th>P(NEO) pop.</th><th>P(NEO) flat</th></tr>`+
  os.map((o,i)=>`<tr><td><a href="#" data-o="${i}">${o.id}</a></td><td style="text-align:left">${vname(o)}</td><td>${fmt(o.rate,3)}</td><td>${o.n}</td><td>${fmtSpan(o.arc_h)}</td>`+
   `<td>${fmt(o.chi2/Math.max(o.dof,1),1)}</td><td style="text-align:left">${o.quality}</td><td style="text-align:left" title="${esc(o.note||"")}">${VSHORT[o.variant]}${o.note?" *":""}</td>`+
   `<td>${rng(o.a,2)}</td><td>${rng(o.e,2)}</td><td>${rng(o.i,1)}</td><td>${rng(o.q,2)}</td><td>${rng(o.r_helio,2)}</td><td>${pct(o.p_neo_pop)}</td><td>${pct(o.p_neo_flat)}</td></tr>`).join("")+
  `</table><div class="hint">* the population prior can't place this orbit: the flat-prior fit is shown.</div>`:"<div class=hint>No orbits yet.</div>";
 $("#oTable").querySelectorAll("a[data-o]").forEach(a=>a.onclick=ev=>{ev.preventDefault();openCandidate(os[+a.dataset.o])});
 const V=O.validation.filter(r=>r.n>=20), few=O.validation.filter(r=>r.n<20).map(r=>r.variant), pc=x=>x==null?"–":pct(x);
 let h=V.length?`<table><tr><th style="text-align:left">prior</th><th>asteroids</th><th>a error</th><th>a in 68% / 95%</th><th>e error</th><th>e in 68% / 95%</th><th>i error (°)</th><th>i in 68% / 95%</th><th>false NEO</th></tr>`+
  V.map(r=>`<tr><td style="text-align:left">${r.variant}</td><td>${r.n}</td><td>${fmt(r.a_err,2)}</td><td>${pc(r.a_in68)} / ${pc(r.a_in95)}</td><td>${fmt(r.e_err,3)}</td><td>${pc(r.e_in68)} / ${pc(r.e_in95)}</td>`+
   `<td>${fmt(r.i_err,2)}</td><td>${pc(r.i_in68)} / ${pc(r.i_in95)}</td><td>${pc(r.false_neo)}</td></tr>`).join("")+"</table>":"<div class=hint>No catalogued orbits to compare with yet (neowise orbit-prior).</div>";
 if(few.length) h+=`<div class="hint">Not shown, fewer than 20 catalogued asteroids with both the fit and a catalogued orbit yet: ${few.join(", ")}.</div>`;
 if(O.r_helio.length) h+=`<h3>Distance from the Sun, with and without the thermal colour</h3><table><tr><th style="text-align:left">prior</th><th>asteroids</th><th>median error</th><th>68% range width</th><th>in 68% / 95%</th></tr>`+
  O.r_helio.map(r=>`<tr><td style="text-align:left">${r.variant}</td><td>${r.n}</td><td>${pct(r.err)}</td><td>${pct(r.width68)}</td><td>${pc(r.in68)} / ${pc(r.in95)}</td></tr>`).join("")+"</table>";
 const Q=O.quality; if(Object.keys(Q).length) h+=`<h3>Fit quality</h3><table><tr><th style="text-align:left"></th><th>fits</th><th>frames (median)</th><th>χ²/dof (median)</th><th>good</th><th>fair</th><th>poor</th><th>with W4 colour</th></tr>`+
  Object.entries(Q).map(([k,q])=>`<tr><td style="text-align:left">${k}</td><td>${q.n}</td><td>${fmt(q.n_obs_median,0)}</td><td>${fmt(q.red_chi2_median,2)}</td><td>${q.good}</td><td>${q.fair}</td><td>${q.poor}</td><td>${q.thermal}</td></tr>`).join("")+"</table>";
 const T=O.thermal_cal; if(T) h+=`<div class="hint">Thermal model check, ${T.n} catalogued asteroids with W4 measured: measured W3/W4 ratio over the model's at their catalogued distance, median ${fmt(T.median,2)} (68% of them ${fmt(T.p16,2)}–${fmt(T.p84,2)}).</div>`;
 $("#oVal").innerHTML=h}
function solarChart(P){
 const lim=5.8, F=frame($("#solar"),{x:[-lim,lim],y:[-lim,lim],xlab:"x (AU)",ylab:"y (AU)"});
 let g=F.g+`<g ${F.clip}>`; const sc=F.X(1)-F.X(0);
 for(const [nm,r] of Object.entries(P.planets)) g+=`<circle cx="${F.X(0)}" cy="${F.Y(0)}" r="${r*sc}" fill="none" stroke="${nm==="Earth"?"var(--mute)":"var(--line)"}"/><text class="lab" x="${F.X(0)+4}" y="${F.Y(r)-3}">${nm}</text>`;
 const keys=[], ctxHeat=P.context.length>HEAT_MIN, ctxCells=ctxHeat?heatCells(P.context,p=>F.X(p[0]),p=>F.Y(p[1]),5):[];
 if(ctxHeat){g+=heatSvg(ctxCells,5,"var(--mute)",0.06,0.45); keys.push(["on a searched field",P.context.length,heatMax(ctxCells),true])}
 else g+=`<path fill="var(--field)" d="${P.context.map(([x,y])=>`M${F.X(x).toFixed(1)} ${F.Y(y).toFixed(1)}h1.5v1.5h-1.5z`).join("")}"/>`;
 if(P.earth.length) g+=`<path d="${P.earth.map(([x,y],i)=>(i?"L":"M")+F.X(x).toFixed(1)+" "+F.Y(y).toFixed(1)).join("")}" fill="none" stroke="var(--ink)" stroke-width="3"/>`;
 g+=`<circle cx="${F.X(0)}" cy="${F.Y(0)}" r="6" fill="#eda100"/>`;
 const col={"main belt":"var(--cat)","Cybele, Hilda":"var(--aqua)","Jupiter Trojans":"var(--ink)","NEA, Mars-crosser":"var(--new)"}, os=P.objects;
 const mbc=o=>o.group==="main belt"&&o.verdict==="confirmed", mb=os.filter(mbc), heat=mb.length>HEAT_MIN, cells=heat?heatCells(mb,o=>F.X(o.x),o=>F.Y(o.y),5):[];
 if(heat){g+=heatSvg(cells,5,"viridis",0.14,1,ctxCells.length); keys.unshift(["main belt, confirmed",mb.length,heatMax(cells)])}
 const order=os.map((o,i)=>i).filter(i=>!(heat&&mbc(os[i]))).sort((a,b)=>(os[a].group!=="main belt")-(os[b].group!=="main belt"));
 for(const i of order){const o=os[i], big=o.group!=="main belt", c=col[o.group]||"var(--mute)";
  g+=`<g data-k="${i}"><circle cx="${F.X(o.x)}" cy="${F.Y(o.y)}" r="${big?10:6}" fill="transparent"/>`+(o.verdict==="likely"
   ?`${ring(F.X(o.x),F.Y(o.y),big?5:3.2,c,1.5)}</g>`
   :`<circle cx="${F.X(o.x)}" cy="${F.Y(o.y)}" r="${big?5:2.6}" fill="${c}" stroke="var(--panel)" stroke-width="${big?1.2:0.6}"/></g>`);
  if(o.group==="NEA, Mars-crosser") g+=`<text class="ttl" x="${F.X(o.x)+7}" y="${F.Y(o.y)-6}">${esc(o.known_name||"")}</text>`}
 $("#solar").innerHTML=g+"</g>"; heatLegend($("#ssLeg"),keys);
 if(heat||ctxHeat) heatTips($("#solar"),[...ctxCells.map(c=>({...c,f:1})),...cells],c=>c.f?`<b>${c.n} catalogued asteroids on searched fields</b>`:heatNames(c,"main-belt asteroids found (confirmed)"));
 tips($("#solar"),os,o=>`<b>${esc(o.known_name||"catalogued asteroid")}</b> #${o.id} · ${o.orbit}<br>${fmt(o.r,2)} AU from the Sun, ${fmt(o.dist,2)} AU from WISE<br>${new Date((o.mjd-40587)*86400000).toISOString().slice(0,10)} · ${vname(o)}<br><i>click to open</i>`,openCandidate)}
function progressCharts(P){
 const V=P.visits; if(!V.length){$("#pV").textContent="No visits searched yet";return}
 const t=V.map(v=>Date.parse(v[0])), t0=t[0], t1=Math.max(Date.now(),t[t.length-1]);
 let cv=0,cc=0,cn=0; const Y={prV:[],prC:[],prN:[]};
 V.forEach(v=>{cv+=1;cc+=v[2];cn+=v[1]-v[2];Y.prV.push(cv);Y.prC.push(cc);Y.prN.push(cn)});
 $("#pV").textContent=`Visits searched: ${cv}`; $("#pC").textContent=`Catalogued asteroids found: ${cc}`; $("#pN").textContent=`Detections not catalogued: ${cn}`;
 const day=86400000, nd=Math.ceil((t1-t0)/day), step=Math.max(1,Math.ceil(nd/10)), xt=[];
 for(let d=new Date(t0);d.setHours(0,0,0,0),d<=t1;d=new Date(d.getTime()+step*day)) if(d>=t0) xt.push(d.getTime());
 const dfmt=x=>new Date(x).toLocaleDateString(undefined,{month:"short",day:"numeric"}), when=x=>x?new Date(x).toLocaleString(undefined,{month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"}):"now";
 const idle=P.idle.map(([a,b,k])=>({a:Date.parse(a),b:b?Date.parse(b):t1,k,open:!b}));
 [["prV","var(--ink)"],["prC","var(--cat)"],["prN","var(--new)"]].forEach(([id,c],k)=>{
  const svg=$("#"+id), y=Y[id], top=Math.max(1,y[y.length-1])*1.08, F=frame(svg,{x:[t0,t1],y:[0,top],xticks:xt,xfmt:k===2?dfmt:()=>"",b:k===2?40:16,xlab:k===2?"date (your local time)":""});
  let g=idle.map((iv,i)=>`<rect data-k="${i}" x="${F.X(Math.max(iv.a,t0))}" y="${F.Y(top)}" width="${Math.max(1,F.X(Math.min(iv.b,t1))-F.X(Math.max(iv.a,t0)))}" height="${F.Y(0)-F.Y(top)}" fill="${iv.k==="outside the hours"||iv.k==="not running"?"var(--idle)":"var(--idle2)"}"/>`).join("")+F.g;
  let d=`M${F.X(t0)} ${F.Y(0)}`; t.forEach((x,i)=>{d+=`H${F.X(x).toFixed(1)}V${F.Y(y[i]).toFixed(1)}`}); d+=`H${F.X(t1)}`;
  g+=`<path d="${d}" fill="none" stroke="${c}" stroke-width="2"/>`;
  svg.innerHTML=g; tips(svg,idle,iv=>`<b>${iv.k}</b><br>${when(iv.a)} – ${iv.open?"now":when(iv.b)}`)})}
$("#plLikely").onchange=drawPlots;
function allOn(){return $("#allOn").checked}
function catConfLabel(){return allOn()?"catalogued, confirmed or not reviewed":"confirmed, catalogued"}
function allQ(){return allOn()?"&all=1":""}
function setAll(on,redraw){
 $("#allOn").checked=on; try{localStorage.setItem("neofind.all",on?"1":"0")}catch(e){}
 for(const id of ["#skyLikely","#plLikely"]){const b=$(id); b.disabled=on; b.parentElement.title=on?"Included: Include not reviewed (top) shows every detection not discarded":""}
 $("#reportBtn").href="/report.pdf?likely=1"+allQ();
 if(redraw){if(view==="skymap")drawSky(); else if(view==="plots")drawPlots()}}
$("#allOn").onchange=()=>setAll(allOn(),true);
(()=>{let on=false; try{on=localStorage.getItem("neofind.all")==="1"}catch(e){} setAll(on,false)})();
$("#pauseBtn").onclick=async()=>{const a=$("#pauseBtn").dataset.a; await api("/api/control",{action:a});
 toast(a==="pause"?"Pausing: the GPU is freed within seconds":"Resumed"); refreshState()};
const lines=v=>v.split("\n").map(x=>x.trim()).filter(Boolean);
const esc=v=>String(v).replace(/&/g,"&amp;").replace(/</g,"&lt;");
$("#gameOn").onchange=async e=>{showScore(await api("/api/game",{enabled:e.target.checked}));
 reveal=null; toast(e.target.checked?"Score & reveal on: after each verdict you'll see what it was":"Score & reveal off");
 if(isBlind(view))load(true)};
$("#reportBtn").onclick=()=>toast(allOn()?"Making the PDF report with every detection not discarded: it takes a minute or two":"Making the PDF report: it downloads in about 10 seconds");
$("#exportBtn").onclick=async()=>{const m=await api("/api/mpc");
 $("#mSub").value=m.submitter; $("#mInst").value=m.institution; $("#mMeas").value=m.measurers.join("\n");
 $("#mObs").value=m.observers.join("\n"); $("#mCom").value=m.comments.join("\n"); $("#mLikely").checked=!!m.include_likely;
 $("#mPre").checked=!!m.include_precoveries; $("#mSky").checked=!!m.include_skybot_only; $("#mAllPre").checked=!!m.include_all_precoveries;
 $("#mpcOut").innerHTML=""; $("#mpcDlg").showModal()};
$("#mpcGo").onclick=async()=>{const o=$("#mpcOut");
 if(!$("#mSub").value.trim()){o.innerHTML='<span class="bad">The MPC needs a submitter name.</span>';return}
 o.textContent="Writing…";
 try{const r=await api("/api/export",{submitter:$("#mSub").value.trim(),institution:$("#mInst").value.trim(),
   measurers:lines($("#mMeas").value),observers:lines($("#mObs").value),comments:lines($("#mCom").value),
   include_likely:$("#mLikely").checked,include_precoveries:$("#mPre").checked,include_skybot_only:$("#mSky").checked,include_all_precoveries:$("#mAllPre").checked});
  let h=r.path?`Wrote ${r.observations} observations of ${r.objects} object(s)${r.precoveries?` (${r.precoveries} of them precoveries)`:""}: <a href="/mpc/${r.file}" download>${esc(r.file)}</a>
   (and <a href="/mpc/${r.file.replace(/psv$/,"csv")}" download>the list of what is in it</a>), in ${esc(r.path.replace(/[^/]*$/,""))}`
   :r.problems.length?"Not written:":"Nothing to export: no confirmed"+($("#mLikely").checked?" or likely":"")+" detections that are not catalogued"+($("#mPre").checked?", and no precoveries to report":"")+".";
  if(r.problems.length) h+=`<div class="bad">${r.problems.slice(0,8).map(esc).join("<br>")}</div>`;
  if(r.skipped.length) h+=`<div class="bad">Skipped (FITS files missing): ${r.skipped.map(esc).join("<br>")}</div>`;
  o.innerHTML=h}catch(e){o.innerHTML=`<span class="bad">Export failed: ${esc(e.message)}</span>`}};
if(me) $("#meName").textContent=me; else askMe();
load(false); setInterval(()=>{if(!document.hidden)refreshState()},5000); setInterval(()=>{if(isBlind(view)&&!items.length)load(false)},30000);
</script></body></html>
"""


def _value_cards() -> tuple:
    """The Plots tab's "What it's worth" cards (``value``: drawn on the
    server, PNGs) and their links."""
    import html
    from .value import DESCRIPTIONS, NAMES, SHORT, TITLES
    cards = ['<h2 class="group">What it\'s worth</h2>']
    for n in NAMES:
        t = html.escape(TITLES[n])
        cards.append(f'<div class="card" id="pl-{n}"><h2>{t}</h2><div class="hint">{html.escape(DESCRIPTIONS[n])}</div>'
                     f'<p><b id="vh-{n}"></b></p><img class="vimg" data-v="{n}" alt="{t}">'
                     f'<div class="leg"><a class="act" data-png="{n}" download>Download PNG</a></div></div>')
    nav = "".join(f'<a href="#pl-{n}">{html.escape(SHORT[n])}</a>' for n in NAMES)
    return "\n ".join(cards), nav


PAGE = PAGE.replace("<!--VALUE-->", _value_cards()[0]).replace("<!--VALUENAV-->", _value_cards()[1])
