"""W4 stacks for the blind sheets of visits searched before the sheets had
them (before 2026-12-19 15:30 UTC), for detections not catalogued.

The W4 FITS of a searched visit are deleted once it's recorded, so each
visit's W4 frames (and its W3 frames, where those are gone too) are
downloaded again, the same way the campaign downloads, and every
detection's sheets are drawn again (``campaign.blind_sheets``): the blind
one, W3 alone, as before, and ``detNNN_w4.png`` with the W4 stacks, which
the reviewer shows only once a detection has a verdict. Then the FITS go
again (the W3 ones stay where they were kept). Verdicts, scores and the
database aren't touched; which visits were done, and when, is in
``OUT/w4_backfill.json``. Resumable: visits done are skipped.

``split_kept``: the first visits done (before 2026-12-20 16:30 UTC) had
the W4 stacks drawn into the blind sheet itself and the old sheet kept in
``review/blind_w3only``; this puts the old one back and the new one at
``detNNN_w4.png``.
"""
from __future__ import annotations

import json
import os
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from . import campaign as C

STATE = "w4_backfill.json"
KEEP_DIR = "review/blind_w3only"  # the first visits done: their sheets before the redraw (split_kept)
LOG = "w4_backfill.log"
SINCE = datetime(2026, 12, 19, 15, 30, tzinfo=timezone.utc).timestamp()  # sheets have had W4 stacks since


def twin(d) -> Path:
    v3 = Path(d)
    return v3.parent.with_name(v3.parent.name.replace("_w3", "_w4")) / v3.name


def todo(out, verdicts=("confirmed", "likely")) -> list:
    """Visits with an uncatalogued detection of one of ``verdicts``,
    searched before the sheets had W4 stacks, with a W4 twin, not done."""
    db = C.connect(out)
    q = ",".join("?" * len(verdicts))
    rows = db.execute(
        f"SELECT DISTINCT c.visit_dir FROM candidates c JOIN visits v ON v.dir=c.visit_dir "
        f"WHERE c.status!='known' AND c.verdict IN ({q}) AND v.status='done' "
        f"AND (v.searched_at IS NULL OR v.searched_at < ?) ORDER BY c.visit_dir", (*verdicts, SINCE)).fetchall()
    done = set(_state(out)["visits"])
    return [r[0] for r in rows if r[0] not in done and (twin(r[0]) / "visit.json").exists()]


def todo_all(out, verdicts=("confirmed", "likely")) -> list:
    """The visits with W4 drawn into the blind sheets first, then ``todo``."""
    first = [d for d in baked(out) if (twin(d) / "visit.json").exists()]
    return first + [d for d in todo(out, verdicts) if d not in set(first)]


def has_w4(png) -> bool:
    """A sheet with the W4 stacks drawn in (their purple borders)."""
    import numpy as np
    from PIL import Image
    from neodetect.review import W4_BORDERS
    a = np.asarray(Image.open(png).convert("RGB"))
    return any(bool(np.all(a == c, axis=2).any()) for c in W4_BORDERS)


def baked(out) -> list:
    """Visits searched since the sheets had W4 stacks whose blind sheets
    have them drawn in (made before the W4 ones went to ``*_w4.png``):
    the To review tab would show them W4."""
    db = C.connect(out)
    rows = db.execute("SELECT dir FROM visits WHERE status='done' AND detected > 0 AND searched_at >= ? "
                      "ORDER BY dir", (SINCE - 86400,)).fetchall()
    found = []
    for (d,) in rows:
        b = Path(d) / C.BLIND_DIR
        if any(p.stat().st_mtime >= SINCE and has_w4(p)
               for p in b.glob("det*.png") if not p.stem.endswith("_w4")):
            found.append(d)
    return found


def _state(out) -> dict:
    p = Path(out) / STATE
    return json.loads(p.read_text()) if p.exists() else {"visits": {}, "failed": {}}


def _frames(vdir: Path, mjds=None):
    from .query import FrameInfo
    meta = json.loads((vdir / "visit.json").read_text())
    fr = [FrameInfo(**{k: (tuple(map(tuple, v)) if k == "corners" else v) for k, v in f.items()})
          for f in meta["frames"]]
    if mjds is not None:  # only those the search used
        fr = [f for f in fr if any(abs(f.mjd - m) < 1e-5 for m in mjds)]
    return fr, meta.get("center"), meta.get("size_deg")


def redraw(vdir: str, source: str = "s3") -> dict:
    """One visit: download, redraw its blind sheets, delete the FITS
    fetched. What was done."""
    from .download import download_visit
    v3, v4 = Path(vdir), twin(vdir)
    t0 = time.time()
    doc = json.loads((v3 / "detections.json").read_text())
    mjds = [f["mjd"] for f in doc["frames"]]
    had_w3 = C._have_frames(v3, _frames(v3, mjds)[0])
    try:
        if not had_w3:
            fr, center, size = _frames(v3, mjds)
            download_visit(fr, v3, center=center, size_deg=size, workers=4, source=source)
        fr, center, size = _frames(v4)
        download_visit(fr, v4, center=center, size_deg=size, workers=4, source=source)
        n = C.blind_sheets(v3, log=lambda *a: None)
        w4 = sum(1 for _ in v4.glob("*-w4-int-1b.fits*"))
    finally:
        C.delete_fits(v3, ("4",) if had_w3 else ("3", "4"))
    return {"sheets": n, "w4_frames": w4, "fetched_w3": not had_w3, "seconds": round(time.time() - t0, 1),
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def split_kept(out, log=print) -> int:
    """The visits whose blind sheets got the W4 stacks drawn in (their old
    ones in ``KEEP_DIR``): the sheet with W4 to ``detNNN_w4.png``, the old
    one back. How many sheets."""
    n = 0
    for d in _state(out)["visits"]:
        v3 = Path(d)
        keep, blind = v3 / KEEP_DIR, v3 / C.BLIND_DIR
        if not keep.is_dir():
            continue
        for old in sorted(keep.glob("det*.png")):
            new = blind / old.name
            if new.exists() and new.read_bytes() != old.read_bytes():
                new.replace(C.w4_sheet(new))
                n += 1
            shutil.copy2(old, new)
        shutil.rmtree(keep)
    log(f"{n} sheets with W4 moved to *_w4.png, the blind ones put back")
    return n


def _one(vdir, source):
    os.nice(10)
    try:
        return vdir, redraw(vdir, source), None
    except BaseException:
        return vdir, None, traceback.format_exc(limit=3)


def run(out, verdicts=("confirmed", "likely"), jobs: int = 3, limit: int = None, log=print) -> dict:
    out = Path(out)
    db = C.connect(out)
    settings = json.loads((db.execute("SELECT value FROM meta WHERE key='settings'").fetchone() or ["{}"])[0])
    source = settings.get("source", "s3")
    dirs = todo_all(out, verdicts)[:limit]
    st = _state(out)
    logf = open(out / LOG, "a", buffering=1)
    say = lambda m: (log(m), logf.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {m}\n"))
    say(f"W4 backfill: {len(dirs)} visits (those with W4 drawn into the blind sheets first) ({', '.join(verdicts)}), {jobs} at a time")
    t0, k = time.time(), 0
    with ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(_one, d, source) for d in dirs]
        for fu in as_completed(futs):
            d, res, err = fu.result()
            k += 1
            if err:
                st["failed"][d] = err.strip().splitlines()[-1][:300]
                say(f"[{k}/{len(dirs)}] FAILED {d}: {st['failed'][d]}")
            else:
                st["visits"][d] = res
                st["failed"].pop(d, None)
                eta = (time.time() - t0) / k * (len(dirs) - k) / 3600
                say(f"[{k}/{len(dirs)}] {d}: {res['sheets']} sheets, {res['w4_frames']} W4 frames, "
                    f"{res['seconds']:.0f} s; ~{eta:.1f} h left")
            tmp = out / (STATE + ".part")
            tmp.write_text(json.dumps(st))
            tmp.replace(out / STATE)
    say(f"W4 backfill done: {len(st['visits'])} visits redrawn in all, {len(st['failed'])} failed")
    return st
