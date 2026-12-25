"""A chunk of the campaign searched on another machine (a node), and its
results brought back.

The main campaign gives a node a set of fields that nobody has started
(``assign``: by default off the ecliptic, beyond the near band, in the
campaign's own random field order) and marks them ``node:<name>`` so it
never takes them itself. The node runs the ordinary campaign on just those
fields, on its CPUs if it has no GPU (``neodetect``'s numba backend, with
the main campaign's search settings, which the node cannot change), and
packs what it has searched (``pack``): every searched visit's files (the
detections, the blind review sheets, the logs, and the W3 FITS still kept
for an ADES report) and its rows of the database. The main campaign takes
the pack in (``merge``): files under its own ``data/``, paths rewritten,
rows added (new candidate ids; a verdict already given is never touched),
repeats regrouped, and the fields marked done. Packs are incremental and
merging one twice is harmless.

    # main machine
    neowise node assign OUT --name meteorwrong --fields 500    # -> OUT/nodes/meteorwrong_....json
    # node
    neowise node init NODE_DIR ASSIGNMENT.json
    neowise campaign run NODE_DIR --hours 0-24 --tz '' --no-yield-gpu
    neowise node pack NODE_DIR                                  # -> NODE_DIR/packs/....tar.gz
    # main machine
    neowise node merge OUT PACK.tar.gz
    neowise node release OUT --name meteorwrong                 # fields it never started back to the queue

Nothing here talks to another machine: the assignment and the packs are
files, copied by hand (scp, a USB disk).
"""

from __future__ import annotations

import io
import json
import os
import sqlite3
import socket
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

from . import campaign as C

ASSIGNED = "node:"  # a main campaign field given to a node: status 'node:<name>'
FORMAT = 1
NODES_META = "nodes"  # main campaign: {name: {"fields": [ids], "assignments": [...], "merged": [...]}}
NODE_META = "node"  # node campaign: {"name", "main", "settings", "assignments"}
# the search settings a node takes from the main campaign (``Settings``), so its results are the same search
SEARCH_SETTINGS = ("stack_rate_max", "size", "tables", "max_span", "min_frames", "w4_min")
# the candidates columns a search writes (``Campaign.record``, ``fill_known_v``); the review's are the main's own
SEARCH_COLUMNS = ("visit_dir", "det", "status", "gate", "w4_score", "score", "n_frames", "ra", "dec", "t_ref", "rate",
                  "pa", "mag", "near", "sheet", "known_name", "arc_arcsec", "span_hours", "orb_variant", "orb_a",
                  "orb_e", "orb_i", "orb_rh", "p_neo", "p_neo_flat", "known_v", "var_amp", "var_sig", "var_w4")
TEXT_SUFFIXES = (".json", ".log")  # files whose paths are rewritten on merge


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _meta(db, key, default=None):
    r = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(r[0]) if r else default


def _set_meta(db, key, value) -> None:
    with db:
        db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (key, json.dumps(value)))


def _add_column(db, table, col, decl) -> None:
    if col not in {r[1] for r in db.execute(f"PRAGMA table_info({table})")}:
        with db:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")


def node_info(db) -> dict | None:
    """The node's assignment details, or None for a main campaign."""
    return _meta(db, NODE_META)


def _check_name(name: str) -> str:
    if not name or not all(c.isalnum() or c in "-_" for c in name):
        raise ValueError(f"node name {name!r}: letters, digits, - and _ only")
    return name


# ---------------------------------------------------------------- main machine

def assign(out, name: str, n_fields: int, lat_min: float = None, lat_max: float = 90.0, path=None,
           log=print) -> Path:
    """Give node ``name`` the next ``n_fields`` fields nobody has started
    with ``lat_min`` < |ecliptic latitude| <= ``lat_max`` (``lat_min``: the
    campaign's near band, so off the ecliptic), in the campaign's field
    order; they become ``node:<name>``. The assignment file to copy to the
    node (the fields, the search settings, the orbit prior)."""
    out = Path(out).resolve()
    _check_name(name)
    db = C.connect(out)
    if node_info(db):
        raise SystemExit(f"{out} is a node's campaign: assign from the main one")
    settings = _meta(db, "settings", {}) or {}
    if lat_min is None:
        lat_min = float(settings.get("lat_max", 10.0))
    rows = [dict(r) for r in db.execute(
        "SELECT * FROM fields WHERE status='pending' AND elat IS NOT NULL AND ABS(elat) > ? AND ABS(elat) <= ? "
        "ORDER BY ord LIMIT ?", (lat_min, lat_max, n_fields))]
    if not rows:
        raise SystemExit(f"no unstarted fields with {lat_min:g} < |ecliptic lat| <= {lat_max:g}")
    with db:  # only those still unstarted (the campaign may be running)
        took = [r for r in rows if db.execute("UPDATE fields SET status=? WHERE id=? AND status='pending'",
                                              (ASSIGNED + name, r["id"])).rowcount]
    defaults = C.Settings()
    made = _stamp()
    doc = {"format": FORMAT, "kind": "neofind-node-assignment", "node": name, "made": made,
           "main": str(out), "main_host": socket.gethostname(),
           "settings": {k: settings.get(k, getattr(defaults, k)) for k in SEARCH_SETTINGS},
           "fields": [{k: r[k] for k in ("id", "ra", "dec", "elon", "elat", "ord")} for r in took]}
    prior = out / C.PRIOR_NAME
    if prior.exists():
        doc["prior"] = json.loads(prior.read_text())
    path = Path(path) if path else out / "nodes" / f"{name}_{made}_{len(took)}fields.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))
    nodes = _meta(db, NODES_META, {}) or {}
    nd = nodes.setdefault(name, {"fields": [], "assignments": [], "merged": []})
    nd["fields"] = sorted(set(nd["fields"]) | {r["id"] for r in took})
    nd["assignments"].append({"made": made, "fields": len(took), "lat": [lat_min, lat_max], "file": str(path)})
    _set_meta(db, NODES_META, nodes)
    el = [abs(r["elat"]) for r in took]
    log(f"{len(took)} fields assigned to {name} (|ecliptic lat| {min(el):.1f}-{max(el):.1f} deg): {path}")
    return path


def release(out, name: str, log=print) -> int:
    """The fields of node ``name`` it has not sent back as done, back to
    the main campaign's queue (when the node is stopped for good); how many."""
    out = Path(out).resolve()
    db = C.connect(out)
    with db:
        n = db.execute("UPDATE fields SET status='pending' WHERE status=?", (ASSIGNED + name,)).rowcount
    nodes = _meta(db, NODES_META, {}) or {}
    if name in nodes:
        done = {r[0] for r in db.execute("SELECT id FROM fields WHERE status IN ('listed','empty')")}
        nodes[name]["fields"] = [i for i in nodes[name]["fields"] if i in done]
        nodes[name].setdefault("released", []).append({"at": _stamp(), "fields": n})
        _set_meta(db, NODES_META, nodes)
    log(f"{n} fields of {name} back in the queue")
    return n


def _backup(db, out: Path, name: str) -> Path:
    p = out / f"backup_{datetime.now():%Y%m%d_%H%M%S}_before_merge_{name}.sqlite"
    dst = sqlite3.connect(str(p))
    with dst:
        db.backup(dst)
    dst.close()
    return p


def _safe_members(tf: tarfile.TarFile):
    """The pack's files under data/, nothing outside it."""
    for m in tf.getmembers():
        p = Path(m.name)
        if m.name == "manifest.json":
            continue
        if p.is_absolute() or ".." in p.parts or p.parts[:1] != ("data",) or not (m.isfile() or m.isdir()):
            raise ValueError(f"unexpected entry in the pack: {m.name}")
        yield m


def merge(out, pack, log=print) -> dict:
    """Take node pack ``pack`` into the main campaign ``out``: its files
    under ``out/data``, the paths in them rewritten, its visits and
    detections added (``visits.node`` says where they were searched), the
    fields it finished marked done, repeats regrouped. The database is
    backed up first. Counts."""
    from . import repeats
    from .orbit import load_prior
    out = Path(out).resolve()
    db = C.connect(out)
    if node_info(db):
        raise SystemExit(f"{out} is a node's campaign: merge into the main one")
    with tarfile.open(pack, "r:*") as tf:
        man = json.load(tf.extractfile("manifest.json"))
        if man.get("kind") != "neofind-node-pack" or man.get("format") != FORMAT:
            raise SystemExit(f"{pack}: not a node pack (format {FORMAT})")
        name = man["node"]
        nodes = _meta(db, NODES_META, {}) or {}
        mine = set((nodes.get(name) or {}).get("fields", []))
        stray = sorted({v["field_id"] for v in man["visits"]} - mine)
        if stray:
            raise SystemExit(f"{pack}: visits of fields not assigned to {name} here: {stray[:10]}")
        backup = _backup(db, out, name)
        log(f"database backed up: {backup}")
        members = list(_safe_members(tf))
        kw = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tf.extractall(out, members=members, **kw)
    src = man["node_dir"].rstrip("/")
    dst = str(out)

    def moved(p):
        return None if p is None else dst + p[len(src):] if p.startswith(src + "/") else p
    for m in members:  # the node's paths in the visits' own files
        if m.isfile() and Path(m.name).suffix in TEXT_SUFFIXES:
            f = out / m.name
            t = f.read_text(errors="surrogateescape")
            if src + "/" in t:
                f.write_text(t.replace(src + "/", dst + "/"), errors="surrogateescape")
    _add_column(db, "visits", "node", "TEXT")
    vcols = [r[1] for r in db.execute("PRAGMA table_info(visits)")]
    with db:
        for v in man["visits"]:
            row = {k: v.get(k) for k in vcols if k in v and k != "node"}
            row["dir"], row["node"] = moved(v["dir"]), name
            ks = list(row)
            db.execute(f"INSERT INTO visits ({', '.join(ks)}) VALUES ({', '.join('?' * len(ks))}) "
                       f"ON CONFLICT (dir) DO UPDATE SET {', '.join(f'{k}=excluded.{k}' for k in ks if k != 'dir')}",
                       [row[k] for k in ks])
        ccols = [c for c in SEARCH_COLUMNS if c in {r[1] for r in db.execute("PRAGMA table_info(candidates)")}]
        for c in man["candidates"]:
            row = [moved(c.get(k)) if k in ("visit_dir", "sheet") else c.get(k) for k in ccols]
            db.execute(f"INSERT INTO candidates ({', '.join(ccols)}) VALUES ({', '.join('?' * len(ccols))}) "
                       "ON CONFLICT (visit_dir, det) DO UPDATE SET "
                       + ", ".join(f"{k}=excluded.{k}" for k in ccols if k not in ("visit_dir", "det")), row)
        done = 0
        for f in man["fields"]:
            if f["complete"]:
                done += db.execute("UPDATE fields SET status=?, n_visits=?, error=? WHERE id=? AND status=?",
                                   (f["status"], f["n_visits"], f.get("error"), f["id"], ASSIGNED + name)).rowcount
    for v in man["visits"]:
        C.fill_known_v(db, moved(v["dir"]))
    changed = repeats.assign(db)
    prior = out / C.PRIOR_NAME
    joint = C.fit_repeats(db, changed, load_prior(prior) if prior.exists() else None, log=log) if changed else 0
    res = {"node": name, "pack": Path(pack).name, "made": man["made"], "visits": len(man["visits"]),
           "detections": len(man["candidates"]), "fields_done": done, "repeat_groups": len(changed),
           "joint_orbits": joint, "merged": _stamp()}
    nodes = _meta(db, NODES_META, {}) or {}
    nodes.setdefault(name, {"fields": [], "assignments": [], "merged": []}).setdefault("merged", []).append(res)
    _set_meta(db, NODES_META, nodes)
    with open(out / "campaign.log", "a") as fh:
        fh.write(f"{C._now()} merged {res['pack']} from {name}: {res['visits']} visits, {res['detections']} "
                 f"detections, {done} fields done\n")
    log(f"merged {res['visits']} visits and {res['detections']} detections from {name}; {done} fields done; "
        f"{len(changed)} repeat groups touched, {joint} joint orbits")
    return res


# ---------------------------------------------------------------- node

def init(node_dir, assignment, log=print) -> int:
    """Make (or add to) a node's campaign from an assignment file: its
    fields, the main campaign's search settings, the orbit prior. How many
    fields are new."""
    node_dir = Path(node_dir).resolve()
    doc = json.loads(Path(assignment).read_text())
    if doc.get("kind") != "neofind-node-assignment" or doc.get("format") != FORMAT:
        raise SystemExit(f"{assignment}: not a node assignment (format {FORMAT})")
    node_dir.mkdir(parents=True, exist_ok=True)
    db = C.connect(node_dir)
    info = node_info(db)
    if info is None and db.execute("SELECT COUNT(*) FROM visits").fetchone()[0]:
        raise SystemExit(f"{node_dir} is a campaign of its own: use an empty directory for the node")
    if info and info["name"] != doc["node"]:
        raise SystemExit(f"{node_dir} is node {info['name']}'s, the assignment is for {doc['node']}")
    if info and info["settings"] != doc["settings"]:
        raise SystemExit(f"the main campaign's search settings changed since this node began: {info['settings']} "
                         f"-> {doc['settings']}; start a new node directory")
    unfinished = _unfinished_fields(db)  # earlier assignments' fields not done yet: part of this batch too
    with db:
        n = sum(db.execute("INSERT OR IGNORE INTO fields (id, ra, dec, elon, elat, ord) VALUES (?,?,?,?,?,?)",
                           (f["id"], f["ra"], f["dec"], f["elon"], f["elat"], f["ord"])).rowcount
                for f in doc["fields"])
    info = info or {"name": doc["node"], "main": doc["main"], "main_host": doc.get("main_host"),
                    "settings": doc["settings"], "assignments": []}
    info["assignments"].append({"made": doc["made"], "fields": len(doc["fields"]), "new": n,
                                "batch": sorted(unfinished | {f["id"] for f in doc["fields"]})})
    _set_meta(db, NODE_META, info)
    if "prior" in doc:
        (node_dir / C.PRIOR_NAME).write_text(json.dumps(doc["prior"]))
    left = db.execute("SELECT COUNT(*) FROM fields WHERE status='pending'").fetchone()[0]
    log(f"node {doc['node']} in {node_dir}: {n} new fields ({left} not started)")
    return n


def node_settings(db, s: "C.Settings", log=print) -> None:
    """On a node: the main campaign's search settings over the command
    line's (the results must be the same search)."""
    info = node_info(db)
    for k, v in info["settings"].items():
        if getattr(s, k) != v:
            log(f"node {info['name']}: {k} = {v} (the main campaign's), not {getattr(s, k)}")
            setattr(s, k, v)


def _unfinished_fields(db) -> set:
    """Fields not finished yet: not started, or listed with a visit still to search."""
    return {r[0] for r in db.execute(
        "SELECT id FROM fields f WHERE status NOT IN ('listed','empty') OR EXISTS "
        "(SELECT 1 FROM visits v WHERE v.field_id=f.id AND v.redo=0 AND v.status NOT IN ('done','failed'))")}


def progress(node_dir, window_hours: float = 6.0) -> dict:
    """How far a node's campaign has got with its current batch (the
    latest assignment's fields and those of earlier ones still unfinished
    when it was added; every field for a node set up before batches were
    recorded): fields and visits done, the estimated total (fields not
    listed yet at the listed ones' visits per field), the share done,
    visits per hour over the last ``window_hours`` (or since the start;
    the node's pace, every field) and the hours left at that pace.
    ``all_visits_done``: searched over every assignment."""
    if not (Path(node_dir) / C.DB_NAME).exists():
        raise SystemExit(f"{node_dir}: no campaign here (the node's directory, e.g. ~/neofind/meteorwrong)")
    db = C.connect(Path(node_dir).resolve())
    info = node_info(db) or {}
    batch = set((info.get("assignments") or [{}])[-1].get("batch") or [])
    fstat = {r[0]: r[1] for r in db.execute("SELECT id, status FROM fields")}
    vrows = db.execute("SELECT field_id, status FROM visits WHERE redo=0").fetchall()
    all_done = sum(1 for _, st in vrows if st == "done")
    if batch:
        fstat = {i: st for i, st in fstat.items() if i in batch}
        vrows = [r for r in vrows if r[0] in batch]
    fields, visits, open_fields = {}, {}, set()
    for st in fstat.values():
        fields[st] = fields.get(st, 0) + 1
    for fid, st in vrows:
        visits[st] = visits.get(st, 0) + 1
        if st not in ("done", "failed"):
            open_fields.add(fid)
    n_fields = len(fstat)
    listed = fields.get("listed", 0) + fields.get("empty", 0)
    complete = sum(1 for i, st in fstat.items() if st in ("listed", "empty") and i not in open_fields)
    finished = visits.get("done", 0) + visits.get("failed", 0)
    known = sum(visits.values())
    vpf = known / listed if listed else None
    total = known + (n_fields - listed) * vpf if vpf else None
    now = time.time()
    recent = [r[0] for r in db.execute("SELECT searched_at FROM visits WHERE status='done' AND searched_at >= ? "
                                       "ORDER BY searched_at", (now - window_hours * 3600,))]
    if len(recent) < 3:  # too few lately: since the first visit searched
        recent = [r[0] for r in db.execute("SELECT searched_at FROM visits WHERE status='done' "
                                           "AND searched_at IS NOT NULL ORDER BY searched_at")]
    span = (now - recent[0]) / 3600 if recent else 0.0
    rate = len(recent) / span if len(recent) >= 3 and span > 0.05 else None
    left = max(total - finished, 0) if total is not None else None
    return {"fields": n_fields, "fields_listed": listed, "fields_complete": complete,
            "fields_not_started": fields.get("pending", 0), "visits_done": visits.get("done", 0),
            "visits_failed": visits.get("failed", 0), "visits_known": known,
            "visits_per_field": round(vpf, 2) if vpf else None,
            "visits_total_est": int(round(total)) if total is not None else None,
            "fraction_done": finished / total if total else 0.0,
            "visits_per_hour": round(rate, 2) if rate else None,
            "hours_left": round(left / rate, 1) if rate and left is not None else None,
            "last_searched": max(recent) if recent else None,
            "batch": bool(batch), "all_visits_done": all_done}


def progress_line(p: dict, width: int = 30) -> str:
    """One line: a bar, the share done, counts, the pace and time left."""
    f = p["fraction_done"]
    bar = "#" * int(round(f * width)) + "-" * (width - int(round(f * width)))
    tot = p["visits_total_est"]
    s = (f"[{bar}] {f:5.1%}  visits {p['visits_done'] + p['visits_failed']}/"
         f"{'~' + str(tot) if tot is not None else '?'}  fields {p['fields_complete']}/{p['fields']} complete")
    if p["visits_per_hour"]:
        h = p["hours_left"]
        s += f"  {p['visits_per_hour']:.1f}/h"
        if h is not None:
            s += f", ~{h / 24:.1f} days left" if h >= 48 else f", ~{h:.0f} h left"
    return s


def print_progress(node_dir, watch: float = 0.0) -> None:
    """The node's progress; with ``watch``, again every ``watch`` seconds
    (Ctrl+C to stop)."""
    while True:
        p = progress(node_dir)
        stamp = datetime.now().strftime("%H:%M")
        if not watch:
            print(progress_line(p))
            print(f"  fields: {p['fields_complete']} complete, {p['fields_listed'] - p['fields_complete']} under way, "
                  f"{p['fields_not_started']} not started (of {p['fields']})")
            print(f"  visits: {p['visits_done']} searched, {p['visits_failed']} failed, "
                  f"{p['visits_known'] - p['visits_done'] - p['visits_failed']} queued; "
                  f"{p['visits_per_field'] or '?'} per field so far, ~{p['visits_total_est'] or '?'} in all")
            if p["batch"] and p["all_visits_done"] != p["visits_done"]:
                print(f"  (this batch: the latest assignment and the fields left from earlier ones; "
                      f"{p['all_visits_done']} visits searched over every assignment)")
            if p["last_searched"]:
                ago = (time.time() - p["last_searched"]) / 60
                print(f"  last visit searched {ago:.0f} min ago")
            return
        print(f"{stamp}  {progress_line(p)}", flush=True)
        time.sleep(watch)


def _visit_files(node_dir: Path, d: str, fits: bool):
    """(path, name in the pack) of a searched visit's files and its W4
    twin's; FITS only with ``fits`` (the W3 ones kept for an ADES report)."""
    v3 = Path(d)  # the W4 twin: the same path with the visit's own _w3 tag as _w4 (its FITS are gone by now)
    v4 = v3.parent.with_name(v3.parent.name.replace("_w3", "_w4")) / v3.name
    for v in (v3, v4):
        if not v.is_dir():
            continue
        for f in sorted(v.rglob("*")):
            if f.is_file() and (fits or ".fits" not in f.name) and not f.name.endswith(".part"):
                yield f, f.relative_to(node_dir).as_posix()


def pack(node_dir, path=None, everything: bool = False, fits: bool = True, log=print) -> Path | None:
    """The visits searched since the last pack (``everything``: all of
    them), their files and rows, as one .tar.gz for the main campaign
    (``merge``); None when there is nothing new."""
    node_dir = Path(node_dir).resolve()
    db = C.connect(node_dir)
    info = node_info(db)
    if not info:
        raise SystemExit(f"{node_dir} is not a node (neowise node init)")
    _add_column(db, "visits", "packed", "TEXT")
    visits = [dict(r) for r in db.execute("SELECT * FROM visits WHERE status='done'"
                                          + ("" if everything else " AND packed IS NULL") + " ORDER BY dir")]
    if not visits:
        log("nothing searched since the last pack")
        return None
    dirs = [v["dir"] for v in visits]
    cands = []
    for k in range(0, len(dirs), 500):
        q = dirs[k:k + 500]
        cands += [dict(r) for r in db.execute(f"SELECT * FROM candidates WHERE visit_dir IN ({','.join('?' * len(q))})", q)]
    fields = []
    for f in db.execute("SELECT id, status, n_visits, error FROM fields WHERE status IN ('listed','empty')"):
        open_ = db.execute("SELECT COUNT(*) FROM visits WHERE field_id=? AND (status!='done')", (f["id"],)).fetchone()[0]
        fields.append({**dict(f), "complete": open_ == 0})
    made = _stamp()
    for v in visits:
        v.pop("packed", None)
    man = {"format": FORMAT, "kind": "neofind-node-pack", "node": info["name"], "node_dir": str(node_dir),
           "host": socket.gethostname(), "made": made, "visits": visits, "candidates": cands, "fields": fields,
           "not_started": db.execute("SELECT COUNT(*) FROM fields WHERE status='pending'").fetchone()[0],
           "failed": db.execute("SELECT COUNT(*) FROM visits WHERE status='failed'").fetchone()[0]}
    path = Path(path) if path else node_dir / "packs" / f"{info['name']}_{made}_{len(visits)}visits.tar.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    size = 0
    with tarfile.open(tmp, "w:gz", compresslevel=1) as tf:
        b = json.dumps(man).encode()
        ti = tarfile.TarInfo("manifest.json")
        ti.size, ti.mtime = len(b), int(time.time())
        tf.addfile(ti, io.BytesIO(b))
        for d in dirs:
            for f, arc in _visit_files(node_dir, d, fits):
                tf.add(str(f), arcname=arc, recursive=False)
                size += f.stat().st_size
    os.replace(tmp, path)
    with db:
        db.executemany("UPDATE visits SET packed=? WHERE dir=?", [(made, d) for d in dirs])
    log(f"{path}: {len(visits)} visits, {len(cands)} detections, {sum(f['complete'] for f in fields)} fields "
        f"complete ({size / 1e9:.2f} GB of files; {man['not_started']} fields not started, "
        f"{man['failed']} visits failed)")
    return path
