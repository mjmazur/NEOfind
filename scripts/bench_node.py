#!/usr/bin/env python
"""Node benchmark: how fast one machine searches WISE visits on its CPUs.

The campaign's cost is almost all ``neodetect detect`` (registration,
preprocessing, the null calibration and the shift-and-stack search); the
other steps per visit take seconds. This times that step on a fixed bundle
of real campaign visits (W3 with their W4 twins), with the campaign's own
settings, on the CPU backend (numba), so nodes can be compared and the
cluster's throughput projected.

  # on the campaign machine: a bundle (copied from the test data and the
  # campaign's prefetched visits), then a tarball to copy to the cluster
  python scripts/bench_node.py bundle ~/neofind/bench_bundle --from ~/neofind/campaign_w3w4

  # on each node (one node at a time; nothing else running on it)
  python scripts/bench_node.py run BUNDLE                # full: about 1-3 h
  python scripts/bench_node.py run BUNDLE --quick        # about 15-40 min

  # anywhere: one table from all the nodes' results
  python scripts/bench_node.py compare BUNDLE/results/*.json

``run`` does three things and writes ``BUNDLE/results/<host>.json`` after
each measurement (a killed job keeps what it finished):

1. warm-up: one search, to compile the numba kernels (cached after that);
2. scaling: one visit at 1, 2, 4, ... threads up to all the cores;
3. throughput: all the cores kept busy as J concurrent searches of T
   threads each (J x T = cores), several layouts, each through a queue of
   visits; visits per hour for each, the node's best is what counts.

Every search's detections are kept (position, rate, score), and
``compare`` checks them against a baseline node's: a node that finds
something different is reported, not just a slower or faster one.

Runs only on the CPU: CUDA_VISIBLE_DEVICES is emptied and
NEOFIND_PREP_GPU=0, unless ``--backend cupy`` (a GPU reference run).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STACK_RATE_MAX = 0.25  # deg/day: the campaign's --stack-rate-max (settings), the same on every node
VERSION = 1


# ---------------------------------------------------------------- bundle

def _visit_pairs(base: Path):
    """(W3 visit dir, W4 twin or None) under ``base``: <field>_w3/<date>."""
    for d in sorted(base.glob("*_w3/*")):
        if d.is_dir() and list(d.glob("*-w3-int-1b.fits*")) and (d / "visit.json").exists():
            tw = d.parent.parent / d.parent.name.replace("_w3", "_w4") / d.name
            yield d, (tw if (tw / "visit.json").exists() and list(tw.glob("*-w4-int-1b.fits*")) else None)


def cmd_bundle(a) -> None:
    dest = Path(a.dest).expanduser()
    vis = dest / "visits"
    vis.mkdir(parents=True, exist_ok=True)
    sources = [ROOT / "testdata" / "neowise"]
    if a.source:
        sources.append(Path(a.source).expanduser() / "data")
    have = {p.parent.name + "/" + p.name for p, _ in _visit_pairs(vis)}
    for src in sources:
        for w3, w4 in _visit_pairs(src):
            if len(have) >= a.n:
                break
            key = w3.parent.name + "/" + w3.name
            if key in have or w4 is None:  # the campaign searches W3 + W4 jointly; keep the bundle like it
                continue
            for d in (w3, w4):
                shutil.copytree(d, vis / d.parent.name / d.name, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("*.log", "detections.json", "review*", "blind*"))
            have.add(key)
            print("added", key)
    pairs = list(_visit_pairs(vis))
    manifest = {"version": VERSION, "made": dt.datetime.now().isoformat(timespec="seconds"),
                "stack_rate_max": STACK_RATE_MAX,
                "visits": [{"w3": str(w3.relative_to(vis)), "w4": str(w4.relative_to(vis)) if w4 else None,
                            "frames": len(list(w3.glob("*-w3-int-1b.fits*"))),
                            "mb": round(sum(f.stat().st_size for d in (w3, w4) if d for f in d.iterdir()) / 1e6, 1)}
                           for w3, w4 in pairs]}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(pairs)} visits in {vis}")
    if a.tar:
        tar = dest.parent / (dest.name + ".tar")
        subprocess.run(["tar", "-cf", str(tar), "-C", str(dest.parent), dest.name + "/visits",
                        dest.name + "/manifest.json"], check=True)
        print(f"tarball: {tar} ({tar.stat().st_size / 1e6:.0f} MB) - the code goes separately (git)")


# ---------------------------------------------------------------- machine

def _lscpu() -> dict:
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    kv = dict(line.split(":", 1) for line in out.splitlines() if ":" in line)
    return {k.strip(): v.strip() for k, v in kv.items()}


def machine() -> dict:
    ls = _lscpu()
    try:
        allowed = len(os.sched_getaffinity(0))  # what a batch scheduler gives this job
    except AttributeError:
        allowed = os.cpu_count()
    mem = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                mem = round(int(line.split()[1]) / 1e6, 1)
    except OSError:
        pass
    vers = {}
    for mod in ("numpy", "numba", "scipy", "astropy"):
        try:
            vers[mod] = __import__(mod).__version__
        except Exception:
            vers[mod] = None
    try:
        import numba
        vers["numba_threading_layer_env"] = os.environ.get("NUMBA_THREADING_LAYER")
        vers["numba_max_threads"] = numba.config.NUMBA_NUM_THREADS
    except Exception:
        pass
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, timeout=10).stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        commit, dirty = None, None
    return {"host": socket.gethostname(), "cpu": ls.get("Model name"), "logical_cpus": os.cpu_count(),
            "allowed_cpus": allowed, "sockets": ls.get("Socket(s)"), "cores_per_socket": ls.get("Core(s) per socket"),
            "threads_per_core": ls.get("Thread(s) per core"), "numa_nodes": ls.get("NUMA node(s)"),
            "max_mhz": ls.get("CPU max MHz"), "mem_gb": mem, "load_at_start": os.getloadavg(),
            "python": platform.python_version(), "versions": vers, "commit": commit, "dirty": dirty,
            "slurm_job": os.environ.get("SLURM_JOB_ID")}


# ---------------------------------------------------------------- one search

class Search:
    """One ``neodetect detect`` on a private copy (hard links) of a visit."""

    def __init__(self, bundle: Path, visit: dict, scratch: Path, tag: str, threads: int, backend: str):
        self.visit, self.threads, self.tag = visit, threads, tag
        self.dir = scratch / tag
        if self.dir.exists():
            shutil.rmtree(self.dir)
        vis = bundle / "visits"
        for k in ("w3", "w4"):
            if visit.get(k):
                _link_tree(vis / visit[k], self.dir / visit[k])
        self.w3 = self.dir / visit["w3"]
        self.out = self.dir / "detections.json"
        self.log = self.dir / "detect.log"
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads),
               "MKL_NUM_THREADS": str(threads), "PYTHONUNBUFFERED": "1"}
        if backend != "cupy":
            env.update(CUDA_VISIBLE_DEVICES="", NEOFIND_PREP_GPU="0")
        self.args = [sys.executable, "-m", "neodetect", "detect", str(self.w3), "--threads", str(threads),
                     "--stack-rate-max", str(STACK_RATE_MAX), "--backend", backend, "-o", str(self.out)]
        self.env = env
        self.proc = None
        self.t0 = None

    def start(self):
        self.t0 = time.time()
        self.fh = open(self.log, "w")
        self.proc = subprocess.Popen(self.args, stdout=self.fh, stderr=subprocess.STDOUT, env=self.env,
                                     cwd=str(ROOT))
        return self

    def finish(self, status: int, ru) -> dict:
        wall = time.time() - self.t0
        self.fh.close()
        rc = os.waitstatus_to_exitcode(status)
        r = {"visit": self.visit["w3"], "threads": self.threads, "wall_s": round(wall, 2), "rc": rc,
             "cpu_s": round(ru.ru_utime + ru.ru_stime, 1), "max_rss_mb": round(ru.ru_maxrss / 1024, 0)}
        if rc == 0 and self.out.exists():
            doc = json.loads(self.out.read_text())
            st = doc.get("stats", {})
            r.update(detect_s=_r(st.get("detect_s")), null_s=_r(st.get("null_s")),
                     backend=doc.get("config", {}).get("backend"),
                     detections=[[round(d["ra_deg"], 5), round(d["dec_deg"], 5), round(d["rate_deg_day"], 4),
                                  round(d["score"], 2), bool(d.get("detected"))] for d in doc.get("detections", [])])
        else:
            r["error"] = self.log.read_text()[-2000:] if self.log.exists() else "no log"
        return r

    def cleanup(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def _r(x, n=2):
    return None if x is None else round(float(x), n)


def _link_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file():
            try:
                os.link(f, dst / f.name)
            except OSError:  # another filesystem: copy
                shutil.copy2(f, dst / f.name)


def run_queue(bundle, visits, scratch, jobs, threads, n, backend, label) -> list:
    """``n`` searches, ``jobs`` at a time, cycling through ``visits``."""
    todo = [(k, visits[k % len(visits)]) for k in range(n)]
    running, done = {}, []
    while todo or running:
        while todo and len(running) < jobs:
            k, v = todo.pop(0)
            s = Search(bundle, v, scratch, f"{label}_{k}", threads, backend).start()
            running[s.proc.pid] = s
        pid, status, ru = os.wait4(-1, 0)
        s = running.pop(pid, None)
        if s is None:
            continue
        r = s.finish(status, ru)
        s.cleanup()
        done.append(r)
        mark = "ok" if r["rc"] == 0 else f"FAILED rc={r['rc']}"
        print(f"    {label}: {r['visit']} {r['wall_s']:.0f} s ({r.get('detect_s')} search, "
              f"{r.get('null_s')} null) {mark}", flush=True)
    return done


# ---------------------------------------------------------------- run

def _thread_steps(cores: int) -> list:
    t, out = 1, []
    while t < cores:
        out.append(t)
        t *= 2
    return out + [cores]


def _layouts(cores: int) -> list:
    """(jobs, threads) with jobs x threads = cores (or nearly), widest first."""
    out = []
    for t in (cores, cores // 2, 12, 8, 6, 4, 3, 2):
        if 1 <= t <= cores and (cores // t, t) not in out:
            out.append((cores // t, t))
    return out


def cmd_run(a) -> None:
    bundle = Path(a.bundle).expanduser().resolve()
    man = json.loads((bundle / "manifest.json").read_text())
    visits = man["visits"]
    m = machine()
    cores = a.cores or m["allowed_cpus"]
    scratch = Path(a.scratch or os.environ.get("TMPDIR") or (bundle / "scratch")).expanduser() / f"bench_{os.getpid()}"
    scratch.mkdir(parents=True, exist_ok=True)
    out = Path(a.out) if a.out else bundle / "results" / f"{m['host']}{('_' + a.label) if a.label else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {"version": VERSION, "bench": "neofind-node", "started": dt.datetime.now().isoformat(timespec="seconds"),
           "machine": m, "cores_used": cores, "backend": a.backend, "quick": a.quick,
           "stack_rate_max": STACK_RATE_MAX, "bundle_visits": [v["w3"] for v in visits],
           "warmup": None, "scaling": [], "throughput": []}

    def save():
        res["updated"] = dt.datetime.now().isoformat(timespec="seconds")
        out.write_text(json.dumps(res, indent=1))

    print(f"{m['host']}: {m['cpu']}, {cores} cores used of {m['logical_cpus']} "
          f"({m['sockets']} socket(s), {m['threads_per_core']} thread(s)/core), {m['mem_gb']} GB; "
          f"load {m['load_at_start'][0]:.1f}")
    if m["load_at_start"][0] > 0.25 * cores:
        print(f"  warning: the node is busy (load {m['load_at_start'][0]:.1f}): timings will be slow and noisy")
    print(f"results: {out}")
    try:
        ref = sorted(visits, key=lambda v: v["frames"])[len(visits) // 2]  # a typical visit
        print("1. warm-up (compiles the numba kernels)")
        res["warmup"] = run_queue(bundle, [ref], scratch, 1, cores, 1, a.backend, "warmup")[0]
        save()
        if res["warmup"]["rc"] != 0:
            print(res["warmup"].get("error", ""))
            sys.exit("the warm-up search failed; see above")
        if a.smoke:  # the tool works here: one search done, nothing more
            print("smoke test passed (warm-up search ok)")
            return
        steps = [cores] if a.quick else [t for t in _thread_steps(cores) if t >= a.min_threads]
        print(f"2. scaling: {ref['w3']} at {steps} threads")
        for t in steps:
            res["scaling"] += run_queue(bundle, [ref], scratch, 1, t, 1, a.backend, f"scale{t}")
            save()
        layouts = _layouts(cores)
        if a.quick:
            layouts = [lay for lay in layouts if lay[1] in (cores, max(4, cores // 6))][:2] or layouts[:2]
        print(f"3. throughput: layouts (jobs x threads) {layouts}")
        for jobs, threads in layouts:
            n = max(len(visits), jobs) if a.quick else max(2 * len(visits), 2 * jobs)
            t0 = time.time()
            runs = run_queue(bundle, visits, scratch, jobs, threads, n, a.backend, f"tp{jobs}x{threads}")
            wall = time.time() - t0
            ok = [r for r in runs if r["rc"] == 0]
            res["throughput"].append({"jobs": jobs, "threads": threads, "searches": len(runs), "failed": len(runs) - len(ok),
                                      "wall_s": round(wall, 1),
                                      "visits_per_hour": round(len(ok) / wall * 3600, 2) if wall else None,
                                      "mean_wall_per_search_s": round(sum(r["wall_s"] for r in ok) / len(ok), 1) if ok else None,
                                      "runs": runs})
            print(f"  {jobs} x {threads}: {res['throughput'][-1]['visits_per_hour']} visits/hour")
            save()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    best = max(res["throughput"], key=lambda r: r["visits_per_hour"] or 0, default=None)
    if best:
        res["best"] = {k: best[k] for k in ("jobs", "threads", "visits_per_hour")}
        print(f"best: {best['jobs']} x {best['threads']} threads, {best['visits_per_hour']} visits/hour")
    res["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    save()


# ---------------------------------------------------------------- compare

def _match(a, b, tol_deg=2.0 / 3600) -> tuple:
    """Detections (score >= its 'detected' flag) of ``a`` found in ``b``."""
    da = [d for d in a if d[4]]
    db = [d for d in b if d[4]]
    hit = sum(1 for x in da if any(abs(x[0] - y[0]) * max(0.1, abs(math.cos(math.radians(x[1])))) < tol_deg
                                   and abs(x[1] - y[1]) < tol_deg for y in db))
    return len(da), len(db), hit


def cmd_compare(a) -> None:
    res = [json.loads(Path(p).read_text()) for p in a.results]
    if not res:
        sys.exit("no results")
    base = next((r for r in res if r["machine"]["host"] == a.baseline), res[0]) if a.baseline else res[0]
    rows = []
    for r in res:
        m = r["machine"]
        sc = {s["threads"]: s for s in r["scaling"] if s["rc"] == 0}
        one = sc.get(min(sc)) if sc else None
        full = sc.get(max(sc)) if sc else None
        b = r.get("best") or {}
        rows.append((m["host"], (m["cpu"] or "?")[:34], r["cores_used"], r["backend"],
                     f"{full['wall_s']:.0f}" if full else "-",
                     f"{one['wall_s'] / full['wall_s']:.1f}x/{max(sc)}" if one and full and min(sc) == 1 else "-",
                     f"{b.get('jobs', '-')}x{b.get('threads', '-')}", b.get("visits_per_hour", "-")))
    hdr = ("host", "cpu", "cores", "backend", "1 visit, all cores (s)", "speed-up 1->N", "best layout", "visits/h")
    w = [max(len(str(x)) for x in col) for col in zip(hdr, *rows)]
    for row in [hdr] + rows:
        print("  ".join(str(x).ljust(n) for x, n in zip(row, w)))
    total = sum(float(r[-1]) for r in rows if r[-1] != "-" and r[3] != "cupy")
    print(f"\nall CPU nodes together: {total:.1f} visits/hour (sum of each node's best)")
    if a.campaign_rate:
        print(f"campaign machine now: {a.campaign_rate} visits/hour -> the CPU nodes are "
              f"{total / a.campaign_rate:.1f}x that; both together {total + a.campaign_rate:.1f} visits/hour")
    # do the nodes find the same things?
    print(f"\nresults against {base['machine']['host']} (detections flagged 'detected', matched within 2\"):")

    def per_visit(r):
        out = {}
        for s in [r.get("warmup") or {}] + r["scaling"] + [x for t in r["throughput"] for x in t["runs"]]:
            if s.get("rc") == 0 and "detections" in s:
                out.setdefault(s["visit"], s["detections"])
        return out
    bv = per_visit(base)
    for r in res:
        if r is base:
            continue
        rv = per_visit(r)
        diffs = []
        for v, dets in rv.items():
            if v in bv:
                na, nb, hit = _match(bv[v], dets)
                if not (na == nb == hit):
                    diffs.append(f"{v}: {na} vs {nb}, {hit} in common")
        print(f"  {r['machine']['host']}: {len(rv)} visits compared, "
              + ("identical" if not diffs else "DIFFERENT: " + "; ".join(diffs)))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundle", help="make the bundle of visits (on the campaign machine)")
    b.add_argument("dest")
    b.add_argument("--from", dest="source", help="campaign OUT: also take its fetched (prefetched) visits")
    b.add_argument("--n", type=int, default=6, help="visits in the bundle (default 6)")
    b.add_argument("--tar", action="store_true", help="also write DEST.tar to copy to the cluster")
    r = sub.add_parser("run", help="benchmark this node")
    r.add_argument("bundle")
    r.add_argument("--quick", action="store_true", help="all cores only, two layouts, one pass of the visits")
    r.add_argument("--smoke", action="store_true", help="only the warm-up search: check the setup works")
    r.add_argument("--cores", type=int, default=None, help="cores to use (default: all this job may use)")
    r.add_argument("--min-threads", type=int, default=1, help="scaling: start at this many threads (1 is slow)")
    r.add_argument("--backend", default="numba", choices=("numba", "cupy", "numpy"),
                   help="numba (CPU, default); cupy for a GPU reference run")
    r.add_argument("--scratch", help="working space (default: $TMPDIR, else BUNDLE/scratch); local disk is best")
    r.add_argument("--label", help="added to the results file name (e.g. node1)")
    r.add_argument("--out", help="results JSON (default BUNDLE/results/<host>[_label].json)")
    c = sub.add_parser("compare", help="one table from several nodes' results")
    c.add_argument("results", nargs="+")
    c.add_argument("--baseline", help="host whose detections the others are checked against (default: the first)")
    c.add_argument("--campaign-rate", type=float, help="the campaign machine's visits/hour, for the projection")
    a = p.parse_args(argv)
    {"bundle": cmd_bundle, "run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
