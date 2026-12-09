"""Repeats: the same object found more than once.

Neighbouring fields overlap and their visits share exposures, so an
asteroid in the overlap is found by both searches (from mostly the same
data, the visits' reference times ~13 h apart); a day or two later the
next scans find it again. Such detections are grouped -- by position and
motion only, never by the catalogue, so the review stays blind -- and
the review shows one per group, a verdict applying to all of them, while
the orbit fit takes the positions from every one (``orbit.orbit_group``).

Two detections are the same object when, carried along one's motion to
the other's reference time, they are within ``TOL_ARCSEC`` + ``TOL_CURVE``
* dt^2 (the motion isn't quite straight), their motions agree to
``RATE_FRAC`` of the faster, and their times are within ``MAX_DT_DAYS``.
On the campaign's 157 pairs of detections of one catalogued asteroid
within 3 days, that matched all 157 and no two different asteroids
(365,698 pairs within 3 deg and 3 days)."""
import math

import numpy as np

TOL_ARCSEC = 15.0
TOL_CURVE = 20.0  # arcsec/day^2
RATE_FRAC = 0.2
MAX_DT_DAYS = 3.0


def _xyz(ra, dec):
    r, d = np.radians(ra), np.radians(dec)
    return np.stack([np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)], -1)


def _velocity(rate, pa, dec):
    """(dRA cos dec, dDec) in deg/day."""
    p = math.radians(pa)
    return rate * math.sin(p), rate * math.cos(p)


def _carry(ra, dec, rate, pa, dt):
    vx, vy = _velocity(rate, pa, dec)
    return ra + vx * dt / max(math.cos(math.radians(dec)), 1e-6), dec + vy * dt


def _sep_arcsec(ra1, dec1, ra2, dec2) -> float:
    c = float(np.clip(_xyz(ra1, dec1) @ _xyz(ra2, dec2), -1.0, 1.0))
    return math.degrees(math.acos(c)) * 3600.0


def same_object(a: dict, b: dict) -> bool:
    """``a``, ``b``: dicts with ra, dec (deg), t_ref (MJD), rate (deg/day), pa (deg)."""
    dt = b["t_ref"] - a["t_ref"]
    if abs(dt) > MAX_DT_DAYS:
        return False
    va, vb = np.array(_velocity(a["rate"], a["pa"], a["dec"])), np.array(_velocity(b["rate"], b["pa"], b["dec"]))
    if np.hypot(*(va - vb)) > RATE_FRAC * max(a["rate"], b["rate"], 0.02):
        return False
    tol = TOL_ARCSEC + TOL_CURVE * dt * dt
    return (_sep_arcsec(*_carry(a["ra"], a["dec"], a["rate"], a["pa"], dt), b["ra"], b["dec"]) < tol and
            _sep_arcsec(*_carry(b["ra"], b["dec"], b["rate"], b["pa"], -dt), a["ra"], a["dec"]) < tol)


def groups(rows) -> dict:
    """{id: group id} for ``rows`` (dicts with id, ra, dec, t_ref, rate,
    pa); the group id is its lowest member id, None for one alone."""
    from scipy.spatial import cKDTree
    rows = [r for r in rows if None not in (r["ra"], r["dec"], r["t_ref"], r["rate"], r["pa"])]
    if not rows:
        return {}
    P = _xyz(np.array([r["ra"] for r in rows]), np.array([r["dec"] for r in rows]))
    tree = cKDTree(P)
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(rows):
        reach = math.radians(a["rate"] * MAX_DT_DAYS + (TOL_ARCSEC + TOL_CURVE * MAX_DT_DAYS ** 2) / 3600.0)
        for j in tree.query_ball_point(P[i], 2 * math.sin(min(reach, math.pi) / 2)):
            if j > i and find(i) != find(j) and same_object(a, rows[j]):
                parent[find(i)] = find(j)
    members = {}
    for i, r in enumerate(rows):
        members.setdefault(find(i), []).append(r["id"])
    out = {}
    for ids in members.values():
        g = min(ids) if len(ids) > 1 else None
        out.update({i: g for i in ids})
    return out


def assign(db) -> set:
    """Recompute every candidate's ``grp``; the groups (ids) with a member
    added or changed."""
    rows = [dict(r) for r in db.execute("SELECT id, ra, dec, t_ref, rate, pa, grp FROM candidates")]
    new = groups(rows)
    changed, todo = set(), []
    for r in rows:
        g = new.get(r["id"])
        if g != r["grp"]:
            todo.append((g, r["id"]))
            changed.update(x for x in (g, r["grp"]) if x is not None)
    if todo:
        with db:
            db.executemany("UPDATE candidates SET grp=? WHERE id=?", todo)
    return changed
