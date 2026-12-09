"""Precoveries (``neowise.precovery``): what counts as one, and its ADES rows."""
import math

from neodetect.report import ades_rows, check_ades
from neowise import precovery as P

T0 = 55413.5


def _det(n=5, astrometry=True):
    fr = [{"frame": k, "mjd": T0 + 0.066 * k, "ra_deg": 226.8 + 0.001 * k, "dec_deg": -14.3, "used": True, "z": 8.0}
          for k in range(n)]
    d = {"detected": True, "frames": fr, "known_id": "2025 EF12", "score": 30.0}
    if astrometry:
        d["astrometry"] = [{"frame": f["frame"], "mjd": f["mjd"], "ra": f["ra_deg"], "dec": f["dec_deg"]} for f in fr]
    return d


ROW = {"id": 7, "visit_dir": "/x", "det": 0, "known_name": "2025 EF12", "verdict": "confirmed"}
META = [{"erth2sc": [1e-5, 2e-5, 3e-5]} for _ in range(5)]


def _hz(off_arcsec, sig3):
    return {"pos": [(f["ra_deg"], f["dec_deg"] + off_arcsec / 3600, sig3, sig3) for f in _det()["frames"]], "arc": "x"}


def test_designations():
    assert P.designation("Mimosa (1079)") == "1079"
    assert P.designation("2015 PL315 (841802)") == "841802"
    assert P.designation("2025 EF12") == "2025 EF12"


def test_a_precovery_needs_new_earlier_and_identified():
    later = [("2019-07-26T09:54:51.840Z", "F51")]
    r = P.assess(ROW, _det(), META, later, _hz(2.0, 30.0))
    assert r["new"] and r["earlier"] and r["spacecraft"] and r["ident"] == "verified"
    assert P.reportable(r)
    assert not P.reportable(dict(r, verdict=None))  # not reviewed
    assert P.reportable(dict(r, verdict="likely"), verdicts=("confirmed", "likely"))
    # JPL's orbit too uncertain to check: only with skybot_only
    s = P.assess(ROW, _det(), META, later, _hz(1000.0, 53000.0))
    assert s["ident"] == "skybot-only" and not P.reportable(s) and P.reportable(s, skybot_only=True)
    nan = float("nan")
    assert P.assess(ROW, _det(), META, later, _hz(1.0, nan))["ident"] == "skybot-only"
    # off by more than the 3 sigma (and 5"): not the same object
    assert P.assess(ROW, _det(), META, later, _hz(40.0, 30.0))["ident"] == "inconsistent"
    assert P.assess(ROW, _det(), META, later, _hz(4.0, 1.0))["ident"] == "verified"  # within 5"


def test_already_reported_or_inside_the_record_is_not_a_precovery():
    t = _det()["frames"][2]["mjd"]
    from astropy.time import Time
    same = [(Time(t, format="mjd", scale="utc").isot + "Z", "C51")]  # WISE reported this exposure in 2010
    r = P.assess(ROW, _det(), META, same, _hz(1.0, 10.0))
    assert r["mpc"]["same_exposures"] == 1 and not r["new"] and not P.reportable(r)
    older = [("2009-01-01T00:00:00Z", "G96")]
    r = P.assess(ROW, _det(), META, older, _hz(1.0, 10.0))
    assert r["new"] and not r["earlier"] and not P.reportable(r)


def test_needs_the_saved_spacecraft_positions():
    r = P.assess(ROW, _det(), [{} for _ in range(5)], [], _hz(1.0, 10.0))
    assert not r["spacecraft"] and not P.reportable(r)


def test_ades_rows_without_fits():
    d = _det()
    doc = {"stats": {"t_ref_mjd": T0, "pixel_scale_arcsec": 2.75}, "detections": [d]}
    rows = ades_rows(doc, P.ades_headers(META))
    assert len(rows) == 5 and rows[0]["stn"] == "C51" and rows[0]["sys"] == "ICRF_KM" and rows[0]["ctr"] == "399"
    assert math.isclose(float(rows[0]["pos1"]), 1e-5 * 149597870.7, rel_tol=1e-6)
    assert rows[0]["provID"] == "2025 EF12" and rows[0]["permID"] == ""
    assert check_ades(rows, "J. Smith", ["J. Smith"]) == []


def test_only_those_that_improve_the_orbit_unless_all():
    r = P.assess(ROW, _det(), META, [], _hz(0.8, 0.3))  # JPL knows the 2010 position to 0.1"
    assert r["ident"] == "verified" and not r["adds"]
    assert not P.reportable(r) and P.reportable(r, all_=True)
    assert P.assess(ROW, _det(), META, [], _hz(0.8, 3.0))["adds"]
