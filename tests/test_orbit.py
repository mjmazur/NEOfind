import math

import numpy as np

from neowise import orbit


def test_elements_of_a_circular_inclined_orbit():
    # circular orbit of radius 2 AU, inclined 10 deg to the ecliptic
    a, inc = 2.0, math.radians(10.0)
    v = math.sqrt(orbit.GM / a)
    r_ecl = np.array([[a, 0.0, 0.0]])
    v_ecl = np.array([[0.0, v * math.cos(inc), v * math.sin(inc)]])
    c, s = math.cos(orbit.EPS), math.sin(orbit.EPS)
    to_eq = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    el = orbit.elements(r_ecl @ to_eq.T, v_ecl @ to_eq.T)
    assert abs(el["a"][0] - 2.0) < 1e-9 and el["e"][0] < 1e-9
    assert abs(el["i"][0] - 10.0) < 1e-9 and abs(el["q"][0] - 2.0) < 1e-9


def test_propagate_keeps_energy_both_ways():
    r0, v0 = np.array([[1.5, 0.2, 0.1]]), np.array([[0.001, 0.013, 0.002]])
    R, V = orbit.propagate(r0, v0, [-0.6, -0.1, 0.0, 0.3, 0.7])
    en = (V ** 2).sum(-1) / 2 - orbit.GM / np.linalg.norm(R, axis=-1)
    assert np.ptp(en) < 1e-14
    assert np.allclose(R[0, 2], r0[0])


def _synthetic(r_obj, v_obj, mjd, observer, sig=0.3, seed=0):
    """Observations of an object with heliocentric state at mjd[mid]."""
    rng = np.random.default_rng(seed)
    t0 = mjd.mean() + orbit._tdb_offset_days(mjd.mean())
    tt = mjd + orbit._tdb_offset_days(mjd.mean())
    R, V = orbit.propagate(r_obj[None], v_obj[None], tt - t0)
    obs = []
    for k in range(len(mjd)):
        d = R[0, k] - observer[k]
        d = R[0, k] - V[0, k] * np.linalg.norm(d) / orbit.C_AU_DAY - observer[k]
        d /= np.linalg.norm(d)
        ra = math.degrees(math.atan2(d[1], d[0])) % 360
        dec = math.degrees(math.asin(d[2]))
        ra += rng.normal(0, sig) / 3600 / math.cos(math.radians(dec))
        dec += rng.normal(0, sig) / 3600
        obs.append({"frame": k, "mjd": float(mjd[k]), "ra": ra, "dec": dec, "sig": sig, "snr": 20.0,
                    "obs": list(observer[k])})
    return obs


def test_ranging_brackets_a_main_belt_orbit_from_a_one_day_arc():
    # Earth-like observer on a circular 1 AU orbit; frames every 95 min for ~1 day
    mjd = 55300.0 + np.r_[np.arange(7), 9 + np.arange(7)] * 0.066
    n_e = math.sqrt(orbit.GM)
    th = n_e * (mjd - mjd[0])
    observer = np.stack([np.cos(th), np.sin(th), 0 * th], -1)
    # object at opposition-ish quadrature geometry: a = 2.7 AU, e = 0.1, i = 12 deg
    a, e, inc = 2.7, 0.1, math.radians(12.0)
    r_p = a * (1 - e)  # at perihelion
    v_p = math.sqrt(orbit.GM * (1 + e) / r_p)
    ang = math.radians(80.0)  # ~90 deg elongation, as WISE sees
    r_obj = r_p * np.array([math.cos(ang), math.sin(ang), 0.0])
    v_obj = v_p * np.array([-math.sin(ang) * math.cos(inc), math.cos(ang) * math.cos(inc), math.sin(inc)])
    obs = _synthetic(r_obj, v_obj, mjd, observer)
    s = orbit.summarize(orbit.ranging(obs, n_rho=80, n_rhod=41))
    rho_true = np.linalg.norm(r_obj - observer.mean(0))
    assert s["rho"]["p2.5"] < rho_true < s["rho"]["p97.5"]
    el = orbit.elements(r_obj[None], v_obj[None])
    assert s["i"]["p2.5"] < el["i"][0] < s["i"]["p97.5"]
    assert s["chi2_min"] < 3 * s["dof"]


def test_population_prior_pulls_toward_the_sample():
    rng = np.random.default_rng(1)
    prior = orbit.PopulationPrior(rng.normal(2.7, 0.2, 500), rng.uniform(0.05, 0.2, 500), rng.uniform(2, 15, 500))
    assert prior(np.array([2.7]), np.array([0.1]), np.array([8.0]))[0] > \
        20 * prior(np.array([1.2]), np.array([0.6]), np.array([8.0]))[0]


def test_neatm_ratio_falls_with_distance_and_phase():
    r = orbit.thermal_ratio(np.array([1.0, 2.0, 3.0]), np.radians(20.0), 1.0)
    assert r[0] > r[1] > r[2] > 0
    assert orbit.thermal_ratio(np.array([2.0]), np.radians(60.0), 1.0)[0] < r[1]


def test_thermal_colour_narrows_the_distance():
    # the main-belt case of the ranging test, with W3/W4 fluxes as NEATM predicts
    mjd = 55300.0 + np.r_[np.arange(7), 9 + np.arange(7)] * 0.066
    th = math.sqrt(orbit.GM) * (mjd - mjd[0])
    observer = np.stack([np.cos(th), np.sin(th), 0 * th], -1)
    a, e, inc = 2.7, 0.1, math.radians(12.0)
    r_p = a * (1 - e)
    v_p = math.sqrt(orbit.GM * (1 + e) / r_p)
    ang = math.radians(80.0)
    r_obj = r_p * np.array([math.cos(ang), math.sin(ang), 0.0])
    v_obj = v_p * np.array([-math.sin(ang) * math.cos(inc), math.cos(ang) * math.cos(inc), math.sin(inc)])
    rg = orbit.ranging(_synthetic(r_obj, v_obj, mjd, observer), n_rho=120, n_rhod=41)
    to_obs = observer.mean(0) - r_obj
    alpha = math.acos(-r_obj @ to_obs / (np.linalg.norm(r_obj) * np.linalg.norm(to_obs)))
    eta = 0.79 + 0.011 * math.degrees(alpha)
    f3 = 0.05
    f4 = f3 / (orbit.RED_SOURCE * orbit.thermal_ratio(np.array([r_p]), alpha, eta)[0])
    L = orbit.thermal_likelihood(rg, (f3, 0.002), (f4, 0.004))
    s0, s1 = orbit.summarize(rg), orbit.summarize(orbit.apply_likelihood(rg, L))
    w0 = s0["r_helio"]["p84"] - s0["r_helio"]["p16"]
    w1 = s1["r_helio"]["p84"] - s1["r_helio"]["p16"]
    assert w1 < 0.7 * w0
    assert s1["r_helio"]["p2.5"] < r_p < s1["r_helio"]["p97.5"]


def test_elements_orientation_round_trip():
    # an orbit with known node, perihelion argument and true anomaly, built in the ecliptic frame
    a, e, inc, node, peri, nu = 2.5, 0.2, math.radians(15), math.radians(40), math.radians(70), math.radians(100)
    p = a * (1 - e * e)
    r_pf = p / (1 + e * math.cos(nu)) * np.array([math.cos(nu), math.sin(nu), 0])
    v_pf = math.sqrt(orbit.GM / p) * np.array([-math.sin(nu), e + math.cos(nu), 0])
    def rot(ang, ax):
        c, s = math.cos(ang), math.sin(ang)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) if ax == "z" else np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    R = rot(node, "z") @ rot(inc, "x") @ rot(peri, "z")
    c, s = math.cos(orbit.EPS), math.sin(orbit.EPS)
    to_eq = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    el = orbit.elements((to_eq @ R @ r_pf)[None], (to_eq @ R @ v_pf)[None])
    for k, want in (("a", 2.5), ("e", 0.2), ("i", 15), ("node", 40), ("peri", 70), ("nu", 100)):
        assert abs(el[k][0] - want) < 1e-6, k
