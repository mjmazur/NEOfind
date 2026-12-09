from neowise import plots as P

LOG = """2026-10-28T17:56:06 campaign started
2026-11-01T10:00:00 /x/a: fetched in 100 s; IRSA so far: 10 requests, 2 refused (20%), 1.0 at once allowed, 1 in flight
2026-11-01T10:05:00 /x/b: fetched in 300 s; IRSA so far: 30 requests, 3 refused (10%), 1.0 at once allowed, 1 in flight
2026-11-02T09:00:00 campaign restarted
2026-11-02T10:00:00 /x/c: fetched in 200 s; IRSA so far: 5 requests, 1 refused (20%), 1.0 at once allowed, 1 in flight
"""


def test_fetch_log_adds_up_irsa_counters_across_restarts(tmp_path):
    (tmp_path / "campaign.log").write_text(LOG)
    f = P._fetch_log(tmp_path)
    assert (f["fetched"], f["median_fetch_s"], f["irsa_requests"], f["irsa_refused"]) == (3, 200.0, 35, 4)
    assert f["log_start"] == "2026-10-28" and abs(f["fetch_h"] - 600 / 3600) < 1e-9
    assert P._fetch_log(tmp_path / "none") == {}


def test_compute_text_names_the_totals():
    c = {"visits": 100, "frames": 1600, "days": 30.2, "active_h": 500.0, "jobs": 2, "worker_h": 640.0,
         "median_visit_s": 180.0, "per_frame_s": 12.0, "detector_h": 300.0,
         "stages": [{"key": "stack_s", "label": "shift-and-stack (GPU)", "h": 80.0},
                    {"key": "null_s", "label": "null calibration (scrambled copy), loading", "h": 140.0}],
         "fetch": {"fetched": 100, "median_fetch_s": 240.0, "irsa_requests": 1000, "irsa_refused": 180},
         "hardware": {"cpu": "Some CPU", "threads": 32, "gpu": "Some GPU"},
         "human_verdicts": 50, "reviewers": 1, "review_h": 2.0, "auto_confirmed": 7}
    t = P.compute_text(c)
    for s in ("100 visits", "30 days", "640 worker-hours", "3.0 min per visit", "took 300 h: 160 h for the search, and 140 h for its null calibration",
              "shift-and-stack on the GPU was 50% of the search",
              "18% refused", "Some CPU (32 threads), Some GPU", "50 verdicts by 1 reviewer ", "7 strong catalogued"):
        assert s in t, s


def test_detect_seconds_recorded_or_from_the_log_timestamps(tmp_path):
    import os
    st = {"timing": {"register_s": 10.0, "stack_s": 50.0}}
    assert P._detect_seconds(tmp_path, dict(st, detect_s=150.0), None) == 150.0  # recorded
    log = tmp_path / "detect.log"
    log.write_text("x")
    os.utime(log, (1000.0, 1000.0))
    assert P._detect_seconds(tmp_path, st, 860.0) == 140.0  # began 860, log last written 1000
    assert P._detect_seconds(tmp_path, st, 990.0) is None  # shorter than its own stages: rerun by hand
    assert P._detect_seconds(tmp_path / "gone", st, 860.0) is None
