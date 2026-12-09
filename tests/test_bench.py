"""The node benchmark's bookkeeping (scripts/bench_node.py); the searches themselves are not run here."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("bench_node", ROOT / "scripts" / "bench_node.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)


def test_layouts_fill_the_cores():
    for cores in (8, 24, 32, 48):
        lay = B._layouts(cores)
        assert lay[0] == (1, cores)
        assert len(set(lay)) == len(lay)
        assert all(j * t <= cores and j * t > cores - t for j, t in lay)


def test_thread_steps_end_at_all_cores():
    assert B._thread_steps(24) == [1, 2, 4, 8, 16, 24]
    assert B._thread_steps(16) == [1, 2, 4, 8, 16]


def test_match_counts_detected_only_within_2_arcsec():
    a = [[10.0, 5.0, 0.2, 9.0, True], [10.1, 5.0, 0.2, 9.0, True], [11.0, 5.0, 0.2, 4.0, False]]
    b = [[10.0 + 1 / 3600, 5.0, 0.2, 9.1, True], [10.1 + 5 / 3600, 5.0, 0.2, 9.0, True]]
    assert B._match(a, b) == (2, 2, 1)


def _result(host, vph, dets, cpu="Test CPU"):
    run = {"visit": "v1", "threads": 4, "wall_s": 100.0, "rc": 0, "detections": dets}
    return {"machine": {"host": host, "cpu": cpu}, "cores_used": 4, "backend": "numba",
            "warmup": run, "scaling": [dict(run, threads=1, wall_s=300.0), run],
            "throughput": [{"jobs": 1, "threads": 4, "visits_per_hour": vph, "runs": [run]}],
            "best": {"jobs": 1, "threads": 4, "visits_per_hour": vph}}


def test_compare_sums_nodes_and_flags_different_results(tmp_path, capsys):
    same = [[10.0, 5.0, 0.2, 9.0, True]]
    files = []
    for host, vph, dets in (("n1", 3.0, same), ("n2", 4.5, same), ("n3", 2.0, [])):
        f = tmp_path / f"{host}.json"
        f.write_text(json.dumps(_result(host, vph, dets)))
        files.append(str(f))
    B.main(["compare", *files, "--campaign-rate", "21.8"])
    out = capsys.readouterr().out
    assert "9.5 visits/hour" in out
    assert "3.0x/4" in out  # 300 s on 1 thread, 100 s on 4
    assert "n2: 1 visits compared, identical" in out
    assert "n3: 1 visits compared, DIFFERENT" in out
