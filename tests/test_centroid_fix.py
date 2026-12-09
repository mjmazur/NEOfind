import math

import numpy as np

from neodetect.io import WISE_W3_CENTROID_OFFSET_PX
from neowise import plots as P

PX = 2.75 / 3600.0  # deg


def _sky(x, y, rot):
    """A frame turned by ``rot`` deg: +y toward PA ``rot``, +x toward PA rot + 90 (east of north)."""
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    e, n = (x * c + y * s) * PX, (-x * s + y * c) * PX  # east, north
    return 10.0 + e / math.cos(math.radians(20.0)), 20.0 + n


def test_centroid_offset_is_subtracted_in_each_frames_detector_coordinates():
    for rot in (345.0, 165.0):  # the two scan directions: the same pixel offset, opposite on the sky
        known = []
        for j, (x, y) in enumerate([(10, 10), (200, 30), (40, 500), (230, 520), (120, 260)]):
            ra, dec = _sky(x, y, rot)
            known.append({"id": str(j), "frames": [{"x": x, "y": y, "ra_deg": ra, "dec_deg": dec, "in_frame": True}]})
        dx, dy = WISE_W3_CENTROID_OFFSET_PX
        ra, dec = _sky(120 + dx, 260 + dy, rot)  # found without the correction: off by the offset
        doc = {"frames": [{"path": "x/01234a101-w3-int-1b.fits.gz"}], "stats": {"centroid_offset_px": [[0.0, 0.0]]},
               "detections": [{"detected": True, "known_id": "4", "frames": [{"ra_deg": ra, "dec_deg": dec, "used": True}]}]}
        fix = P._centroid_fix(doc, known)
        raw = np.array([(ra - known[4]["frames"][0]["ra_deg"]) * math.cos(math.radians(dec)),
                        dec - known[4]["frames"][0]["dec_deg"]]) * 3600.0
        assert np.hypot(*raw) > 0.3 and np.allclose(raw - fix[0], 0.0, atol=0.01)
        doc["stats"]["centroid_offset_px"] = [list(WISE_W3_CENTROID_OFFSET_PX)]  # found with it: nothing to do
        assert P._centroid_fix(doc, known) is None
