"""Cutouts from S3 (``neowise.download``): a whole frame cut to the box of
IBE's mask cutout gives IBE's file byte for byte, and a failure on S3
falls back to IBE."""
import gzip
import io

import numpy as np
from astropy.io import fits

from neowise import download as D
from neowise.query import FrameInfo


def _frame(kind="int", n=40):
    h = fits.Header()
    h["SIMPLE"], h["BITPIX"], h["NAXIS"], h["NAXIS1"], h["NAXIS2"] = True, -32 if kind != "msk" else 32, 2, n, n
    h["EXTEND"] = True
    h["COMMENT"] = "kept as it is"
    h["CRPIX1"] = (20.5, "Reference X pixel")
    h["CRPIX2"] = (20.5, "Reference Y pixel")
    data = (np.arange(n * n).reshape(n, n) * 0.5).astype(">f4" if kind != "msk" else ">i4")
    return h, data


def _bytes(h, data):
    raw = data.tobytes()
    return h.tostring().encode() + raw + b"\0" * (-len(raw) % 2880)


def _ibe_cut(h, data, ix, iy, nx, ny):
    """IBE's cutout as it writes it: CRPIX shifted in its number format."""
    c = h.copy()
    c["NAXIS1"], c["NAXIS2"] = nx, ny
    c["CRPIX1"], c["CRPIX2"] = h["CRPIX1"] - ix, h["CRPIX2"] - iy
    text = c.tostring()
    for k in ("CRPIX1", "CRPIX2"):
        i = text.index(f"{k:8}")
        text = text[:i] + f"{k:8}= {c[k]:.15E} / {c.comments[k]}".ljust(80) + text[i + 80:]
    raw = data[iy:iy + ny, ix:ix + nx].tobytes()
    return text.encode() + raw + b"\0" * (-len(raw) % 2880)


def test_a_whole_frame_cut_like_ibe_is_ibe_byte_for_byte():
    h, data = _frame()
    ref = fits.open(io.BytesIO(_ibe_cut(h, data, 7, 0, 25, 13)))[0].header  # clipped at the bottom edge
    out = gzip.decompress(D.cut_like(gzip.compress(_bytes(h, data)), ref))
    assert out == _ibe_cut(h, data, 7, 0, 25, 13)


def test_the_s3_address():
    f = FrameInfo("allsky", "05477b", "7b", 143, 3, 0, 0, 0, 0, 0, 0, 0)
    assert D.s3_url(f, "unc") == (D.S3 + "/wise/allsky/images/4band_p1bm_frm/7b/05477b/143/05477b143-w3-unc-1b.fits.gz")
    assert D.s3_url(FrameInfo("neowiser", "05477b", "7b", 143, 1, 0, 0, 0, 0, 0, 0, 0), "int") is None


def test_a_visit_from_s3_and_the_fallback(tmp_path, monkeypatch):
    frames = {k: _frame(k) for k in D.KINDS}
    asked = []

    def get(url):
        asked.append(url)
        kind = next(k for k in D.KINDS if f"-{k}-" in url)
        h, data = frames[kind]
        if url.startswith(D.S3):
            if kind == "unc":
                raise RuntimeError("GET failed: HTTP Error 503")
            return _bytes(h, data)
        assert "center=" in url  # IBE: a cutout
        return gzip.compress(_ibe_cut(h, data, 3, 4, 30, 30))

    monkeypatch.setattr(D, "http_get", get)
    f = FrameInfo("allsky", "05477b", "7b", 143, 3, 0, 0, 0, 0, 0, 0, 0)
    D.download_visit([f], tmp_path, center=(10.0, 0.0), size_deg=0.6, source="s3")
    ibe = [u for u in asked if not u.startswith(D.S3)]
    assert sorted(u.split("-")[2] for u in ibe) == ["msk", "unc"]  # the mask, and the unc S3 failed on
    for k in D.KINDS:
        got = gzip.decompress((tmp_path / f"05477b143-w3-{k}-1b.fits.gz").read_bytes())
        assert got == _ibe_cut(*frames[k], 3, 4, 30, 30)
    assert (tmp_path / "visit.json").exists()
