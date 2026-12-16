"""Download WISE L1b frame triplets (``int``, ``unc``, ``msk``) -- whole
frames or square cutouts around a position -- into a visit directory that
``neodetect`` reads directly.

Files keep their IRSA names (``<scan><frame>-w1-int-1b.fits``,
``-unc-1b.fits.gz``, ``-msk-1b.fits.gz``) so the loader pairs them. Cutouts
keep the full header with CRPIX shifted, so the SIP WCS stays exact.
Existing non-empty files are not downloaded again.

Cutouts from S3 (``source="s3"``, the All-Sky frames only): IRSA's
image server (IBE) cuts each request on its side and limits how many
requests run at once, so a visit's files take minutes. The same frames
are public on AWS S3 (``S3``; no account, no charge), whole. A frame's
mask cutout still comes from IBE (small, and its header gives IBE's
exact box: we could not reproduce IBE's rounding to the pixel), then
the image and uncertainty frames come whole from S3 and are cut to that
box: the same pixels and header as IBE's cutouts (``cut_like``). Any
S3 failure falls back to IBE for that file.
"""

import gzip
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np

from .query import TABLES, FrameInfo, http_get

KINDS = ("int", "unc", "msk")
S3 = "https://nasa-irsa-wise.s3.us-west-2.amazonaws.com"
S3_PREFIX = {"allsky": "wise/allsky/images/4band_p1bm_frm"}  # the tables on S3 (checked against IBE)


def s3_url(f: FrameInfo, kind: str) -> Optional[str]:
    """The whole frame's file on S3, or None for a table not there."""
    if f.table not in S3_PREFIX:
        return None
    return f.url(kind).replace(f"/ibe/data/{TABLES[f.table]}/", "/").replace(
        "https://irsa.ipac.caltech.edu", f"{S3}/{S3_PREFIX[f.table]}")


def _fits(data: bytes):
    from astropy.io import fits
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    return fits.open(io.BytesIO(data), lazy_load_hdus=False)[0]


def cut_like(full: bytes, ref_header) -> bytes:
    """``full`` (a whole frame's FITS, maybe gzipped) cut to the box of an
    IBE cutout of the same frame (``ref_header``, e.g. its mask): IBE's
    cutout keeps the frame's header with NAXIS and CRPIX changed, so the
    box is where CRPIX moved to. Gzipped FITS, as IBE sends."""
    h = _fits(full)
    ix = h.header["CRPIX1"] - ref_header["CRPIX1"]
    iy = h.header["CRPIX2"] - ref_header["CRPIX2"]
    nx, ny = ref_header["NAXIS1"], ref_header["NAXIS2"]
    if ix != int(ix) or iy != int(iy) or ix < 0 or iy < 0 or ix + nx > h.header["NAXIS1"] or iy + ny > h.header["NAXIS2"]:
        raise ValueError(f"the cutout's box ({ix}, {iy}, {nx}x{ny}) is not inside the frame")
    ix, iy = int(ix), int(iy)
    hdr = h.header.copy()  # every card kept, as IBE does (astropy's writer would drop EXTEND and comments)
    hdr["NAXIS1"], hdr["NAXIS2"] = nx, ny
    hdr["CRPIX1"], hdr["CRPIX2"] = ref_header["CRPIX1"], ref_header["CRPIX2"]
    data = np.ascontiguousarray(h.data[iy:iy + ny, ix:ix + nx]).astype(h.data.dtype.newbyteorder(">"), copy=False)
    raw = data.tobytes()
    raw += b"\0" * (-len(raw) % 2880)
    text = hdr.tostring()
    for k in ("CRPIX1", "CRPIX2"):  # as IBE writes them, so the files are byte for byte IBE's
        i = next(j for j in range(0, len(text), 80) if text[j:j + 8] == f"{k:8}")
        card = f"{k:8}= {float(hdr[k]):.15E} / {hdr.comments[k]}"
        text = text[:i] + card[:80].ljust(80) + text[i + 80:]
    return gzip.compress(text.encode("ascii") + raw, compresslevel=1)


def _write(dest: Path, data: bytes) -> Path:
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return dest


def _have(dest: Path) -> Optional[Path]:
    base = dest.name[:-3] if dest.name.endswith(".gz") else dest.name
    for cand in (dest.with_name(base), dest.with_name(base + ".gz")):
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    return None


def fetch_frame_s3(f: FrameInfo, out: Path, center, size_deg: float, log=None) -> List[Path]:
    """One frame's triplet: the mask cutout from IBE, the image and
    uncertainty from S3 cut to the mask's box (IBE for any that fails)."""
    from astropy.io import fits
    log = log or (lambda *a: None)
    urls = dict(frame_urls(f, center, size_deg))
    msk = fetch_file(urls["msk"], out / f.filename("msk"))
    ref = None
    done = [msk]
    for kind in ("int", "unc"):
        dest = out / f.filename(kind)
        have = _have(dest)
        if have:
            done.append(have)
            continue
        try:
            if ref is None:
                ref = _fits(msk.read_bytes()).header
            data = cut_like(http_get(s3_url(f, kind)), ref)
            done.append(_write(dest.with_name(dest.name if dest.name.endswith(".gz") else dest.name + ".gz"), data))
        except Exception as e:  # not on S3, or a bad file: IBE's cutout
            log(f"  {f.filename(kind)}: S3 failed ({e}); IBE instead")
            done.append(fetch_file(urls[kind], dest))
    return done


def fetch_file(url: str, dest: Path) -> Path:
    """Download to ``dest`` (a ``.fits`` name); the saved name gets ``.gz``
    when the server sends gzip (IRSA does for cutouts and unc/msk files)."""
    base = dest.name[:-3] if dest.name.endswith(".gz") else dest.name
    for cand in (dest.with_name(base), dest.with_name(base + ".gz")):
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    data = http_get(url)
    if data[:2] == b"\x1f\x8b":
        dest = dest.with_name(base + ".gz")
    elif data.startswith(b"SIMPLE"):
        dest = dest.with_name(base)
    else:
        raise RuntimeError(f"{url}: expected FITS or gzip data, got {data[:80]!r}")
    return _write(dest, data)


def frame_urls(f: FrameInfo, center=None, size_deg: Optional[float] = None):
    """(kind, url) for one frame; a cutout when ``center``/``size_deg`` given."""
    q = f"?center={center[0]:.6f},{center[1]:.6f}&size={size_deg}deg" if size_deg else ""
    return [(k, f.url(k) + q) for k in KINDS]


def download_visit(frames: List[FrameInfo], out_dir, center=None, size_deg: Optional[float] = None,
                   workers: int = 4, log=None, source: str = "ibe") -> Path:
    """Fetch every frame's triplet into ``out_dir`` and write ``visit.json``;
    ``source="s3"``: cutouts of the frames on S3 cut to IBE's box
    (``fetch_frame_s3``), for whole frames or tables not on S3 IBE alone."""
    log = log or (lambda *a: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s3 = [f for f in frames if source == "s3" and size_deg and s3_url(f, "int")]
    jobs = [(url, out / f.filename(k)) for f in frames if f not in s3 for k, url in frame_urls(f, center, size_deg)]
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch_file, *j) for j in jobs]
        futs += [ex.submit(fetch_frame_s3, f, out, center, size_deg, log) for f in s3]
        for fu in futs:
            fu.result()
    log(f"  {len(frames)} frames ({len(s3)} from S3)")
    meta = {"center": list(center) if center else None, "size_deg": size_deg,
            "frames": [f.to_dict() for f in frames]}
    (out / "visit.json").write_text(json.dumps(meta, indent=1))
    return out
