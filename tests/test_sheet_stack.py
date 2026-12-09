"""The sheets' stack panels (``neodetect.review.stack_panels``): a mover too
faint for any one frame shows in the smoothed stack and in both
half-stacks; a bright artefact on one frame is clipped out."""
import numpy as np

from neodetect.review import stack_panels, stamp_sigma

H = 12


def _frames(n=10, amp=1.2, fwhm=2.4, seed=1):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-H:H + 1, -H:H + 1]
    s = fwhm / 2.3548
    src = amp * np.exp(-(xx ** 2 + yy ** 2) / (2 * s * s))  # peak 1.2 sigma per pixel: lost in one frame
    out = []
    for k in range(n):
        noise = rng.normal(0, 1, src.shape)
        out.append((k, noise + src + 5.0, noise + src))
    return out


def _peak_snr(panel):
    _, img, diff, si, sd = panel
    return diff[H, H] / sd


def test_a_faint_mover_shows_in_the_stack_and_both_halves():
    st = stack_panels(_frames(), 2.4)
    assert [p[0] for p in st] == ["stack of 10", "even 5", "odd 5"]
    assert _peak_snr(st[0]) > 4  # ~6.7 expected (sigma of the estimate ~1)
    assert _peak_snr(st[1]) > 2.5 and _peak_snr(st[2]) > 2.5
    assert all(f[2][H, H] < 4 for f in _frames())  # no single frame shows it


def test_an_artefact_on_one_frame_is_clipped():
    fr = _frames(amp=0.0)
    k, img, diff = fr[3]
    diff = diff.copy()
    diff[H - 1:H + 2, H - 1:H + 2] += 40.0  # a cosmic ray on the track
    fr[3] = (k, img, diff)
    st = stack_panels(fr, 2.4)
    assert _peak_snr(st[0]) < 3
    assert st[1][2][H, H] / st[1][4] < 3  # its half-stack too


def test_few_frames_no_half_stacks_and_noise_measured():
    st = stack_panels(_frames(n=3), 2.4)
    assert [p[0] for p in st] == ["stack of 3"]
    assert stack_panels([], 2.4) == []
    assert abs(stamp_sigma(np.random.default_rng(0).normal(0, 2.0, (25, 25))) - 2.0) < 0.3
