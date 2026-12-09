"""Heatmaps for crowded plots (``plots``, ``skymap``): more than ``HEAT_MIN``
points of one kind (the confirmed catalogued detections, or a background
of catalogued asteroids) are drawn as their density, counts per cell on a
log scale (viridis: purple few, yellow many; a background in grey, light to
dark), instead of thousands of overlapping
dots. The detections not catalogued and the likely ones stay points, drawn
on top. The review page does the same in the browser (``reviewer``,
``heatCells``)."""

import numpy as np

HEAT_MIN = 500
GREY = "#a9a79c"


def _mix(c: str, other: str, t: float) -> str:
    a = np.array([int(c[k:k + 2], 16) for k in (1, 3, 5)], float)
    b = np.array([int(other[k:k + 2], 16) for k in (1, 3, 5)], float)
    return "#" + "".join(f"{int(round(v)):02x}" for v in a + (b - a) * t)


VIRIDIS = "viridis"


def cmap(color: str):
    """``VIRIDIS``, or one hue, light to dark: ``color`` mixed with white, then itself, then darker."""
    from matplotlib.colors import LinearSegmentedColormap
    if color == VIRIDIS:
        import matplotlib
        return matplotlib.colormaps["viridis"]
    return LinearSegmentedColormap.from_list("heat", [_mix(color, "#ffffff", 0.85), color, _mix(color, "#000000", 0.4)])


def crowded(n: int) -> bool:
    return n > HEAT_MIN


def heat(ax, x, y, color: str, xedges, yedges, zorder: int = 1, label: str = None):
    """Counts of (x, y) per cell drawn on ``ax`` (empty cells left out);
    with ``label``, a legend entry: a square of ``color`` saying it is shaded
    by number. Returns the largest count."""
    from matplotlib.colors import LogNorm
    H, xe, ye = np.histogram2d(np.asarray(x, float), np.asarray(y, float), bins=[xedges, yedges])
    top = int(H.max()) if H.size else 0
    if top:
        ax.pcolormesh(xe, ye, np.ma.masked_less(H.T, 1), cmap=cmap(color), norm=LogNorm(1, max(top, 2)),
                      shading="flat", zorder=zorder, rasterized=True)
    if label:
        swatch = cmap(color)(0.6) if color == VIRIDIS else color
        scale = "purple few, yellow many" if color == VIRIDIS else "darker: more"
        ax.scatter([], [], marker="s", s=40, color=swatch, label=f"{label}: number per cell, 1-{top} ({scale})")
    return top


def halo(width: float = 2.6):
    """Path effects that outline a ring in white, to stand out on a heatmap."""
    import matplotlib.patheffects as pe
    return [pe.Stroke(linewidth=width, foreground="white"), pe.Normal()]
