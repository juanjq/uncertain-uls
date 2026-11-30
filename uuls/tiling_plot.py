"""Shared plots of the study-4 notebooks. They compute no statistic: arrays in, axes out.

    pixel_map(ax, cands, values, label=...)                 candidate pixels coloured by a value (probability, W, ratio)
    draw_tiles(ax, schedule_or_table, radius, number=True)  tile discs, numbered in time order, colour = slot
    zenith_plot(ax, schedule, zen)                          zenith at the start and end of each tile
Sky plots use right ascension (increasing to the left) and declination, with the discs drawn as ellipses of width 2 r / cos(dec).
"""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Ellipse


VIEW = None     # (ra_min, ra_max, dec_min, dec_max) applied by pixel_map when set: zoom on the tiled region (see `set_view`)


def set_view(ra, dec, pad=6.0):
    """Zoom later `pixel_map` calls on the box of the points (ra, dec) (e.g. the tiles) plus `pad` deg; `set_view(None, None)` resets."""
    global VIEW
    VIEW = None if ra is None else (float(np.min(ra)) - pad, float(np.max(ra)) + pad, float(np.min(dec)) - pad, float(np.max(dec)) + pad)


def pixel_map(ax, cands, values, label="", cmap="viridis", vmin=None, vmax=None, size=9.0, colorbar=True):
    """Candidate pixels (squares of the reduced nside) coloured by `values` (len(cands),). Returns the PathCollection."""
    sc = ax.scatter(cands.ra, cands.dec, c=values, s=size, marker="s", cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0)
    if colorbar:
        ax.figure.colorbar(sc, ax=ax, label=label, pad=0.01)
    ax.set_xlabel("RA [deg]")
    ax.set_ylabel("Dec [deg]")
    ax.invert_xaxis()
    if VIEW is not None:
        ax.set_xlim(VIEW[1], VIEW[0])
        ax.set_ylim(VIEW[2], VIEW[3])
        ax.set_aspect(1 / np.cos(np.deg2rad(0.5 * (VIEW[2] + VIEW[3]))))
    return sc


def draw_tiles(ax, ra, dec, radius, number=True, colors=None, lw=0.9, fontsize=7, revisit=None):
    """Discs of radius `radius` deg at (ra, dec) arrays, numbered 1..n in the given order. colors: one colour or a list.
    revisit: bool array, drawn dashed."""
    ra, dec = np.asarray(ra), np.asarray(dec)
    for i, (a, d) in enumerate(zip(ra, dec)):
        col = colors[i] if isinstance(colors, (list, np.ndarray)) else (colors or "w")
        ls = "--" if revisit is not None and revisit[i] else "-"
        ax.add_patch(Ellipse((a, d), 2 * radius / max(np.cos(np.deg2rad(d)), 0.2), 2 * radius, fill=False, ec=col, lw=lw, ls=ls))
        if number:
            ax.text(a, d, str(i + 1), color=col, ha="center", va="center", fontsize=fontsize)


def zenith_plot(ax, schedule, zen, max_zenith=None, label=None):
    """Zenith angle at the start (dots) and end (bars) of each tile against its slot index."""
    j = schedule.slot
    zs = zen["start"][schedule.cand, j]
    ze = zen["end"][schedule.cand, j]
    ax.vlines(j, zs, ze, color="0.6", lw=2)
    ax.plot(j, zs, "o", ms=3.5, label=label)
    if max_zenith is not None:
        ax.axhline(max_zenith, color="0.3", ls=":", lw=0.8)
    ax.set_xlabel("slot")
    ax.set_ylabel("zenith [deg]")
