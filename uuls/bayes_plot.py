"""Plots of study 3 posteriors (uuls.bayes dicts), shared by the notebooks.

    fig, ax = plt.subplots()
    map2d(ax, post, regions)                  # density of a 2D posterior (log10 L on a log axis) with HPD contours
    marginal_plot(ax, marg, prior=marg0)      # density per unit coordinate of a 1D marginal, with its prior
    quantile_lines(ax, marg, levels)          # vertical lines at the upper quantiles

map2d leaves the cells with zero density (a likelihood of exactly 0) white.
All take plain dicts from `bayes.posterior`, `bayes.hpd`, `bayes.marginal`; nothing here computes a statistic.
"""
from __future__ import annotations

import numpy as np

HPD_STYLES = {0.5: ("w", "-"), 0.9: ("w", "--"), 0.95: ("w", ":")}


def _centres(post, k):
    return np.asarray(post["values"][k], float)


def map2d(ax, post: dict, regions: dict | None = None, quantity: str = "density", cmap: str = "viridis",
          colors: dict | None = None, label_levels: bool = True):
    """Colour map of post[quantity] (default the density per unit coordinate) over the first two axes (a 2D grid), the
    cell edges as pixel edges, log scale on log-spaced axes, and the HPD contours of `regions` (bayes.hpd output).
    Returns the QuadMesh."""
    if len(post["axes"]) != 2:
        raise ValueError("map2d needs a 2D posterior")
    ex, ey = post["edges"]
    ex, ey = np.clip(ex, *_support(post, 0)), np.clip(ey, *_support(post, 1))
    z = np.asarray(post[quantity], float)
    m = ax.pcolormesh(ex, ey, np.where(z > 0, z, np.nan).T, cmap=cmap, shading="flat")
    if regions:
        X, Y = np.meshgrid(_centres(post, 0), _centres(post, 1), indexing="ij")
        for lv, r in sorted(regions.items()):
            col, ls = (colors or HPD_STYLES).get(lv, ("w", "-"))
            cs = ax.contour(X, Y, r["mask"].astype(float), levels=[0.5], colors=[col], linestyles=[ls], linewidths=1.0)
            if label_levels and cs.allsegs[0]:
                cs.set_label(f"{lv:.0%} HPD")
    for k, setter in ((0, ax.set_xscale), (1, ax.set_yscale)):
        if post["spacing"][k] == "log":
            setter("log")
    ax.set_xlim(*_support(post, 0)); ax.set_ylim(*_support(post, 1))
    ax.set_xlabel(post["axes"][0]); ax.set_ylabel(post["axes"][1])
    return m


def degree_axis(ax, axis: str = "x", ticks=(2, 3, 5, 10, 20, 30)):
    """Plain tick labels (no 10^n and no overlapping minor labels) on a log-scaled angle axis."""
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    a = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xticks if axis == "x" else ax.set_yticks)(list(ticks))
    a.set_major_formatter(ScalarFormatter())
    a.set_minor_formatter(NullFormatter())


def hpd_handles(regions: dict, colors: dict | None = None) -> list:
    """Legend proxies for the contours drawn by map2d: one line per level, "50% HPD", ... -> list of Line2D."""
    from matplotlib.lines import Line2D

    return [Line2D([0], [0], color=(colors or HPD_STYLES).get(lv, ("w", "-"))[0], ls=(colors or HPD_STYLES).get(lv, ("w", "-"))[1],
                   label=f"{lv:.0%} HPD") for lv in sorted(regions)]


def _support(post, k):
    lo, hi = post["coord_edges"][k][[0, -1]]
    if post["coords"][post["axes"][k]] == "log":
        lo, hi = 10.0 ** lo, 10.0 ** hi
    return lo, hi


def marginal_plot(ax, marg: dict, prior: dict | None = None, **kw):
    """Step plot of a marginal's density per unit coordinate (per dex on a log axis) against the cell edges; `prior`: the
    same for bayes.marginal_prior, dashed. Returns the line."""
    e = np.asarray(marg["edges"], float)
    e = np.clip(e, *[10.0 ** v if marg["coord"] == "log" else v for v in marg["coord_edges"][[0, -1]]])
    line = ax.stairs(marg["density"], e, **kw)
    if prior is not None:
        ax.stairs(prior["density"], e, color=line.get_edgecolor(), ls="--", alpha=0.6)
    if marg["coord"] == "log":
        ax.set_xscale("log")
    ax.set_xlabel(marg["axis"]); ax.set_ylabel("density per dex" if marg["coord"] == "log" else "density")
    return line


def quantile_lines(ax, marg: dict, levels, **kw):
    """Vertical lines at the upper quantiles of a marginal at `levels` (floats)."""
    from . import bayes

    for lv in levels:
        ax.axvline(bayes.credible_upper(marg, lv), lw=0.8, **kw)
