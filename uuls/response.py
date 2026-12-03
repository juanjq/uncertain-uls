"""Fast detection response: P(Lambda > Lambda*) for a point source without Monte Carlo.

    resp = build(fields, lambda_obs=obs["lambda"], lambda_bkg=lam_bkg)    # cached ("response")
    s = expected_counts(resp, coord, spectra)       # Signal: correlated signal counts around the source
    p = p_det(resp, s)                              # (n,) P(Lambda > Lambda*)
    curve = detection_curve(resp, injector, phi0)   # mean over injected positions, method "fast" or "full"

Why it works. Lambda is built from the energy-summed counts of each bin correlated over a top-hat
of radius r_c (`lambda_stat`). The correlated count of bin b is a sum of independent Poisson
pixels, so it is exactly Poisson with mean mu_b + s_b, where mu_b is the correlated background and
s_b the correlated expected signal. For bin b alone

    TS_b + 2 ln p_b > Lambda*   <=>   n_b >= k_b ,   k_b = min{n : TS(n, mu_b) > Lambda* - 2 ln p_b},
    P_b(s_b) = P(Poisson(mu_b + s_b) >= k_b) = gammainc(k_b, mu_b + s_b) .

A point source changes the mean of the bins of a small patch around it (PSF, the top-hat and the
bilinear split of a point source over 4 pixels, as gammapy). The rest of the ROI is unchanged, and
its counts are independent of the patch. So

    P_det = 1 - (1 - P_rest) * prod_fields (1 - P_patch,f(s)),
    1 - P_rest = (1 - P_bkg) / prod_patch (1 - P_b(0))^alpha ,

with P_bkg the background-only fraction above Lambda* (from the background realisations, the same
ones that set Lambda*), and the patch term from the per-bin tails. Neighbouring bins share pixels,
so their tails are positively correlated. `max_rule` sets how the per-bin tails are combined:
    "indep": 1 - P_patch = prod_b (1 - P_b)              (upper bound for positive correlation)
    "peak":  P_patch = max_b P_b                          (lower bound)
    "alpha": 1 - P_patch = prod_b (1 - P_b)^alpha, alpha in (0, 1] an effective number of
             independent looks per bin. Default ALPHA_SIGNAL = 0.5, the maximum-likelihood
             value on full-MC realisations with a source (`calibrate`: 0.48 on sim_wobble, 0.54
             on sim_tiling). alpha_bkg = ln(1 - P_bkg) / sum_ROI ln(1 - P_b(0)) (0.87, 0.93) is
             kept as a diagnostic only: background exceedances are isolated upward fluctuations,
             while a source raises the mean of all patch bins together, so the patch tails are
             more strongly coupled than the background ones.
At s = 0 every rule except "peak" gives P_det = P_bkg exactly. The method systematic of a fast limit is
its spread over ALPHA_RANGE (the calibrated values), not the peak / indep bounds; `alpha_for` returns
the calibrated alpha of a dataset when a full-MC sample exists and ALPHA_SIGNAL otherwise.

Expected signal (`expected_counts`), linear in the spectrum: for a source at pixel coordinates
(x, y) the flux is split over the 4 surrounding pixel centres c with gammapy's bilinear weights
w_c, and

    s_b = sum_c w_c sum_runs sum_Et F_run(Et) W_run(c, Et) K_corr(b - c, Et; node(c)),
    W_run(c, Et) = exposure_run(c, Et) * dEt * sum_Er edisp(Et -> Er; node(c)) * safe(Er, c),

where K_corr is the PSF kernel (pixel-integrated, normalised to 1 within the PSF map's radius)
correlated with the top-hat, and node(c) the nearest node of the IRF maps (0.2 deg grid).
F_run is the bin-averaged dN/dE on the true-energy bins of the exposure (`pwl_spectra`,
`tabulated_spectra`), so F * dEt is gammapy's integral over the bin.

Approximations (each checked in studies/0_tools/07_response.ipynb):
  - PSF and edisp at the nearest IRF node with a non-zero map (gammapy interpolates and
    renormalises) and the stacked ones for every run (the full MC with a
    single spectrum uses the stacked dataset, so only time-resolved RunSpectra differ);
  - exposure taken at the source pixels instead of the destination pixel (gammapy multiplies the
    PSF-spread flux by the exposure of the destination pixel; exposure gradients are small on the
    scale of the PSF);
  - safe mask taken at the source pixel (uniform in the simulated cases);
  - signal outside a (2h + 2)^2 patch is dropped (h = patch_half, bins whose s_b is tiny);
  - the patch and the rest of the ROI are independent (exact up to the patch boundary), and the
    max over correlated patch bins follows `max_rule`.

Several fields (`uuls.fields`): fields hold disjoint runs, so each field contributes its own patch
factor and the source enters every field whose geometry contains it (`realisations.field_contains`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from scipy.special import gammainc

from . import cache, lambda_stat, realisations, ulfit

VERSION = 3
K_NEVER = 2 ** 30            # threshold of a bin outside the ROI: never exceeded
MAX_RULES = ("indep", "peak", "alpha")
ALPHA_SIGNAL = 0.5           # default alpha: fit to full MC, 0.48 (sim_wobble) and 0.54 (sim_tiling)
ALPHA_RANGE = (0.44, 0.54)   # spread of the calibrated values (wobble 0.44 and 0.48 on two independent
                             # samples, tiling 0.54 on both): the method systematic of a fast limit
METHODS = ("fast", "full")


# --- thresholds and Poisson tails --------------------------------------------------------

def count_thresholds(mu, log_prob, roi, target) -> np.ndarray:
    """k_b = smallest integer n with signed TS(n, mu_b) + 2 ln p_b > target; K_NEVER outside `roi`.

    mu, log_prob, roi: (ny, nx). Signed TS is increasing in n, so a vectorised bisection on
    [0, n_hi] finds it. -> (ny, nx) int64."""
    mu = np.asarray(mu, float)
    need = float(target) - np.asarray(log_prob, float)
    lo = np.zeros(mu.shape, np.int64)
    hi = np.ceil(mu + 60.0 * np.sqrt(mu + 1.0) + 200.0 + 2.0 * np.maximum(need, 0)).astype(np.int64)

    def above(n):
        return lambda_stat.signed_ts(n.astype(float), mu) > need

    ok = above(lo)                      # n = 0 already passes (target far below 2 ln p_b)
    lo_, hi_ = lo.copy(), hi.copy()
    while np.any(hi_ - lo_ > 1):
        mid = (lo_ + hi_) // 2
        a = above(mid)
        hi_ = np.where(a, mid, hi_)
        lo_ = np.where(a, lo_, mid)
    k = np.where(ok, 0, hi_)
    return np.where(np.asarray(roi, bool), k, K_NEVER).astype(np.int64)


def tail(k, mean) -> np.ndarray:
    """P(Poisson(mean) >= k), broadcasting; 1 for k <= 0, 0 for k >= K_NEVER."""
    k = np.asarray(k)
    mean = np.maximum(np.asarray(mean, float), 1e-300)
    with np.errstate(invalid="ignore"):
        p = gammainc(np.maximum(k, 1).astype(float), mean)
    p = np.where(k <= 0, 1.0, p)
    return np.where(k >= K_NEVER, 0.0, p)


# --- IRF kernels ---------------------------------------------------------------------------

def _irf_node_index(irf_geom, image_geom, valid=None):
    """Nearest IRF-map node (iy, ix) of every pixel of `image_geom`; with `valid` ((ny_irf, nx_irf)
    bool) the nearest valid node (an IRF map is zero at nodes outside the field of view, while
    gammapy interpolates and renormalises there). -> two (ny, nx) int arrays."""
    from scipy.ndimage import distance_transform_edt

    coords = image_geom.get_coord(mode="center").skycoord
    ix, iy = irf_geom.to_image().coord_to_idx(coords, clip=True)
    iy, ix = np.asarray(iy, int), np.asarray(ix, int)
    if valid is not None and np.any(valid) and not np.all(valid):
        _, (jy, jx) = distance_transform_edt(~np.asarray(valid, bool), return_indices=True)
        iy, ix = jy[iy, ix], jx[iy, ix]
    return iy, ix


def psf_pixel_matrix(rad_deg, binsz, half, oversample=7) -> np.ndarray:
    """Linear map from a radial PSF profile (sr^-1 at `rad_deg`) to pixel-integrated
    probabilities of a (2 half + 1)^2 window centred on the source pixel.
    -> (n_rad, (2 half + 1)^2), rows: profile node, columns: pixel (row-major)."""
    n = 2 * half + 1
    sub = (np.arange(oversample) + 0.5) / oversample - 0.5
    off = np.arange(-half, half + 1)
    yy = (off[:, None, None, None] + sub[None, None, :, None]) * binsz
    xx = (off[None, :, None, None] + sub[None, None, None, :]) * binsz
    r = np.sqrt(yy ** 2 + xx ** 2).reshape(n * n, -1)           # (pixels, sub-pixels)
    d_omega = np.deg2rad(binsz / oversample) ** 2
    rad = np.asarray(rad_deg, float)
    m = np.zeros((rad.size, n * n))
    j = np.clip(np.searchsorted(rad, r) - 1, 0, rad.size - 2)
    f = np.clip((r - rad[j]) / (rad[j + 1] - rad[j]), 0.0, 1.0)
    inside = r <= rad[-1]
    for p in range(n * n):
        sel = inside[p]
        np.add.at(m[:, p], j[p, sel], (1 - f[p, sel]) * d_omega)
        np.add.at(m[:, p], j[p, sel] + 1, f[p, sel] * d_omega)
    return m


def correlated_kernels(psf_profiles, rad_deg, binsz, tophat, half) -> np.ndarray:
    """PSF kernels correlated with the top-hat, truncated to (2 half + 1)^2.

    psf_profiles: (n_nodes, n_Et, n_rad) in sr^-1. Each kernel is normalised to 1 over the PSF
    map's radial range (as gammapy's PSFKernel), then summed over the top-hat around each bin.
    -> (n_nodes, n_Et, 2 half + 1, 2 half + 1) float32: correlated containment of bin offset
    (dy, dx) = index - half for a source at the centre of a pixel."""
    big = int(np.ceil(rad_deg[-1] / binsz)) + 1
    m = psf_pixel_matrix(rad_deg, binsz, big)
    n_nodes, n_e, _ = psf_profiles.shape
    nb = 2 * big + 1
    ker = (psf_profiles.reshape(-1, psf_profiles.shape[-1]) @ m).reshape(n_nodes, n_e, nb, nb)
    norm = ker.sum(axis=(2, 3), keepdims=True)
    ker = np.divide(ker, norm, out=np.zeros_like(ker), where=norm > 0)
    t = np.asarray(tophat) > 0
    r = t.shape[0] // 2
    out = np.zeros((n_nodes, n_e, 2 * half + 1, 2 * half + 1))
    for dy, dx in zip(*np.nonzero(t)):
        dy, dx = dy - r, dx - r
        # bin b = c + o collects pixels c + o + d for d in the top-hat
        out += ker[:, :, big - half + dy: big + half + 1 + dy, big - half + dx: big + half + 1 + dx]
    return out.astype(np.float32)


# --- the response ----------------------------------------------------------------------------

@dataclass(eq=False)
class FieldResponse:
    """The response of one field (one reduced dataset on its own geometry).

    geom: 2D WcsGeom. obs_ids: runs of the field. weight: (n_runs, n_Et, ny, nx) cm2 s TeV,
    exposure x dEt x fraction of edisp into the safe reco bins. node: (ny, nx) index into kernels.
    kernels: (n_nodes, n_Et, P, P) correlated PSF containment, P = 2 half + 3. mu, log_prob, roi,
    k, p0: (ny, nx) correlated background, 2 ln p, ROI, count threshold, P_b(0)."""
    name: str
    geom: object
    obs_ids: list
    weight: np.ndarray
    node: np.ndarray
    kernels: np.ndarray
    mu: np.ndarray
    log_prob: np.ndarray
    roi: np.ndarray
    k: np.ndarray
    p0: np.ndarray

    @property
    def half(self) -> int:
        """Patch half-width h: patches are (2h + 2)^2, kernels (2h + 3)^2."""
        return self.kernels.shape[-1] // 2 - 1

    def log_q0(self) -> float:
        """sum over the ROI of ln(1 - P_b(0))."""
        return float(np.sum(np.log1p(-np.clip(self.p0[self.roi], 0, 1 - 1e-16))))


@dataclass(eq=False)
class Response:
    """Fast detection response of a dataset (one or several fields).

    fields: list[FieldResponse]. energy_true_edges: (n_Et + 1,) TeV (common). obs_ids: every run,
    the row order of the `spectra` argument of expected_counts. target, p_bkg, n_bkg: Lambda*,
    background fraction above it and the background sample size. alpha_bkg: effective looks per
    bin from the background. max_rule, alpha: the default combination rule (see module doc)."""
    fields: list
    energy_true_edges: np.ndarray
    obs_ids: list
    target: float
    lambda_obs: float
    p_bkg: float
    n_bkg: int
    alpha_bkg: float
    max_rule: str = "alpha"
    alpha: float = 1.0
    settings: dict = field(default_factory=dict)

    @property
    def n_runs(self) -> int:
        return len(self.obs_ids)

    @property
    def energy_true_center(self) -> np.ndarray:
        e = self.energy_true_edges
        return np.sqrt(e[1:] * e[:-1])

    def expected_counts(self, position, spectra):
        return expected_counts(self, position, spectra)

    def p_det(self, signal, max_rule=None, alpha=None):
        return p_det(self, signal, max_rule, alpha)


def _as_fields(reduced_or_fields, gwmaps):
    """[(name, reduced, gwmap)] from a list of fields, or from reduced + gwmap (or lists of both)."""
    if gwmaps is None:
        items = list(reduced_or_fields) if isinstance(reduced_or_fields, (list, tuple)) else [reduced_or_fields]
        return [(getattr(f, "name", f"field{k}"), f.reduced, f.gwmap) for k, f in enumerate(items)]
    red = list(reduced_or_fields) if isinstance(reduced_or_fields, (list, tuple)) else [reduced_or_fields]
    gws = list(gwmaps) if isinstance(gwmaps, (list, tuple)) else [gwmaps]
    if len(red) != len(gws):
        raise ValueError("give one gwmap per reduced dataset")
    return [(f"field{k}", r, g) for k, (r, g) in enumerate(zip(red, gws))]


def build_field(name, reduced, gwmap, target, correlation_radius_deg=0.1, roi="observed",
                patch_half=3) -> FieldResponse:
    """FieldResponse of one reduced dataset with its GW map on the same geometry (no cache)."""
    ds = reduced.stacked
    pre = realisations.precompute(reduced, gwmap, correlation_radius_deg, roi)
    image = ds.counts.geom.to_image()
    binsz = float(np.mean(np.abs(image.wcs.wcs.cdelt)))
    e_true = ds.exposure.geom.axes["energy_true"]
    de = e_true.bin_width.to_value(u.TeV)
    safe = (np.ones(ds.counts.data.shape, bool) if ds.mask_safe is None
            else np.asarray(ds.mask_safe.data, bool))
    # IRF nodes: nearest node of the PSF map; edisp evaluated on the same nodes.
    pgeom = ds.psf.psf_map.geom
    psf_ok = np.nan_to_num(np.asarray(ds.psf.psf_map.data, float)).sum(axis=(0, 1)) > 0
    niy, nix = _irf_node_index(pgeom, image, psf_ok)
    nx_irf = pgeom.to_image().data_shape[-1]
    node_flat = niy * nx_irf + nix
    used, node = np.unique(node_flat, return_inverse=True)
    node = node.reshape(node_flat.shape)
    uy, ux = np.divmod(used, nx_irf)
    psf = np.asarray(ds.psf.psf_map.data, float)                     # (n_Et, n_rad, y, x)
    prof = np.nan_to_num(np.moveaxis(psf[:, :, uy, ux], -1, 0))       # (n_nodes, n_Et, n_rad)
    rad = pgeom.axes["rad"].center.to_value(u.deg)
    kern = correlated_kernels(prof, rad, binsz, pre.kernel, patch_half + 1)
    # edisp into the safe reco bins, per pixel
    ed = np.asarray(ds.edisp.edisp_map.data, float)                   # (n_Et, n_Er, y, x) on its grid
    egeom = ds.edisp.edisp_map.geom
    eiy, eix = _irf_node_index(egeom, image, np.nan_to_num(ed).sum(axis=(0, 1)) > 0)
    pdf = np.nan_to_num(ed[:, :, eiy, eix])                           # (n_Et, n_Er, ny, nx)
    frac = np.einsum("teyx,eyx->tyx", pdf, safe.astype(float))        # (n_Et, ny, nx)
    runs = list(getattr(reduced, "runs", None) or [ds])
    weight = np.stack([np.nan_to_num(np.asarray(r.exposure.quantity.to_value("cm2 s"), float))
                       * de[:, None, None] * frac for r in runs]).astype(np.float32)
    obs_ids = [int(o) for o in getattr(reduced, "obs_ids", range(len(runs)))]
    k = count_thresholds(pre.mu_bkg, pre.log_prob, pre.mask, target)
    p0 = tail(k, pre.mu_bkg)
    return FieldResponse(name=name, geom=image, obs_ids=obs_ids, weight=weight, node=node,
                         kernels=kern, mu=np.asarray(pre.mu_bkg, float), log_prob=pre.log_prob,
                         roi=pre.mask, k=k, p0=p0)


def _params(items, lambda_obs, lambda_bkg, correlation_radius_deg, roi, patch_half):
    return {"version": VERSION,
            "fields": [{"stacked": realisations.dataset_fingerprint(r.stacked),
                        "runs": [realisations.dataset_fingerprint(x) for x in (getattr(r, "runs", None) or [])],
                        "gwmap": realisations.gwmap_fingerprint(g)} for _, r, g in items],
            "lambda_obs": float(lambda_obs), "lambda_bkg": np.asarray(lambda_bkg, float),
            "correlation_radius_deg": float(correlation_radius_deg), "roi": roi,
            "patch_half": int(patch_half)}


def build(reduced_or_fields, gwmaps=None, *, lambda_obs, lambda_bkg, correlation_radius_deg=0.1,
          roi="observed", patch_half=3, max_rule="alpha", alpha=None, use_cache=True,
          cache_root=None, verbose=True) -> Response:
    """The fast response of a dataset, cached ("response").

    reduced_or_fields: a list of fields (.name, .reduced, .gwmap; gwmaps None), or a reduced
    dataset (or a list) with `gwmaps` the GW map(s) on the same geometry.
    lambda_obs, lambda_bkg: observed Lambda and background-only realisations (as for ulfit):
    Lambda* = ulfit.target_lambda, P_bkg = fraction of lambda_bkg above it.
    correlation_radius_deg, roi: as realisations. patch_half: patch half-width in bins.
    max_rule, alpha: default combination of the patch tails; alpha None takes ALPHA_SIGNAL.
    -> Response."""
    items = _as_fields(reduced_or_fields, gwmaps)
    target = ulfit.target_lambda(lambda_obs, lambda_bkg)[0]
    lam = np.asarray(lambda_bkg, float)
    lam = lam[np.isfinite(lam)]

    def compute():
        frs = [build_field(n, r, g, target, correlation_radius_deg, roi, patch_half) for n, r, g in items]
        edges = items[0][1].stacked.exposure.geom.axes["energy_true"].edges.to_value(u.TeV)
        return {"fields": frs, "edges": edges}

    params = _params(items, lambda_obs, lambda_bkg, correlation_radius_deg, roi, patch_half)
    if use_cache:
        out = cache.cached("response", params, compute, root=cache_root, verbose=verbose)
    else:
        out = compute()
    p_bkg = float(np.mean(lam > target))
    log_q0 = sum(f.log_q0() for f in out["fields"])
    alpha_bkg = float(np.log1p(-p_bkg) / log_q0) if log_q0 < 0 and p_bkg < 1 else 1.0
    obs_ids = [o for f in out["fields"] for o in f.obs_ids]
    return Response(fields=out["fields"], energy_true_edges=out["edges"], obs_ids=obs_ids,
                    target=float(target), lambda_obs=float(lambda_obs), p_bkg=p_bkg, n_bkg=int(lam.size),
                    alpha_bkg=alpha_bkg, max_rule=max_rule,
                    alpha=float(ALPHA_SIGNAL if alpha is None else alpha),
                    settings={"correlation_radius_deg": correlation_radius_deg, "roi": roi,
                              "patch_half": patch_half, "key": cache.key(params)})


def with_target(resp, target, lambda_bkg, p_bkg=None) -> Response:
    """The same response with another threshold Lambda* (e.g. Lambda_obs instead of the
    power-constrained background median): the count thresholds k, P_b(0), P_bkg and alpha_bkg are
    recomputed from the stored mu, log_prob and roi; weights and kernels are shared. Seconds per
    field, so not cached.

    target: float, the new Lambda*. lambda_bkg: the background-only realisations of `resp`
    (P_bkg = fraction above target). p_bkg: if given, used instead of that fraction (a target beyond
    the reach of the background sample: `background_tail`). -> Response (target set; lambda_obs,
    max_rule, alpha kept)."""
    import dataclasses

    target = float(target)
    if target == resp.target and p_bkg is None:
        return resp
    frs = []
    for fr in resp.fields:
        k = count_thresholds(fr.mu, fr.log_prob, fr.roi, target)
        frs.append(dataclasses.replace(fr, k=k, p0=tail(k, fr.mu)))
    lam = np.asarray(lambda_bkg, float)
    lam = lam[np.isfinite(lam)]
    p_bkg = float(np.mean(lam > target)) if p_bkg is None else float(p_bkg)
    log_q0 = sum(f.log_q0() for f in frs)
    alpha_bkg = float(np.log1p(-p_bkg) / log_q0) if log_q0 < 0 and 0 < p_bkg < 1 else 1.0
    return dataclasses.replace(resp, fields=frs, target=target, p_bkg=p_bkg, alpha_bkg=alpha_bkg,
                               settings={**resp.settings, "target_override": target})


def background_tail(resp, target) -> float:
    """Analytic background-only P(Lambda > target), for a target beyond the reach of the background
    sample (study 3, likelihood option B): 1 - [prod_b (1 - P_b(0; target))]^alpha_bkg with the
    per-bin tails at the new target and the effective number of looks per bin alpha_bkg of `resp`
    (calibrated at resp.target). Exact at resp.target; an extrapolation of the looks-per-bin
    assumption elsewhere, so quote it as such. -> float."""
    target = float(target)
    log_q0 = 0.0
    for fr in resp.fields:
        k = count_thresholds(fr.mu, fr.log_prob, fr.roi, target)
        p0 = tail(k, fr.mu)
        log_q0 += float(np.sum(np.log1p(-np.clip(p0[fr.roi], 0, 1 - 1e-16))))
    return float(-np.expm1(resp.alpha_bkg * log_q0))


# --- spectra on the true-energy grid ---------------------------------------------------------

def pwl_spectra(resp, amplitude, index=2.0, e_ref_TeV=1.0) -> np.ndarray:
    """Bin-averaged dN/dE of power laws on the response's true-energy bins, same for every run.

    amplitude: scalar or (n,) cm-2 s-1 TeV-1 at e_ref. -> (n, n_runs, n_Et)."""
    a = np.atleast_1d(np.asarray(amplitude, float))
    e = resp.energy_true_edges / e_ref_TeV
    if abs(index - 1.0) < 1e-9:
        integ = e_ref_TeV * np.log(e[1:] / e[:-1])
    else:
        integ = e_ref_TeV * (e[1:] ** (1 - index) - e[:-1] ** (1 - index)) / (1 - index)
    f = integ / np.diff(resp.energy_true_edges)
    return np.broadcast_to(a[:, None, None] * f[None, None, :], (a.size, resp.n_runs, f.size)).copy()


def tabulated_spectra(resp, energy_TeV, values, n_sub=16) -> np.ndarray:
    """Bin averages of tabulated dN/dE (log-log interpolation, `n_sub` points per bin).

    energy_TeV: (n_e,); values: (..., n_e) cm-2 s-1 TeV-1 (e.g. RunSpectra.values (n_runs, n_e)).
    -> (..., n_Et). Zero outside the tabulated range."""
    e = resp.energy_true_edges
    t = (np.arange(n_sub) + 0.5) / n_sub
    sub = np.exp(np.log(e[:-1])[:, None] + np.log(e[1:] / e[:-1])[:, None] * t[None, :])  # (n_Et, n_sub)
    le = np.log(np.asarray(energy_TeV, float))
    v = np.asarray(values, float)
    lv = np.log(np.maximum(v, 1e-300))
    flat = lv.reshape(-1, le.size)
    out = np.array([np.interp(np.log(sub).ravel(), le, row, left=-np.inf, right=-np.inf) for row in flat])
    out = np.exp(out).reshape(flat.shape[0], *sub.shape)
    # log-uniform sub-points: weight by dE to average dN/dE over the bin
    w = sub / sub.sum(axis=1, keepdims=True)
    return (out * w[None]).sum(axis=-1).reshape(*v.shape[:-1], e.size - 1)


# --- expected counts -----------------------------------------------------------------------

@dataclass
class Signal:
    """Correlated expected signal counts around n sources.

    counts[f]: (n, m, m) with m = 2 half + 2, the bins iy0[f] + i, ix0[f] + j of field f
    (zero where the source is not in the field: inside[f] False)."""
    counts: list
    iy0: list
    ix0: list
    inside: list

    def scaled(self, factor):
        """The same sources with every spectrum multiplied by `factor` (scalar)."""
        return Signal([c * factor for c in self.counts], self.iy0, self.ix0, self.inside)

    def total(self) -> np.ndarray:
        """Sum over fields and patch bins (n,) (a bin counted once per top-hat it lies in)."""
        return sum(c.sum(axis=(1, 2)) for c in self.counts)


def _spectra_array(resp, spectra, n):
    f = np.asarray(spectra, float)
    if f.ndim == 1:
        f = f[None, None, :]
    elif f.ndim == 2:
        f = f[:, None, :]
    f = np.broadcast_to(f, (max(n, f.shape[0]), resp.n_runs, f.shape[-1]))
    if f.shape[-1] != resp.energy_true_edges.size - 1:
        raise ValueError("spectra must be given on resp.energy_true_edges (pwl_spectra / tabulated_spectra)")
    return f


def _field_signal(fr, x, y, inside, fspec):
    """Patch counts of one field for pixel coordinates (x, y) (n,), spectra (n, runs_f, n_Et)."""
    n = x.size
    h = fr.half
    m = 2 * h + 2
    ny, nx = fr.mu.shape
    ix0, iy0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - ix0, y - iy0
    out = np.zeros((n, m, m))
    for dy, dx, w in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)),
                      (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
        cy, cx = iy0 + dy, ix0 + dx
        ok = inside & (cy >= 0) & (cy < ny) & (cx >= 0) & (cx < nx) & (w > 0)
        if not np.any(ok):
            continue
        cyo, cxo = cy[ok], cx[ok]
        a = np.einsum("nrt,rtn->nt", fspec[ok], fr.weight[:, :, cyo, cxo])      # (n_ok, n_Et)
        ker = fr.kernels[fr.node[cyo, cxo]]                                   # (n_ok, n_Et, P, P)
        # patch bin i is offset i - h - dy from this corner: kernel index i + 1 - dy
        ker = ker[:, :, 1 - dy: 1 - dy + m, 1 - dx: 1 - dx + m]
        out[ok] += np.einsum("nt,ntpq->npq", a, ker) * w[ok][:, None, None]
    return out, iy0 - h, ix0 - h


def expected_counts(resp, position, spectra, chunk=4096) -> Signal:
    """Correlated expected signal counts of point sources.

    position: SkyCoord (n,) or scalar, or (iy, ix) int arrays (bin centres, single field).
    spectra: bin-averaged dN/dE on resp.energy_true_edges, (n, n_runs, n_Et) with runs in
    resp.obs_ids order, or (n, n_Et) / (n_Et,) for the same spectrum in every run.
    A source enters field f if the field geometry contains it (as realisations.run_fields).
    -> Signal (linear in the spectra)."""
    if isinstance(position, SkyCoord):
        coord = position if position.ndim else position.reshape(1)
        n = coord.size
    else:
        iy, ix = (np.atleast_1d(np.asarray(v, int)) for v in position)
        if len(resp.fields) != 1:
            raise ValueError("(iy, ix) positions need a single-field response; give a SkyCoord")
        coord, n = None, iy.size
    fspec = _spectra_array(resp, spectra, n)
    if fspec.shape[0] != n:
        raise ValueError("spectra and positions disagree in length")
    counts, oy, ox, ins = [], [], [], []
    j = 0
    for fr in resp.fields:
        nr = len(fr.obs_ids)
        if coord is None:
            x, y, inside = ix.astype(float), iy.astype(float), np.ones(n, bool)
        else:
            x, y = fr.geom.wcs.world_to_pixel(coord)
            x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
            ny, nx = fr.mu.shape
            near = coord.separation(fr.geom.center_skydir).deg < 90
            inside = near & (x >= -0.5) & (x < nx - 0.5) & (y >= -0.5) & (y < ny - 0.5)
            x, y = np.where(inside, x, 0.0), np.where(inside, y, 0.0)
        parts = [_field_signal(fr, x[a:a + chunk], y[a:a + chunk], inside[a:a + chunk],
                               fspec[a:a + chunk, j:j + nr]) for a in range(0, n, chunk)]
        counts.append(np.concatenate([p[0] for p in parts]))
        oy.append(np.concatenate([p[1] for p in parts]))
        ox.append(np.concatenate([p[2] for p in parts]))
        ins.append(inside)
        j += nr
    return Signal(counts, oy, ox, ins)


# --- detection probability --------------------------------------------------------------------

def _patch(fr, arr, iy0, ix0, m, fill):
    """arr (ny, nx) gathered on the (n, m, m) patches starting at (iy0, ix0); `fill` outside."""
    ny, nx = arr.shape
    yy = iy0[:, None, None] + np.arange(m)[None, :, None]
    xx = ix0[:, None, None] + np.arange(m)[None, None, :]
    ok = (yy >= 0) & (yy < ny) & (xx >= 0) & (xx < nx)
    out = arr[np.clip(yy, 0, ny - 1), np.clip(xx, 0, nx - 1)]
    return np.where(ok, out, fill)


def _log_q(p, max_rule, alpha):
    """ln(1 - P_patch) from the per-bin tails p (n, ...) with the rule; summed over all but axis 0."""
    p = np.clip(p.reshape(p.shape[0], -1), 0.0, 1.0)
    if max_rule == "peak":
        with np.errstate(divide="ignore"):
            return np.log1p(-p.max(axis=1))
    with np.errstate(divide="ignore"):
        lq = np.log1p(-p).sum(axis=1)
    return (1.0 if max_rule == "indep" else alpha) * lq


def p_det(resp, signal, max_rule=None, alpha=None, p_bkg=None) -> np.ndarray:
    """P(Lambda > Lambda*) for the sources of `signal` (Signal from expected_counts).

    max_rule: "indep" | "peak" | "alpha" (default resp.max_rule); alpha: default resp.alpha;
    p_bkg: background-only probability (default resp.p_bkg). -> (n,)."""
    rule = resp.max_rule if max_rule is None else max_rule
    if rule not in MAX_RULES:
        raise ValueError(f"max_rule must be one of {MAX_RULES}")
    a = resp.alpha if alpha is None else float(alpha)
    pb = resp.p_bkg if p_bkg is None else float(p_bkg)
    n = signal.counts[0].shape[0]
    log_rest = np.full(n, np.log1p(-min(pb, 1 - 1e-300)))
    log_src = np.zeros(n)
    for fr, s, iy0, ix0, ins in zip(resp.fields, signal.counts, signal.iy0, signal.ix0, signal.inside):
        if not np.any(ins):
            continue
        m = s.shape[1]
        sel = np.flatnonzero(ins)
        mu = _patch(fr, fr.mu, iy0[sel], ix0[sel], m, 0.0)
        k = _patch(fr, fr.k, iy0[sel], ix0[sel], m, K_NEVER)
        p0 = _patch(fr, fr.p0, iy0[sel], ix0[sel], m, 0.0)
        p1 = tail(k, mu + s[sel])
        log_src[sel] += _log_q(p1, rule, a)
        if rule != "peak":       # these bins are already inside P_bkg: take them out of the rest
            log_rest[sel] -= _log_q(p0, rule, a)
    log_rest = np.minimum(log_rest, 0.0)
    return -np.expm1(log_rest + log_src)


# --- positions of an injector ----------------------------------------------------------------

def sample_positions(injector, n, seed=0) -> SkyCoord:
    """n source positions drawn as `injector` draws them, vectorised for the 2D injectors
    (realisations.PWLInjector2D, fields.PWLSkyInjector2D); other injectors are called n times.
    -> SkyCoord (n,)."""
    from . import fields as fl

    rng = np.random.default_rng([int(seed), 7919])
    if isinstance(injector, realisations.PWLInjector2D):
        g = injector.gwmap
        iy, ix = realisations.sample_sky_2d(g, n, rng, injector.support)
        dx, dy = (rng.uniform(-0.5, 0.5, n) for _ in range(2)) if injector.jitter else (0.0, 0.0)
        lon, lat = g.geom.to_image().pix_to_coord((ix + dx, iy + dy))
        return SkyCoord(u.Quantity(lon, u.deg), u.Quantity(lat, u.deg), frame="icrs")
    if isinstance(injector, fl.PWLSkyInjector2D):
        d = fl.sample_healpix(injector.sky, n, rng, cdf=injector._cdf)
        return SkyCoord(d["ra"] * u.deg, d["dec"] * u.deg, frame="icrs")
    cs = [injector(np.random.default_rng([int(seed), i]), 1.0).coord for i in range(n)]
    return SkyCoord(cs)


def unit_signal(resp, injector, coord) -> Signal:
    """Signal of a unit-amplitude power law (the injector's index and e_ref) at `coord`."""
    idx, e_ref = getattr(injector, "index", 2.0), getattr(injector, "e_ref_TeV", 1.0)
    return expected_counts(resp, coord, pwl_spectra(resp, 1.0, idx, e_ref)[0, 0])


def p_det_grid(resp, signal1, strengths, **rule) -> np.ndarray:
    """p_det of `signal1` (unit amplitude) scaled to each strength. -> (n_strengths, n)."""
    return np.array([p_det(resp, signal1.scaled(float(x)), **rule) for x in np.atleast_1d(strengths)])


# --- consumers: detection curve and UL, fast or full ----------------------------------------

def detection_curve(resp, injector, strengths, method="fast", n_positions=10000, seed=0,
                    fields=None, n_per_strength=200, **run_kwargs) -> dict:
    """Detection fraction P(Lambda > Lambda*) vs strength for sources drawn by `injector`.

    method "fast": mean of p_det over n_positions positions (`sample_positions`), deterministic
    given seed. method "full": realisations.run_fields on `fields` (n_per_strength per strength,
    cached; run_kwargs to run_fields, seed is its base seed), fraction above resp.target.
    -> dict strength, frac, err (binomial for full, standard error over positions for fast), n."""
    x = np.atleast_1d(np.asarray(strengths, float))
    if method == "fast":
        s1 = unit_signal(resp, injector, sample_positions(injector, n_positions, seed))
        p = p_det_grid(resp, s1, x)
        return {"strength": x, "frac": p.mean(axis=1), "err": p.std(axis=1) / np.sqrt(p.shape[1]),
                "n": np.full(x.size, p.shape[1])}
    if method != "full":
        raise ValueError(f"method must be one of {METHODS}")
    if fields is None:
        raise ValueError("method='full' needs fields")
    rep = np.repeat(x, int(n_per_strength))
    lam = realisations.run_fields(fields, injector, rep, seed, **run_kwargs)["lambda"].reshape(x.size, -1)
    frac = np.mean(lam > resp.target, axis=1)
    return {"strength": x, "frac": frac, "err": np.sqrt(np.maximum(frac * (1 - frac), 1e-6) / lam.shape[1]),
            "n": np.full(x.size, lam.shape[1])}


def _root_log(f, x_lo, x_hi, level, tol_dex=1e-4):
    """x in [x_lo, x_hi] with f(x) = level for f increasing, bisection in log10 x (nan if not bracketed)."""
    a, b = np.log10(x_lo), np.log10(x_hi)
    if f(10 ** a) >= level or f(10 ** b) < level:
        return np.nan
    while b - a > tol_dex:
        m = 0.5 * (a + b)
        a, b = (m, b) if f(10 ** m) < level else (a, m)
    return 10 ** (0.5 * (a + b))


def fast_upper_limit(resp, injector, cl=0.95, x_lo=1e-14, x_hi=1e-9, n_positions=10000, seed=0,
                     n_grid=41, **rule) -> dict:
    """Strength where the fast detection fraction (mean of p_det over n_positions positions drawn
    by `injector`) reaches `cl`: a log grid of n_grid points in [x_lo, x_hi] for the curve, then
    bisection in log10 x to 1e-4 dex. rule: max_rule / alpha / p_bkg of p_det.
    -> dict ul, strength, frac (the grid curve), reached (bool), mc_err_dex (position-sampling
    error: spread of the UL over 4 disjoint quarters of the positions, divided by 2)."""
    s1 = unit_signal(resp, injector, sample_positions(injector, n_positions, seed))
    x = np.logspace(np.log10(x_lo), np.log10(x_hi), n_grid)
    frac = p_det_grid(resp, s1, x, **rule).mean(axis=1)
    i = np.flatnonzero(frac >= cl)
    if i.size == 0 or i[0] == 0:
        return {"ul": np.nan, "strength": x, "frac": frac, "reached": bool(i.size), "mc_err_dex": np.nan}
    lo, hi = x[i[0] - 1], x[i[0]]

    def mean_p(sig):
        return lambda v: float(np.mean(p_det(resp, sig.scaled(v), **rule)))

    ul = _root_log(mean_p(s1), lo / 1.5, hi * 1.5, cl)
    n = s1.counts[0].shape[0]
    quarters = []
    for q in np.array_split(np.arange(n), 4):
        sq = Signal([c[q] for c in s1.counts], [o[q] for o in s1.iy0], [o[q] for o in s1.ix0],
                    [m[q] for m in s1.inside])
        quarters.append(_root_log(mean_p(sq), lo / 3, hi * 3, cl, tol_dex=1e-3))
    return {"ul": ul, "strength": x, "frac": frac, "reached": True,
            "mc_err_dex": float(np.nanstd(np.log10(quarters)) / 2)}


def upper_limit(fields, injector, lambda_obs, lambda_bkg, method="fast", cl=0.95, resp=None,
                seed=0, n_jobs=1, **kwargs) -> dict:
    """The 2D flux UL of `fields` with either method.

    "fast": build (cached) then fast_upper_limit (kwargs: n_positions, x_lo, x_hi, max_rule, alpha).
    "full": flux_ul.fit_ul (adaptive probit fit of cached realisations; kwargs as fit_ul).
    -> dict method, ul (and for full the ULResult under "result")."""
    if method == "fast":
        resp = resp or build(fields, lambda_obs=lambda_obs, lambda_bkg=lambda_bkg, verbose=False)
        out = fast_upper_limit(resp, injector, cl=cl, seed=seed, **kwargs)
        return {"method": "fast", **out}
    if method != "full":
        raise ValueError(f"method must be one of {METHODS}")
    from . import flux_ul

    res = flux_ul.fit_ul(fields, injector, lambda_obs, lambda_bkg, seed, n_jobs, cl, **kwargs)
    return {"method": "full", "ul": float(res.x_ul), "result": res}


# --- validation and calibration against the full Monte Carlo ----------------------------------

def mc_positions(mc) -> SkyCoord:
    """Injected positions of a realisations output (ra, dec keys)."""
    return SkyCoord(np.asarray(mc["ra"]) * u.deg, np.asarray(mc["dec"]) * u.deg, frame="icrs")


def p_det_of_realisations(resp, injector, mc, **rule) -> np.ndarray:
    """Fast p_det at the exact position and strength of each full-MC realisation. -> (n,)."""
    s1 = unit_signal(resp, injector, mc_positions(mc))
    return p_det(resp, _scale_each(s1, np.asarray(mc["strength"], float)), **rule)


def _scale_each(signal, factors):
    f = np.asarray(factors, float)[:, None, None]
    return Signal([c * f for c in signal.counts], signal.iy0, signal.ix0, signal.inside)


def calibrate(resp, injector, mc, alphas=np.linspace(0.2, 1.0, 81)) -> dict:
    """alpha of the "alpha" rule maximising the Bernoulli likelihood of full-MC outcomes
    (lambda > target) given fast p_det at the same positions and strengths.
    -> dict alpha, alphas, nll (per alpha), alpha_bkg."""
    y = np.asarray(mc["lambda"]) > resp.target
    s = _scale_each(unit_signal(resp, injector, mc_positions(mc)), np.asarray(mc["strength"], float))
    nll = []
    for a in alphas:
        p = np.clip(p_det(resp, s, "alpha", a), 1e-9, 1 - 1e-9)
        nll.append(-np.sum(np.where(y, np.log(p), np.log1p(-p))))
    nll = np.asarray(nll)
    return {"alpha": float(alphas[int(np.argmin(nll))]), "alphas": np.asarray(alphas), "nll": nll,
            "alpha_bkg": resp.alpha_bkg}


def validate(resp, fields, injector, strengths, n_per_strength=200, seed=0, n_positions=10000,
             rules=("alpha", "indep", "peak"), **run_kwargs) -> dict:
    """Full MC against fast at a set of strengths.

    Full: realisations.run_fields(fields, injector, each strength n_per_strength times, seed)
    (cached). Fast: (1) p_det at the same positions as the full MC (`same`), (2) the curve over
    n_positions fresh positions (`curve`), for each rule in `rules`.
    -> dict strength, full {frac, err, n}, same {rule: frac}, curve {rule: frac},
    max_abs_dp {rule: max |fast same - full|}, chi2 {rule: sum ((fast same - full) / err)^2}, mc."""
    x = np.atleast_1d(np.asarray(strengths, float))
    rep = np.repeat(x, int(n_per_strength))
    mc = realisations.run_fields(fields, injector, rep, seed, **run_kwargs)
    y = (np.asarray(mc["lambda"]) > resp.target).reshape(x.size, -1)
    full = y.mean(axis=1)
    err = np.sqrt(np.maximum(full * (1 - full), 1.0 / y.shape[1]) / y.shape[1])
    s = _scale_each(unit_signal(resp, injector, mc_positions(mc)), rep)
    s_new = unit_signal(resp, injector, sample_positions(injector, n_positions, seed + 1))
    same, curve, dmax, chi2 = {}, {}, {}, {}
    for r in rules:
        same[r] = p_det(resp, s, r).reshape(x.size, -1).mean(axis=1)
        curve[r] = p_det_grid(resp, s_new, x, max_rule=r).mean(axis=1)
        dmax[r] = float(np.max(np.abs(same[r] - full)))
        chi2[r] = float(np.sum(((same[r] - full) / err) ** 2))
    return {"strength": x, "full": {"frac": full, "err": err, "n": y.shape[1]}, "same": same,
            "curve": curve, "max_abs_dp": dmax, "chi2": chi2, "mc": mc}


# --- a case end to end (what the validation notebook and script use) -----------------------

VALIDATION_SEED = 50_000_000                       # clear of the flux_ul seeds (0 .. 3e7)
VALIDATION_FACTORS = (0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0)   # strengths / full-MC UL


def validation_strengths(x_ul_full, factors=VALIDATION_FACTORS) -> np.ndarray:
    """Strengths of the validation / calibration sample: factors x the full-MC UL rounded to two
    significant digits (a refit of the full limit moves it in the 6th digit; the cache key must not)."""
    return np.asarray(factors, float) * float(f"{float(x_ul_full):.2g}")


def prepare_case(case, n_bkg=None, **build_kwargs) -> dict:
    """Fields, injector, observed and background Lambda of a study-1 case (all cached by
    flux_ul's tools, background with flux_ul's seed and size), and the response built on them.
    n_bkg: default the size used in the stored flux_ul result (else flux_ul.DEFAULTS).
    -> dict prep (flux_ul.prepare), fields, injector, lambda_obs, lambda_bkg, resp, result
    (stored full-MC flux_ul JSON or None)."""
    from . import flux_ul

    prep = flux_ul.prepare(case)
    name = prep["case"].name
    try:
        result = flux_ul.load_result(name, method="full")
    except FileNotFoundError:
        result = None
    s = (result or {}).get("settings", {})
    n_bkg = int(n_bkg or s.get("n_bkg", flux_ul.DEFAULTS["n_bkg"]))
    seed = int(s.get("seed", flux_ul.DEFAULTS["seed"]))
    fs, inj = prep["fields"], prep["injector"]
    lam_bkg = flux_ul.background_lambda(fs, inj, n_bkg, seed, verbose=False)
    lam_obs = float(flux_ul.fl.observed_lambda(fs)["lambda"])
    resp = build(fs, lambda_obs=lam_obs, lambda_bkg=lam_bkg, verbose=False, **build_kwargs)
    return {"prep": prep, "fields": fs, "injector": inj, "lambda_obs": lam_obs,
            "lambda_bkg": lam_bkg, "resp": resp, "result": result}


def npred_check(resp, reduced, coord, amplitude=1e-11, index=2.0, k_field=0) -> dict:
    """Fast correlated signal of one source against gammapy (stacked npred_signal x safe mask,
    summed over energy, correlated with the top-hat), on the fast patch of field k_field.
    -> dict fast, gammapy ((m, m) each), iy0, ix0, total_gammapy (whole map)."""
    ds = reduced.stacked
    ds.models = realisations._sky_model(coord, realisations._pwl(amplitude, index, 1.0))
    sig = ds.npred_signal().data * (1 if ds.mask_safe is None else ds.mask_safe.data)
    ds.models = None
    r_c = resp.settings["correlation_radius_deg"]
    ref = lambda_stat.correlated_background(
        sig, lambda_stat.tophat_kernel(lambda_stat.correlation_radius_bins(ds.counts.geom, r_c)))
    s = expected_counts(resp, coord, pwl_spectra(resp, amplitude, index)[0, 0])
    fast, y0, x0 = s.counts[k_field][0], int(s.iy0[k_field][0]), int(s.ix0[k_field][0])
    return {"fast": fast, "gammapy": _patch(None, np.asarray(ref, float), np.array([y0]), np.array([x0]),
                                            fast.shape[0], 0.0)[0],
            "iy0": y0, "ix0": x0, "total_gammapy": float(ref.sum())}


# --- alpha of a dataset: calibrated when a full-MC sample exists, else the default -------------

def calibration_sample(fields, injector, x_ul_full, n_per_strength=150, seed=VALIDATION_SEED,
                       factors=VALIDATION_FACTORS, correlation_radius_deg=0.1, roi="observed",
                       cache_root=None):
    """The full-MC validation realisations of `scripts/response_validate.py` (strengths
    validation_strengths(x_ul_full, factors), n_per_strength each, base seed `seed`) if they are in the cache, else None.
    Never computes. -> dict of arrays (realisations.run_fields) or None."""
    import pickle
    from . import paths

    x = np.repeat(validation_strengths(x_ul_full, factors), int(n_per_strength))
    params = realisations.cache_params_fields(fields, injector, x, seed, 0, correlation_radius_deg, roi)
    folder = Path(cache_root or paths.CACHE) / "realisations_fields" / cache.key(params)
    rfile = folder / "result.pkl"
    if not (cache.is_done(folder) and rfile.exists()):
        return None
    with open(rfile, "rb") as fh:
        return pickle.load(fh)


def alpha_for(resp, injector, mc=None, cache_root=None) -> dict:
    """alpha of the "alpha" rule for this dataset.

    mc: full-MC realisations with a source (ra, dec, strength, lambda), e.g. `calibration_sample`.
    With mc: maximum-likelihood alpha (`calibrate`, cached under "response_alpha"); without:
    ALPHA_SIGNAL. -> dict alpha, source ("calibrated" | "default"), n_calibration, range (the
    systematic range: ALPHA_RANGE widened to include a calibrated value)."""
    if mc is None or len(np.asarray(mc["lambda"])) == 0:
        return {"alpha": ALPHA_SIGNAL, "source": "default", "n_calibration": 0, "range": list(ALPHA_RANGE)}
    params = {"version": VERSION, "response": resp.settings.get("key"), "target": resp.target,
              "injector": injector.describe() if hasattr(injector, "describe") else None,
              "mc": {k: np.asarray(mc[k], float) for k in ("ra", "dec", "strength", "lambda")}}
    cal = cache.cached("response_alpha", params, lambda: calibrate(resp, injector, mc),
                       root=cache_root, verbose=False)
    a = float(cal["alpha"])
    return {"alpha": a, "source": "calibrated", "n_calibration": int(len(np.asarray(mc["lambda"]))),
            "range": [min(ALPHA_RANGE[0], a), max(ALPHA_RANGE[1], a)]}


# --- per-bin quantities of the source bin (study 3, likelihood options C and D) -----------------
#
# The likelihood options C (main.tex `like`, Ronchini) and D (`like2`) use the counts of one bin per
# draw, the "source bin": the bin of the patch with the largest correlated signal s_b (over the
# fields that contain the source). Counts of neighbouring bins share pixels, so a product over the
# patch would count them more than once (docs/design/study3.md Sec. 3, caveat 1).

def observed_correlated_counts(resp, fields) -> list:
    """n_b of the data: the stacked counts of each field summed over energy inside the safe mask and
    correlated with the top-hat of Lambda (lambda_stat.correlated_counts_fast, the n_b that enters
    TS_b). fields: the list the response was built from (.reduced), in resp.fields order.
    -> list of (ny, nx) float32 arrays."""
    out = []
    for fr, f in zip(resp.fields, fields):
        ds = f.reduced.stacked
        kernel = lambda_stat.tophat_kernel(lambda_stat.correlation_radius_bins(
            ds.counts.geom, resp.settings["correlation_radius_deg"]))
        out.append(lambda_stat.correlated_counts_fast(np.asarray(ds.counts.data), kernel,
                                                      lambda_stat.safe_mask_cube(ds)))
    return out


def source_bin(signal) -> dict:
    """The source bin of each source of `signal`: the patch bin with the largest s_b, over the fields
    that contain the source. -> dict field (n,) int (-1: in no field), iy, ix (n,) int, s (n,) float
    (0 where in no field)."""
    n = signal.counts[0].shape[0]
    best = np.zeros(n)
    fld, iy, ix = np.full(n, -1), np.zeros(n, int), np.zeros(n, int)
    for k, (c, y0, x0, ins) in enumerate(zip(signal.counts, signal.iy0, signal.ix0, signal.inside)):
        m = c.shape[1]
        flat = c.reshape(n, -1)
        a = flat.argmax(axis=1)
        s = np.where(ins, flat[np.arange(n), a], 0.0)
        better = ins & (s > best)
        fld = np.where(better, k, fld)
        iy = np.where(better, y0 + a // m, iy)
        ix = np.where(better, x0 + a % m, ix)
        best = np.where(better, s, best)
    return {"field": fld, "iy": iy, "ix": ix, "s": best}


def _bin_values(resp, sb, arrays):
    """Per source, the value of each (ny, nx) array of each field at the source bin; NaN where the source
    has no bin, the bin is off the map, or the bin has no background (mu = 0: no data)."""
    n = sb["field"].size
    out = np.full((len(arrays), n), np.nan)
    for k, fr in enumerate(resp.fields):
        ny, nx = fr.mu.shape
        sel = (sb["field"] == k) & (sb["iy"] >= 0) & (sb["iy"] < ny) & (sb["ix"] >= 0) & (sb["ix"] < nx)
        for j, arr in enumerate(arrays):
            out[j, sel] = arr[k][sb["iy"][sel], sb["ix"][sel]]
    return out


def bin_log_ratio(resp, signal, n_obs) -> np.ndarray:
    """Option D, per source: ln[Pois(n_b | mu_b + s_b) / Pois(n_b | mu_b)] = n_b ln(1 + s_b / mu_b) - s_b
    at the source bin (main.tex `like2`, the likelihood ratio of the correlated counts of that one bin).
    n_obs: observed_correlated_counts. 0 (ratio 1) where the source is in no field or its bin has no
    background. -> (n,) float."""
    sb = source_bin(signal)
    n_b, mu = _bin_values(resp, sb, [n_obs, [fr.mu for fr in resp.fields]])
    ok = np.isfinite(mu) & (mu > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = n_b * np.log1p(sb["s"] / mu) - sb["s"]
    return np.where(ok, r, 0.0)


def count_ul(n_obs, mu, cl=0.95) -> np.ndarray:
    """Option C: classical one-sided upper limit on the signal counts of a bin with n_obs counts and
    expected background mu, s_UL = max(0, m - mu) with P(Poisson(m) <= n_obs) = 1 - cl, i.e.
    m = gammainccinv(n_obs + 1, 1 - cl). Broadcasts. -> array."""
    from scipy.special import gammainccinv

    n = np.asarray(n_obs, float)
    return np.maximum(0.0, gammainccinv(n + 1.0, 1.0 - float(cl)) - np.asarray(mu, float))


def bin_below_ul(resp, signal, n_obs, cl=0.95) -> np.ndarray:
    """Option C, per source: 1 where the source bin's signal s_b <= count_ul(n_b, mu_b, cl), else 0
    (the step of main.tex `like`; <= so that a source with no signal is never excluded). 1 where the
    source is in no field or its bin has no background. -> (n,) float."""
    sb = source_bin(signal)
    n_b, mu = _bin_values(resp, sb, [n_obs, [fr.mu for fr in resp.fields]])
    ok = np.isfinite(mu) & (mu > 0)
    ul = count_ul(np.where(ok, n_b, 0.0), np.where(ok, mu, 0.0), cl)
    return np.where(ok, (sb["s"] <= ul).astype(float), 1.0)
