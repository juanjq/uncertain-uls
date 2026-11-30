"""Inputs of the GW170817 mock case (configs/cases/sim_gw170817.yaml): skymap and PE samples.

    python scripts/prepare_gw170817.py [--download-dir DIR]

Sources (public, LIGO/Virgo GWTC-1):
  skymap  https://dcc.ligo.org/public/0157/P1800381/007/GW170817_skymap.fits.gz
          (ligo-skymap-from-samples, TaylorF2 low spin, flat NESTED nside 1024, 400 MB unpacked)
  PE      https://dcc.ligo.org/public/0157/P1800370/005/GW170817_GWTC-1.hdf5
          (IMRPhenomPv2NRT low- and high-spin posteriors and prior samples)

Outputs:
  data/gw/skymaps/GW170817.fits   multi-order map: nside 1024 inside the 99.5% region (every child of an
                                  nside-32 pixel touching it), nside 32 elsewhere. A coarse pixel's
                                  probability is the sum of its children; its distance ansatz is fitted to
                                  the probability-weighted mixture of the children's conditional distance
                                  moments (ligo.skymap.distance moments <-> parameters).
  data/gw/pe_raw/IGWN-GWTC1p0-GW170817_124104-lowSpin_converted.h5
                                  the low-spin posterior in the PEDataRelease layout uuls.gwpe reads
                                  (C01:IMRPhenomPv2NRT_lowSpin/posterior_samples, priors/samples,
                                  config_file/config/trigger-time), then
  data/gw/pe_standardized/GW170817.h5  via uuls.gwpe.standardize.

Low spin is the prior consistent with Galactic BNS (GWTC-1 Sec. V); 8078 posterior samples.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from uuls import gwpe, paths   # noqa: E402

URL_SKYMAP = "https://dcc.ligo.org/public/0157/P1800381/007/GW170817_skymap.fits.gz"
URL_PE = "https://dcc.ligo.org/public/0157/P1800370/005/GW170817_GWTC-1.hdf5"
TRIGGER_GPS = 1187008882.43                   # GWTC-1 Table I (2017-08-17 12:41:04.43 UTC)
LABEL = "C01:IMRPhenomPv2NRT_lowSpin"
FINE_ORDER, COARSE_ORDER, CREDIBLE = 10, 5, 0.995


def download(url, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / url.rsplit("/", 1)[1]
    if not out.exists():
        subprocess.run(["curl", "-sL", "-m", "900", "-o", str(out), url], check=True)
    return out


def coarsen_skymap(src: Path, out: Path) -> Path:
    import astropy_healpix as ah
    from astropy.table import Table
    from ligo.skymap.distance import moments_to_parameters, parameters_to_moments
    from ligo.skymap.io import read_sky_map, write_sky_map

    (prob, mu, sigma, norm), meta = read_sky_map(str(src), nest=True, distances=True)
    nside = ah.npix_to_nside(prob.size)
    assert nside == 2 ** FINE_ORDER, nside
    order = np.argsort(prob)[::-1]
    cum = np.cumsum(prob[order])
    inside = np.zeros(prob.size, bool)
    inside[order[: np.searchsorted(cum, CREDIBLE) + 1]] = True
    shift = 2 * (FINE_ORDER - COARSE_ORDER)
    parent = np.arange(prob.size) >> shift
    n_coarse = 12 * 4 ** COARSE_ORDER
    fine_parent = np.zeros(n_coarse, bool)
    fine_parent[parent[inside]] = True
    keep_fine = fine_parent[parent]

    ok = np.isfinite(mu) & (sigma > 0) & np.isfinite(sigma)
    m, s, _ = parameters_to_moments(np.where(ok, mu, 1.0), np.where(ok, sigma, 1.0))
    w = np.where(ok, prob, 0.0)
    W = np.bincount(parent, w, n_coarse)
    m1 = np.bincount(parent, w * m, n_coarse) / np.where(W > 0, W, 1)
    m2 = np.bincount(parent, w * (s ** 2 + m ** 2), n_coarse) / np.where(W > 0, W, 1)
    c_mu, c_sigma, c_norm = moments_to_parameters(m1, np.sqrt(np.maximum(m2 - m1 ** 2, 1e-12)))
    c_prob = np.bincount(parent, prob, n_coarse)
    coarse = ~fine_parent

    lev_f = np.full(keep_fine.sum(), FINE_ORDER)
    lev_c = np.full(coarse.sum(), COARSE_ORDER)
    uniq = np.concatenate([ah.level_ipix_to_uniq(lev_f, np.flatnonzero(keep_fine)),
                           ah.level_ipix_to_uniq(lev_c, np.flatnonzero(coarse))])
    area = np.concatenate([np.full(lev_f.size, ah.nside_to_pixel_area(2 ** FINE_ORDER).value),
                           np.full(lev_c.size, ah.nside_to_pixel_area(2 ** COARSE_ORDER).value)])
    p = np.concatenate([prob[keep_fine], c_prob[coarse]])
    tab = Table({"UNIQ": uniq, "PROBDENSITY": p / area,
                 "DISTMU": np.concatenate([mu[keep_fine], c_mu[coarse]]),
                 "DISTSIGMA": np.concatenate([sigma[keep_fine], c_sigma[coarse]]),
                 "DISTNORM": np.concatenate([norm[keep_fine], c_norm[coarse]])})
    tab.meta = {k: meta[k] for k in ("objid", "gps_time", "creator", "origin", "distmean", "diststd")
                if k in meta}
    tab.meta["objid"] = "GW170817"
    tab.meta["gps_time"] = meta.get("gps_time", TRIGGER_GPS)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_sky_map(str(out), tab, moc=True, overwrite=True)
    print(f"{out}: {len(tab)} pixels ({lev_f.size} at nside {2 ** FINE_ORDER}), prob {p.sum():.6f}")
    return out


def convert_pe(src: Path, out: Path) -> Path:
    import h5py
    from astropy.cosmology import Planck18, z_at_value
    import astropy.units as u

    with h5py.File(src, "r") as f:
        post = f["IMRPhenomPv2NRT_lowSpin_posterior"][()]
        prior = f["IMRPhenomPv2NRT_lowSpin_prior"][()]
    d = post["luminosity_distance_Mpc"]
    zg = np.linspace(1e-4, 0.1, 2000)
    z = np.interp(d, Planck18.luminosity_distance(zg).to_value(u.Mpc), zg)
    cols = {"ra": post["right_ascension"], "dec": post["declination"], "luminosity_distance": d,
            "redshift": z, "theta_jn": np.arccos(post["costheta_jn"]),
            "mass_1_source": post["m1_detector_frame_Msun"] / (1 + z),
            "mass_2_source": post["m2_detector_frame_Msun"] / (1 + z),
            "lambda_1": post["lambda1"], "lambda_2": post["lambda2"]}
    arr = np.zeros(d.size, dtype=[(k, "f8") for k in cols])
    for k, v in cols.items():
        arr[k] = v
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as g:
        grp = g.create_group(LABEL)
        grp.create_dataset("posterior_samples", data=arr)
        grp.create_dataset("priors/samples/luminosity_distance", data=prior["luminosity_distance_Mpc"])
        grp.create_dataset("priors/samples/theta_jn", data=np.arccos(prior["costheta_jn"]))
        grp.create_dataset("config_file/config/trigger-time", data=np.array([str(TRIGGER_GPS).encode()]))
        grp.create_dataset("meta_data/meta_data/approximant", data=np.array([b"IMRPhenomPv2NRT"]))
        g.attrs["source"] = URL_PE
    print(f"{out}: {d.size} samples")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download-dir", default=str(REPO / "scratchpad" / "study2_scan" / "downloads"))
    a = ap.parse_args()
    dl = Path(a.download_dir)
    coarsen_skymap(download(URL_SKYMAP, dl), paths.GW_SKYMAPS / "GW170817.fits")
    raw = convert_pe(download(URL_PE, dl), paths.GW_PE_RAW / "IGWN-GWTC1p0-GW170817_124104-lowSpin_converted.h5")
    out = gwpe.standardize(raw, "GW170817", waveform_label=LABEL, n_per_analysis=5000, seed=0, overwrite=True)
    t = gwpe.load_samples("GW170817")
    print(f"{out}: {len(t)} samples, d median {np.median(t['luminosity_distance']):.1f} Mpc, "
          f"theta_v median {np.median(t['theta_v']):.1f} deg")


if __name__ == "__main__":
    main()
