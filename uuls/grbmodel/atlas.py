"""Light-curve models: the ratio of the band luminosity at (theta_v, t') to the on-axis anchor.

    model.anchor_ratio(theta_v_deg (n,), t_rest_s (n_t,) or (n, n_t), jets) -> (n, n_t)
        = L_band(theta_v, t') / L_band(0, t_a)    (both rest frame, 0.3-1 TeV, t_a = anchor_time_s)
    model.describe() -> dict                       (cache key)

`jets` is a recipe point: dict of scalars or (n,) arrays (theta_c, Gamma_c, beta1, beta2, p,
E_gamma_iso, eta_gamma, n_ism; missing ones from recipe.BENCHMARK). Multiply by L_TeV_11h for
erg/s (amplitude factorisation: L_TeV_11h, dlogLX, log10_R never enter the ratio).

Direct: the element integral (offaxis.relative_light_curve) per jet. Reference, ~1 s per angle.

Atlas: log10 R(theta_v, tau; theta_c, Gamma_c, beta2) tabulated once, tau = t'/t_dec,core and
    R = rel(theta_v, tau t_dec,core) / rel(0, t_dec,core),
computed at a reference (E_k_iso, n). Time-scale factorisation (offaxis docstring): R does not
depend on E_k_iso or n, so anchor_ratio = R(theta_v, t'/t_dec) / R(0, t_a/t_dec) with t_dec from
recipe.derive; E_gamma_iso, eta_gamma, n_ism need no axis. Fixed in the atlas: beta1 (refused if
different) and the structure. p sets the spectrum exactly and enters the light curve through the Doppler
weight a^(2+p): the default atlas SLIM_P has a p axis (2.0, 2.2, 2.4; extrapolated linearly to 1.8-2.6); an atlas without one (SLIM, p = 2.2)
ignores the jets' p in the light curve. Multilinear interpolation in (log theta_c, log Gamma_c, beta2[, p],
theta_v, log tau); in tau the edge segments are extrapolated (exact at early tau, where every element still
coasts and the light curve is a pure t^beta1 power law); the other axes refuse points outside the nodes.

Interpolation in theta_c (study 3, docs/study3_design.md Sec. 6.3), `AtlasSpec.interp`:
  "angle" (default; study 2): multilinear in log theta_c as above.
  "x": the off-axis flux depends steeply on x = theta_v / theta_c (the jet is close to self-similar in it),
       so between two theta_c nodes a < theta_c < b the table is read at theta_v' = x theta_node at
       each node (clamped to the node range, 90 deg) and the two values are interpolated linearly in
       log theta_c; Gamma_c, beta2, p, tau as before. On a node the two modes agree. Every decision
       taken here is a conservative one: no extrapolation in theta_c, clamping rather than
       extrapolating beyond 90 deg (the light curve there is the 90 deg one).
`DENSE` is the 47-node theta_c spec of the design (3 deg x 10^(k/36), k = -6..40); its nodes beyond
the slim ones are built only if the "x" interpolation of the slim atlas fails its tolerance
(studies/3_bayesian/2_dense_atlas.ipynb); until then `SLIM_P_X` (the slim nodes, interp "x") is used.

Each node (theta_c, Gamma_c, beta2, p) is one cached entry ("grb_atlas_node"), built by
`build_node` (scripts/build_atlas.py, one HTCondor job per node).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Protocol

import numpy as np

from .. import cache
from . import offaxis, recipe
from .structure import Structure

VERSION = 1   # bump when a node's content would change for the same parameters
INTERP_MODES = ("angle", "x")


def _r(x):
    """Round to 12 significant digits. Grids built with exp/log/pow differ in the last bits between
    CPUs, and cache keys hash the exact floats; rounding makes the keys the same on every host."""
    return tuple(float(f"{v:.12g}") for v in np.atleast_1d(np.asarray(x, dtype=float)))


class LightCurveModel(Protocol):
    def anchor_ratio(self, theta_v_deg, t_rest_s, jets: dict) -> np.ndarray: ...
    def describe(self) -> dict: ...


def _broadcast(theta_v_deg, t_rest_s, jets):
    theta_v = np.atleast_1d(np.asarray(theta_v_deg, dtype=float))
    n = theta_v.size
    t = np.asarray(t_rest_s, dtype=float)
    t = np.broadcast_to(t if t.ndim == 2 else t[None, :], (n, t.shape[-1]))
    q = recipe.derive(jets)
    q = {k: np.broadcast_to(np.asarray(v, dtype=float), (n,)) for k, v in q.items()}
    return theta_v, t, q


@dataclass
class Direct:
    """The element integral evaluated for every jet (reference). Same arguments as
    offaxis.relative_light_curve; anchor_time_s: t_a (rest frame, s)."""
    structure: Structure = field(default_factory=Structure)
    anchor_time_s: float = recipe.T_ANCHOR_S
    n_alpha: int = offaxis.N_ALPHA
    n_psi: int = offaxis.N_PSI
    cut_offset_deg: float = 0.0

    def _kw(self):
        return {"n_alpha": self.n_alpha, "n_psi": self.n_psi, "cut_offset_deg": self.cut_offset_deg}

    def shape(self, q, i) -> offaxis.JetShape:
        return offaxis.JetShape(q["theta_c"][i], q["Gamma_c"][i], q["beta1"][i], q["beta2"][i],
                                q["p"][i], q["E_k_iso"][i], q["n_ism"][i])

    def anchor_ratio(self, theta_v_deg, t_rest_s, jets) -> np.ndarray:
        theta_v, t, q = _broadcast(theta_v_deg, t_rest_s, jets)
        out = np.empty(t.shape)
        for i in range(theta_v.size):
            out[i] = offaxis.anchored_light_curve(self.shape(q, i), theta_v[i], t[i], self.structure,
                                                  self.anchor_time_s, **self._kw())
        return out

    def describe(self) -> dict:
        return {"model": "direct", "structure": self.structure.describe(),
                "anchor_time_s": self.anchor_time_s, **self._kw()}


# --- atlas ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class AtlasSpec:
    """Node grids and fixed settings of an atlas. Tuples so the spec is hashable.

    p: a float (no p axis: the light curve is computed at that p and p is ignored when reading) or
    a tuple of nodes (p axis, interpolated linearly). A node at a given p has the same cache key in
    both forms, so the p = 2.2 nodes of SLIM are reused by SLIM_P."""
    name: str
    theta_c: tuple
    Gamma_c: tuple
    beta2: tuple
    theta_v: tuple
    tau: tuple
    structure: Structure = field(default_factory=Structure)
    beta1: float = recipe.BETA1_MEAN
    p: float | tuple = recipe.PHOTON_INDEX_MEAN
    ek_ref_erg: float = recipe.BENCHMARK["E_gamma_iso"] * (1 - recipe.ETA_GAMMA) / recipe.ETA_GAMMA
    n_ref_cm3: float = recipe.N_ISM_CM3
    n_alpha: int = offaxis.N_ALPHA
    n_psi: int = offaxis.N_PSI
    interp: str = "angle"       # theta_c interpolation: "angle" (study 2) | "x" (theta_v / theta_c, study 3)

    def __post_init__(self):
        if self.interp not in INTERP_MODES:
            raise ValueError(f"interp must be one of {INTERP_MODES}, got {self.interp!r}")

    @property
    def has_p_axis(self) -> bool:
        return isinstance(self.p, (tuple, list))

    @property
    def p_nodes(self) -> tuple:
        return tuple(self.p) if self.has_p_axis else (float(self.p),)

    def nodes(self) -> list[tuple]:
        """[(index, theta_c, Gamma_c, beta2, p)], theta_c slowest, p fastest."""
        out = []
        for a in self.theta_c:
            for g in self.Gamma_c:
                for b in self.beta2:
                    for q in self.p_nodes:
                        out.append((len(out), a, g, b, q))
        return out

    def node_params(self, theta_c, Gamma_c, beta2, p=None) -> dict:
        p = self.p_nodes[0] if p is None else p
        return {"version": VERSION, "theta_c": _r(theta_c)[0], "Gamma_c": _r(Gamma_c)[0],
                "beta2": _r(beta2)[0], "theta_v": np.asarray(_r(self.theta_v)),
                "tau": np.asarray(_r(self.tau)), "structure": self.structure.describe(),
                "beta1": self.beta1, "p": _r(p)[0], "ek_ref_erg": self.ek_ref_erg,
                "n_ref_cm3": self.n_ref_cm3, "n_alpha": self.n_alpha, "n_psi": self.n_psi}

    def describe(self) -> dict:
        d = asdict(self)
        d["structure"] = self.structure.describe()
        if self.interp == "angle":      # study-2 cache keys do not change
            del d["interp"]
        return d

    @property
    def shape(self) -> tuple:
        """(theta_c, Gamma_c, beta2[, p], theta_v, tau)."""
        p = (len(self.p_nodes),) if self.has_p_axis else ()
        return (len(self.theta_c), len(self.Gamma_c), len(self.beta2), *p, len(self.theta_v), len(self.tau))


def _theta_v_nodes():
    return _r(np.concatenate([np.arange(0.0, 61.0, 1.0), np.arange(62.5, 90.01, 2.5)]))


TAU_NODES = _r(10.0 ** (np.arange(-48, 193) / 24.0))     # 1e-2 to 1e8, 24 per decade

# Slim first version (docs/study2_design.md Sec. 3.2): theta_c only at the 10 scan values. beta2
# nodes span the truncated prior [-3, -0.5] (7 nodes, step 0.417; the design's -2.9..-0.5 would
# need extrapolation at -3). SLIM: p = 2.2 only. SLIM_P (owner decision 2026-11-25, the default):
# the same with a p axis at 2.0, 2.2, 2.4 (the light curve's p-dependence reaches 0.3 dex at 90 deg).
SLIM = AtlasSpec(
    name="slim",
    theta_c=_r(np.geomspace(3.0, 30.0, 10)),
    Gamma_c=_r(10.0 ** np.arange(1.7, 2.91, 0.2)),
    beta2=_r(np.linspace(-3.0, -0.5, 7)),
    theta_v=_theta_v_nodes(),
    tau=TAU_NODES,
)
SLIM_P = replace(SLIM, name="slim_p", p=(2.0, 2.2, 2.4))
SLIM_P_X = replace(SLIM_P, name="slim_p_x", interp="x")
# Dense theta_c nodes (design Sec. 6.3): 47 nodes at 1/36 dex, a superset of the slim nodes (every fourth).
DENSE = replace(SLIM_P, name="dense", theta_c=_r(3.0 * 10.0 ** (np.arange(-6, 41) / 36.0)), interp="x")
SPECS = {"slim": SLIM, "slim_p": SLIM_P, "slim_p_x": SLIM_P_X, "dense": DENSE}
P_EXTRAPOLATE = 0.2      # p up to 0.2 beyond the p nodes is extrapolated linearly (log R is close to linear in p)
DEFAULT_SPEC = SLIM_P


def compute_node(spec: AtlasSpec, theta_c, Gamma_c, beta2, p=None) -> np.ndarray:
    """log10 R(theta_v, tau) at one node, (n_theta_v, n_tau) float32 (floored at 1e-300 before the log)."""
    p = spec.p_nodes[0] if p is None else p
    shape = offaxis.JetShape(float(theta_c), float(Gamma_c), spec.beta1, float(beta2), float(p),
                             spec.ek_ref_erg, spec.n_ref_cm3)
    t_dec = shape.t_dec_core_s
    t = np.asarray(spec.tau) * t_dec
    kw = {"n_alpha": spec.n_alpha, "n_psi": spec.n_psi}
    ref = offaxis.relative_light_curve(shape, 0.0, np.array([t_dec]), spec.structure, **kw)[0]
    out = np.empty((len(spec.theta_v), t.size), dtype=np.float32)
    for k, th in enumerate(spec.theta_v):
        r = offaxis.relative_light_curve(shape, th, t, spec.structure, **kw) / ref
        out[k] = np.log10(np.maximum(r, 1e-300))
    return out


_NODE_FILE = "log10_R.npy"


def node_dir(spec: AtlasSpec, theta_c, Gamma_c, beta2, p=None, root=None):
    return cache.cache_dir("grb_atlas_node", spec.node_params(theta_c, Gamma_c, beta2, p), root=root)


def build_node(spec: AtlasSpec, index: int, root=None, verbose: bool = False) -> np.ndarray:
    """Compute (or read) node `index` of spec.nodes(); cached."""
    _, a, g, b, q = spec.nodes()[index]
    folder = node_dir(spec, a, g, b, q, root=root)
    f = folder / _NODE_FILE
    if cache.is_done(folder):
        return np.load(f)
    if verbose:
        print(f"node {index}: theta_c={a:.3g} Gamma_c={g:.3g} beta2={b:.3g} p={q:.3g} -> {folder}", flush=True)
    arr = compute_node(spec, a, g, b, q)
    tmp = folder / (_NODE_FILE + ".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(f)
    cache.mark_done(folder)
    return arr


def status(spec: AtlasSpec, root=None) -> np.ndarray:
    """(n_nodes,) bool, node done."""
    return np.array([cache.is_done(node_dir(spec, a, g, b, q, root=root)) for _, a, g, b, q in spec.nodes()])


class Atlas:
    """Interpolated atlas (LightCurveModel). Atlas.load(spec) reads every node from the cache
    (raises listing missing nodes unless allow_missing, which fills them with NaN). With a p axis
    the jets' p is interpolated (extrapolated up to P_EXTRAPOLATE beyond the nodes); without one p is ignored."""

    def __init__(self, spec: AtlasSpec, table: np.ndarray, anchor_time_s: float = recipe.T_ANCHOR_S):
        from scipy.interpolate import RegularGridInterpolator

        self.spec = spec
        self.table = table
        self.anchor_time_s = float(anchor_time_s)
        p_axis = (np.asarray(spec.p_nodes, float),) if spec.has_p_axis else ()
        self.axes = (np.log10(spec.theta_c), np.log10(spec.Gamma_c), np.asarray(spec.beta2, float), *p_axis,
                     np.asarray(spec.theta_v, float), np.log10(spec.tau))
        self._interp = RegularGridInterpolator(self.axes, table, method="linear", bounds_error=False,
                                               fill_value=None)

    @classmethod
    def load(cls, spec: AtlasSpec | str | None = None, root=None, allow_missing: bool = False,
             anchor_time_s: float = recipe.T_ANCHOR_S) -> "Atlas":
        """spec: an AtlasSpec, a name in SPECS, or None (DEFAULT_SPEC)."""
        spec = DEFAULT_SPEC if spec is None else (SPECS[spec] if isinstance(spec, str) else spec)
        table = np.full(spec.shape, np.nan, dtype=np.float32)
        missing = []
        for i, a, g, b, q in spec.nodes():
            folder = node_dir(spec, a, g, b, q, root=root)
            if cache.is_done(folder):
                table[np.unravel_index(i, spec.shape[:-2])] = np.load(folder / _NODE_FILE)
            else:
                missing.append(i)
        if missing and not allow_missing:
            raise FileNotFoundError(f"atlas {spec.name}: {len(missing)} of {len(spec.nodes())} nodes "
                                    f"missing (first: {missing[:10]}); run scripts/build_atlas.py --spec {spec.name}")
        return cls(spec, table, anchor_time_s)

    def _check(self, q, theta_v):
        s = self.spec
        if not np.allclose(q["beta1"], s.beta1):
            raise ValueError(f"atlas {s.name} has beta1 = {s.beta1} only")
        checks = [("theta_c", q["theta_c"], s.theta_c), ("Gamma_c", q["Gamma_c"], s.Gamma_c),
                  ("beta2", q["beta2"], s.beta2), ("theta_v", theta_v, s.theta_v)]
        if s.has_p_axis:   # p is extrapolated linearly up to P_EXTRAPOLATE beyond the nodes
            checks.append(("p", q["p"], (s.p_nodes[0] - P_EXTRAPOLATE, s.p_nodes[-1] + P_EXTRAPOLATE)))
        for name, vals, nodes in checks:
            lo, hi = min(nodes), max(nodes)
            tol = 1e-9 * max(abs(lo), abs(hi))
            if np.any(vals < lo - tol) or np.any(vals > hi + tol):
                raise ValueError(f"atlas {s.name}: {name} outside the nodes [{lo:.4g}, {hi:.4g}] "
                                 f"(got {np.min(vals):.4g} to {np.max(vals):.4g})")

    def _eval(self, log_theta_c, theta_v, tau, q) -> np.ndarray:
        """Multilinear table value at (log10 theta_c (n,), theta_v (n,), tau (n, n_t), jets q) -> (n, n_t)."""
        n, n_t = tau.shape
        cols = [np.asarray(log_theta_c, float), np.log10(q["Gamma_c"]), q["beta2"]]
        if self.spec.has_p_axis:
            cols.append(q["p"])
        cols.append(theta_v)
        d = len(self.axes)
        k_p = 3 if self.spec.has_p_axis else -1
        pts = np.empty((n, n_t, d))
        for k, c in enumerate(cols):
            c = np.asarray(c, float)
            if k != k_p:                 # edge rounding; p is extrapolated
                c = np.clip(c, self.axes[k][0], self.axes[k][-1])
            pts[..., k] = c[:, None]
        pts[..., d - 1] = np.log10(tau)
        return self._interp(pts.reshape(-1, d)).reshape(n, n_t)

    def log10_R(self, theta_v, tau, q) -> np.ndarray:
        """Interpolated log10 R at theta_v (n,), tau (n, n_t), jets q ((n,) arrays) -> (n, n_t).
        theta_c as the spec's `interp` says (module docstring)."""
        log_tc = np.log10(q["theta_c"])
        nodes = self.axes[0]
        if self.spec.interp == "angle" or nodes.size < 2:
            return self._eval(log_tc, theta_v, tau, q)
        lt = np.clip(log_tc, nodes[0], nodes[-1])
        a = np.clip(np.searchsorted(nodes, lt, side="right") - 1, 0, nodes.size - 2)
        w = np.clip((lt - nodes[a]) / (nodes[a + 1] - nodes[a]), 0.0, 1.0)
        x = np.asarray(theta_v, float) / q["theta_c"]
        tv_max = self.axes[-2][-1]
        out = 0.0
        for off, wt in ((0, 1.0 - w), (1, w)):
            node = nodes[a + off]
            tv = np.clip(x * 10.0 ** node, 0.0, tv_max)
            out = out + wt[:, None] * self._eval(node, tv, tau, q)
        return out

    def anchor_ratio(self, theta_v_deg, t_rest_s, jets) -> np.ndarray:
        theta_v, t, q = _broadcast(theta_v_deg, t_rest_s, jets)
        self._check(q, theta_v)
        t_dec = q["t_dec_core_s"]
        num = self.log10_R(theta_v, t / t_dec[:, None], q)
        den = self.log10_R(np.zeros_like(theta_v), (self.anchor_time_s / t_dec)[:, None], q)
        return 10.0 ** (num - den)

    def describe(self) -> dict:
        return {"model": "atlas", "spec": self.spec.describe(), "anchor_time_s": self.anchor_time_s,
                "version": VERSION}
