"""The table of interval exponentials (``interval_exponentials``, ``stokes_kernels(...,
exponentials=...)``) and viscosity cuts with overlapping ranges
(``NodeStructure(..., overlapping_cuts=True)``).

The exponentials of the whole intervals do not depend on the viscosity, so a table
computed once for a fixed radius and ``rho0`` must give the kernels of a solve without
it, for every formulation, with and without cuts, and the same derivatives with respect
to ``log eta`` and the cut radii. Cuts with overlapping ranges are the same discrete
model as cuts with disjoint ranges at the same radii, so the kernels must agree to
rounding, independent of the order of the cuts.

Fixture: the layout FJ3 of ``test_controls_cut`` (reduced ``t_prem``, 25 input nodes,
two cuts in disjoint ranges around the 5700 and 5970 km density pairs).
"""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import test_controls_cut as tcc  # noqa: E402

import stokesjx as sj  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:under TALA the kernels jump:RuntimeWarning")

OUTPUTS = ("geoid", "surface_topography", "cmb_topography", "surface_velocity")
LMAX = 10
# The table changes only the batch of the Pade call, so its kernels equal those of a
# solve without it to rounding (measured 0 to 6e-16 on a 290-node table, lmax 7 and 30).
TABLE_TOL = 1e-14
# Overlapping and disjoint ranges select the same intervals and the same sub-exponents;
# the solves differ in the batch shape of the Pade call only (measured below 1e-15).
OVERLAP_TOL = 1e-14
# Reverse-mode derivatives with and without the table: the same program up to the
# batch of the Pade call.
GRAD_TOL = 1e-12
# A vmap over the viscosity against single solves: other batch shapes in every stage
# (measured 1.0e-14).
VMAP_TOL = 1e-13


def _err(a, b) -> float:
    """Largest difference over all outputs, relative to the largest value of each output;
    an output that is zero in ``b`` (the surface velocity under no slip) counts its
    absolute difference."""
    errs = []
    for o in OUTPUTS:
        x, y = np.asarray(getattr(a, o)), np.asarray(getattr(b, o))
        scale = np.max(np.abs(y))
        errs.append(float(np.max(np.abs(x - y)) / (scale if scale > 0 else 1.0)))
    return max(errs)


@functools.lru_cache(maxsize=None)
def fj3():
    """``(cut profile of Layers, overlapping cut profile)`` of FJ3 at its construction radii."""
    L, B, eta = tcc.layers("FJ3", "cut")
    p = L(B, np.log(eta))
    return p, overlapping(p, np.asarray(p.cut_radius))


def overlapping(p, cut_radius):
    """The profile ``p`` with its cuts at ``cut_radius``, each with the range of the whole table."""
    r = np.asarray(p.radius)
    st = sj.NodeStructure.from_radius(r, consistent_core=p.core_mass is None,
                                      cuts=[(0, r.size - 1)] * len(cut_radius), overlapping_cuts=True)
    return sj.RadialProfile(r, p.rho0, p.eta, core_density=p.core_density, core_mass=p.core_mass,
                            outer_density=p.outer_density, surface_density=p.surface_density,
                            cut_radius=np.asarray(cut_radius, dtype=np.float64), structure=st)


@pytest.mark.parametrize("form", sorted(tcc.FORMS))
@pytest.mark.parametrize("cuts", ["none", "disjoint", "overlapping"])
def test_table_equals_direct(form, cuts):
    """E1: the kernels with the table equal the kernels without it."""
    p_cut, p_over = fj3()
    p = {"none": tcc.input_profile(True), "disjoint": p_cut, "overlapping": p_over}[cuts]
    cfg = sj.StokesConfig(lmax=LMAX, formulation=tcc.FORMS[form])
    table = sj.interval_exponentials(p, cfg)
    assert _err(sj.stokes_kernels(p, cfg, exponentials=table), sj.stokes_kernels(p, cfg)) < TABLE_TOL


@pytest.mark.parametrize("form", sorted(tcc.FORMS))
def test_overlapping_equals_disjoint(form):
    """E2: cuts with overlapping ranges give the kernels of the same cuts in disjoint
    ranges, also with the cuts in the opposite order."""
    p_cut, p_over = fj3()
    cfg = sj.StokesConfig(lmax=LMAX, formulation=tcc.FORMS[form])
    ref = sj.stokes_kernels(p_cut, cfg)
    assert _err(sj.stokes_kernels(p_over, cfg), ref) < OVERLAP_TOL
    flipped = overlapping(p_cut, np.asarray(p_cut.cut_radius)[::-1])
    assert _err(sj.stokes_kernels(flipped, cfg), ref) < OVERLAP_TOL


def test_two_cuts_in_one_interval():
    """E3: two cuts in one interval raise for a concrete cut radius and give NaN under a trace."""
    p_cut, _ = fj3()
    r = np.asarray(p_cut.radius)
    i = int(np.flatnonzero(np.diff(r) > 0)[3])
    both = np.array([r[i] + 0.25 * (r[i + 1] - r[i]), r[i] + 0.75 * (r[i + 1] - r[i])])
    p = overlapping(p_cut, both)
    cfg = sj.StokesConfig(lmax=LMAX)
    with pytest.raises(ValueError, match="lie in one interval"):
        sj.stokes_kernels(p, cfg)
    f = jax.jit(lambda c: sj.stokes_kernels(p.replace(cut_radius=c), cfg).geoid)
    assert np.all(np.isnan(np.asarray(f(jnp.asarray(both)))))
    apart = np.array([both[0], r[i + 1] + 0.5 * (r[i + 2] - r[i + 1])])
    assert np.all(np.isfinite(np.asarray(f(jnp.asarray(apart)))))


def test_overlap_needs_the_flag():
    """E4: without ``overlapping_cuts`` the structure still refuses overlapping ranges."""
    r = np.asarray(fj3()[0].radius)
    with pytest.raises(ValueError, match="must not overlap"):
        sj.NodeStructure.from_radius(r, consistent_core=False, cuts=[(0, r.size - 1)] * 2)


def test_table_of_another_build_is_refused():
    """E5: a table of another configuration, structure or rho0 raises."""
    p_cut, p_over = fj3()
    cfg = sj.StokesConfig(lmax=LMAX)
    table = sj.interval_exponentials(p_over, cfg)
    with pytest.raises(ValueError, match="another node structure"):
        sj.stokes_kernels(p_over, sj.StokesConfig(lmax=LMAX + 1), exponentials=table)
    with pytest.raises(ValueError, match="another node structure"):
        sj.stokes_kernels(p_cut, cfg, exponentials=table)
    with pytest.raises(ValueError, match="another rho0"):
        sj.stokes_kernels(p_over.replace(rho0=np.asarray(p_over.rho0) * 1.001), cfg, exponentials=table)
    with pytest.raises(TypeError, match="IntervalExponentials"):
        sj.stokes_kernels(p_over, cfg, exponentials=(table.steps, table.inverse_steps))


@pytest.mark.parametrize("form", ["default", "tala"])
def test_gradient_with_table(form):
    """E6: the reverse-mode derivative of a misfit with respect to ``log eta`` and the cut
    radii is the same with and without the table."""
    _, p = fj3()
    cfg = sj.StokesConfig(lmax=LMAX, formulation=tcc.FORMS[form])
    table = sj.interval_exponentials(p, cfg)
    w = np.random.default_rng(1).normal(size=np.shape(p.eta)[0])

    def misfit(log_eta, cut, tab):
        q = p.replace(eta=jnp.exp(log_eta), cut_radius=cut)
        K = sj.stokes_kernels(q, cfg, exponentials=tab)
        return jnp.sum((K.geoid @ w) ** 2) + jnp.sum((K.surface_topography @ w) ** 2)

    x = (jnp.log(jnp.asarray(p.eta)), jnp.asarray(p.cut_radius))
    g_tab = jax.grad(misfit, argnums=(0, 1))(*x, table)
    g_ref = jax.grad(misfit, argnums=(0, 1))(*x, None)
    for a, b in zip(g_tab, g_ref):
        assert float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b))) < GRAD_TOL


def test_vmap_and_no_retrace_with_table():
    """E7: a vmap over the viscosity with one shared table equals the single solves, and a
    second call with new values does not trace again."""
    _, p = fj3()
    cfg = sj.StokesConfig(lmax=LMAX)
    table = sj.interval_exponentials(p, cfg)
    f = jax.jit(lambda eta, cut, tab: sj.stokes_kernels(p.replace(eta=eta, cut_radius=cut), cfg,
                                                       exponentials=tab).geoid)
    rng = np.random.default_rng(2)
    eta = np.asarray(p.eta)[None, :] * np.exp(rng.normal(size=(3, 1)))
    cut = np.repeat(np.asarray(p.cut_radius)[None, :], 3, axis=0)
    batch = jax.vmap(f, in_axes=(0, 0, None))(eta, cut, table)
    for k in range(3):
        one = f(eta[k], cut[k], table)
        assert float(jnp.max(jnp.abs(batch[k] - one)) / jnp.max(jnp.abs(one))) < VMAP_TOL
    assert f._cache_size() == 1
