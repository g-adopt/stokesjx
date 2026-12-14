"""The velocity inside the mantle (``stokes_kernels(..., velocity_nodes=...)``,
``Kernels.horizontal_velocity`` and ``Kernels.radial_velocity``).

The velocity at an output node is a row of the state at that node, carried by the two
sweeps through the triangular factors as the surface and CMB rows
(``propagate.interior_sweeps``). The references:

- I1: the analytical delta-forcing solutions of Kramer, Davies and Wilson (2021, package
  ``assess``): isoviscous, incompressible, NO_SELF_GRAVITY, uniform ``g``, free slip and
  no slip, at interior radii on both sides of the source and at the source.
- I2: the mpmath oracle (``reference_mpmath.solve_state``, the state at every node by
  propagation from the CMB) under TALA with self-gravity on the reduced PREM table with
  layered viscosity and density jumps at pairs; and the cut oracle of
  ``reference_cut`` (the step of a cut interval replaced by its two exact sub-steps) for
  the cut layout FJ3 of ``test_controls_cut``.
- I3: at the surface node the horizontal velocity equals ``surface_velocity``, the radial
  velocity is zero at both boundaries, and the four kernels do not change with the
  option, for five formulations with overlapping cuts and the table of interval
  exponentials.
- I4: ``fields.apply`` and ``Layers.fields``; I5: ``jit``, ``vmap`` and ``jax.grad`` with
  respect to ``log eta`` and the cut radii; I6: the refusals of the static output nodes.
- I7: the configuration of reckless (cuts with overlapping ranges, one of them in an interval of
  uniform viscosity, and the table of interval exponentials) against the cut oracle; I8: the mass
  balance between ``u_r`` and ``u_t`` on a 290-node table of that configuration.
"""

from __future__ import annotations

import functools
import math
import warnings

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

import cases  # noqa: E402
import reference_cut as rc  # noqa: E402
import test_controls_cut as tcc  # noqa: E402
from adapters import profile_from_table  # noqa: E402

import stokesjx as sj  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:under TALA the kernels jump:RuntimeWarning")

# The package against assess, e_l over the sources and the output nodes. assess solves a
# 4x4 float64 system per solution; the surface kernels of test_assess.py meet 1e-12. The
# interior velocity measured 6.1e-15 (free slip) and 9.3e-14 (no slip, l = 2). Cause: the
# float64 coefficients of assess and the rounding of the sweeps.
ASSESS_TOL = 1e-12
# The package against the mpmath oracle (exact steps at 30 or more digits): the
# ORACLE_TOL of test_controls_cut. Measured 1.5e-15 to 3.8e-15 on the reduced PREM table
# and on FJ3, under TALA and FULL.
ORACLE_TOL = 1e-12
# The output at the surface node against surface_velocity: the same row carried through
# the same triangular factors in a carry of another shape. Measured 1.4e-16 to 2.6e-16.
SURFACE_TOL = 1e-14
# u_r at the surface and at the CMB node, relative to the largest |u_r| of the degree:
# zero by the boundary conditions, so only the rounding of the rows remains (measured
# below 1.2e-31).
BOUNDARY_UR_TOL = 1e-13
# The four kernels with and without the option: the same sweeps and node solve with
# extra carried rows (measured equal bit for bit).
SAME_TOL = 1e-15
# jvp against the reverse-mode gradient along one direction (plain AD, no custom rule).
DOT_RTOL = 1e-12
# Reverse-mode gradient against a central difference of step 1e-4 in log eta: the
# truncation error is about 1e-8 relative.
FD_RTOL = 1e-6
FD_STEP = 1e-4
# The mass balance d(rho0 r^2 u_r)/dr = sqrt(L) rho0 r (u_t sqrt(L)) integrated from the CMB by the
# trapezoid rule on a 10 km table: the trapezoid error at the kinks of u_t (viscosity jumps up to
# 3.5 decades), measured 5.4e-4 (TALA) and 6.1e-4 (incompressible) of the largest value. The
# velocity of the neighbouring node in place of the right one misses by 4.6e-2 (negative control).
MASS_TOL = 2e-3
MASS_NEG_MIN = 1e-2
# A vmap over the viscosity against single solves: other batch shapes in every stage
# (the VMAP_TOL of test_interval_exponentials).
VMAP_TOL = 1e-13

ASSESS_DEGREES = (2, 4, 8, 16)
ASSESS_SOURCES = (1, 10, 25, 40, 49)
ASSESS_NODES = (0, 1, 10, 24, 25, 26, 39, 49, 50)
THETA = 0.6


def _el(actual, reference) -> float:
    """``max |a - r| / max |r|`` of two arrays."""
    a, r = np.asarray(actual), np.asarray(reference)
    return float(np.max(np.abs(a - r)) / np.max(np.abs(r)))


# ---------------------------------------------------------------------------
# I1: assess.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bc", ["free_slip", "no_slip"])
def test_i1_assess(bc):
    """I1: ``u_theta(r_k) / dY/dtheta sqrt(L)`` and ``u_r(r_k) / Y`` of the assess solutions
    on the shell of the G-ADOPT benchmark (``R = 2.22``, ``r_c = 1.22``, ``nu = 1``, ``g =
    1``, 51 nodes), for the sources {1, 10, 25, 40, 49} and the output nodes {0, 1, 10, 24,
    25, 26, 39, 49, 50}: the solution above the sheet for ``r_k >= r_j``, below it for
    ``r_k < r_j`` (the velocity does not jump at the sheet)."""
    assess = pytest.importorskip("assess")
    cls = assess.SphericalStokesSolutionDeltaFreeSlip if bc == "free_slip" else \
        assess.SphericalStokesSolutionDeltaZeroSlip
    r = np.linspace(1.22, 2.22, 51)
    p = sj.RadialProfile(r, np.ones_like(r), np.ones_like(r), core_density=0.0, outer_density=0.0)
    boundary = sj.FreeSlip() if bc == "free_slip" else sj.NoSlip()
    form = sj.Formulation(gravity=sj.GravityModel.NO_SELF_GRAVITY, background=sj.Uniform(1.0),
                          surface=boundary, cmb=boundary)
    K = sj.stokes_kernels(p, sj.StokesConfig(lmax=max(ASSESS_DEGREES), formulation=form),
                          velocity_nodes=ASSESS_NODES)
    assert K.velocity_nodes == ASSESS_NODES
    assert K.horizontal_velocity.shape == (len(ASSESS_NODES), len(K.degrees), r.size)
    worst = 0.0
    for l in ASSESS_DEGREES:
        y, dy = assess.Y(l, 0, THETA, 0), assess.dYdtheta(l, 0, THETA, 0)
        ref_h = np.zeros((len(ASSESS_NODES), len(ASSESS_SOURCES)))
        ref_r = np.zeros_like(ref_h)
        for b, j in enumerate(ASSESS_SOURCES):
            up = cls(l, 0, +1, Rp=2.22, Rm=1.22, rp=r[j], nu=1.0, g=1.0)
            lo = cls(l, 0, -1, Rp=2.22, Rm=1.22, rp=r[j], nu=1.0, g=1.0)
            for q, k in enumerate(ASSESS_NODES):
                sol = up if r[k] >= r[j] else lo
                ref_h[q, b] = sol.u_theta(r[k], THETA, 0) / dy * math.sqrt(l * (l + 1))
                ref_r[q, b] = sol.u_r(r[k], THETA, 0) / y
        row = K.row(l)
        h = np.asarray(K.horizontal_velocity)[:, row, list(ASSESS_SOURCES)]
        v = np.asarray(K.radial_velocity)[:, row, list(ASSESS_SOURCES)]
        e = max(_el(h, ref_h), _el(v, ref_r))
        print(f"{bc} l = {l}: {e:.2e}")
        worst = max(worst, e)
    assert worst <= ASSESS_TOL


# ---------------------------------------------------------------------------
# I2: the mpmath oracle under TALA with layered viscosity.
# ---------------------------------------------------------------------------


def _oracle_velocity(model_of, table, physics, degrees, n_nodes):
    """``{l: (u_t sqrt(L), u_r)}``, each ``(n_nodes, n_nodes)`` (output node, source), from
    the oracle states at every node. ``model_of(l)`` returns the oracle model of degree
    ``l`` at its working precision (entered by the caller's ``workdps``)."""
    import mpmath as mp
    import reference_mpmath as ro
    out = {}
    for l in degrees:
        dps = ro.required_dps(l, table.radius[0], table.radius[-1])
        h = np.zeros((n_nodes, n_nodes))
        v = np.zeros_like(h)
        with mp.workdps(dps):
            m = model_of(l)
            frame = ro._frame_for(table, physics, l)
            for j in range(n_nodes):
                sol = ro._solve_local(m, j, frame)
                # The oracle state at node k is y(r_k-), below a sheet at k; the velocity
                # does not jump there.
                y = ro._states_at_nodes(m, sol["yc"], j, range(n_nodes))
                for k in range(n_nodes):
                    h[k, j] = float(y[k][1] * mp.sqrt(l * (l + 1)))
                    v[k, j] = float(y[k][0])
        out[l] = (h, v)
    return out


ORACLE_DEGREES = (1, 2, 5)


def test_i2_oracle_tala_layers():
    """I2a: the reduced PREM table (25 nodes, density pairs at 100, 220, 400 and 670 km,
    the hager4 viscosity layers), TALA with self-gravity and hydrostatic gravity, a split
    core (centre-of-mass frame at ``l = 1``): every node an output node, every source,
    against the oracle states."""
    import reference_mpmath as ro
    table = cases.t_prem(reduced=True)
    physics = ro.Physics(compressible=True)
    p = profile_from_table(table)
    n = int(np.shape(p.radius)[0])
    K = sj.stokes_kernels(p, sj.StokesConfig(lmax=max(ORACLE_DEGREES), formulation=sj.Formulation(compressible=True)),
                          velocity_nodes=tuple(range(n)))
    ref = _oracle_velocity(lambda l: ro._model(table, physics, ro.Discretisation(), l)[0], table, physics,
                           ORACLE_DEGREES, n)
    worst = 0.0
    for l in ORACLE_DEGREES:
        row = K.row(l)
        e = max(_el(np.asarray(K.horizontal_velocity)[:, row], ref[l][0]),
                _el(np.asarray(K.radial_velocity)[:, row], ref[l][1]))
        print(f"l = {l}: {e:.2e}")
        worst = max(worst, e)
    assert worst <= ORACLE_TOL


@pytest.mark.parametrize("form_name", ["tala", "default"])
def test_i2_oracle_cuts(form_name):
    """I2b: the cut layout FJ3 (two viscosity cuts strictly between nodes, each in a range
    that holds a density pair; viscosities 1e22, 1e21, 3e20, 1e22 Pa s) at its
    construction radii, against the cut oracle of ``reference_cut`` (the only reference of
    TALA with self-gravity and a cut between nodes)."""
    import reference_mpmath as ro
    L, B, eta = tcc.layers("FJ3")
    q = L(B, np.log(eta))
    n = int(np.shape(q.radius)[0])
    assert np.array_equal(np.asarray(q.radius), np.asarray(L.input_profile.radius))   # no inserted node
    K = sj.stokes_kernels(q, sj.StokesConfig(lmax=max(ORACLE_DEGREES), formulation=tcc.FORMS[form_name]),
                          velocity_nodes=tuple(range(n)))
    T0, cuts = rc.cut_table(tcc.ref_input("FJ3"), B, eta, tcc.cut_index("FJ3"))
    table, physics = rc.as_node_table(T0), tcc.physics(form_name)
    CutModel = rc._cut_model_class()
    cuts = tuple((int(i), repr(float(c))) for i, c in cuts)
    ref = _oracle_velocity(lambda l: CutModel(table, physics, ro.Discretisation(), l, cuts), table, physics,
                           ORACLE_DEGREES, n)
    worst = 0.0
    for l in ORACLE_DEGREES:
        row = K.row(l)
        e = max(_el(np.asarray(K.horizontal_velocity)[:, row], ref[l][0]),
                _el(np.asarray(K.radial_velocity)[:, row], ref[l][1]))
        print(f"{form_name} l = {l}: {e:.2e}")
        worst = max(worst, e)
    assert worst <= ORACLE_TOL


# ---------------------------------------------------------------------------
# I3: the surface node, the boundaries and the unchanged kernels.
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def overlapping_fj3():
    """The FJ3 profile with three cuts whose ranges are the whole table (two at the FJ3
    radii, one in an interval of uniform viscosity), as the reckless forward model uses
    them."""
    L, B, eta = tcc.layers("FJ3")
    p = L(B, np.log(eta))
    r = np.asarray(p.radius)
    cut = np.concatenate([np.asarray(p.cut_radius), [0.5 * (r[2] + r[3])]])
    st = sj.NodeStructure.from_radius(r, consistent_core=p.core_mass is None, cuts=[(0, r.size - 1)] * cut.size,
                                      overlapping_cuts=True)
    return sj.RadialProfile(r, p.rho0, p.eta, core_density=p.core_density, core_mass=p.core_mass,
                            outer_density=p.outer_density, surface_density=p.surface_density,
                            cut_radius=cut, structure=st)


@pytest.mark.parametrize("form_name", sorted(tcc.FORMS))
def test_i3_surface_node_and_unchanged_kernels(form_name):
    """I3: with overlapping cuts and the table of interval exponentials, the output at the
    surface node (index ``-1``) equals ``surface_velocity``; ``u_r`` is zero at the CMB and
    surface nodes; the four kernels and ``degree_one_imbalance`` equal those of the call
    without the option. Under no slip at the surface the horizontal velocity of the
    surface node is an exact zero, and the interior values are not."""
    p = overlapping_fj3()
    cfg = sj.StokesConfig(lmax=6, formulation=tcc.FORMS[form_name])
    table = sj.interval_exponentials(p, cfg)
    n = int(np.shape(p.radius)[0])
    nodes = (0, 7, 15, n - 2, -1)
    K = sj.stokes_kernels(p, cfg, exponentials=table, velocity_nodes=nodes)
    K0 = sj.stokes_kernels(p, cfg, exponentials=table)
    assert K.velocity_nodes == (0, 7, 15, n - 2, n - 1)
    assert K0.velocity_nodes is None and K0.horizontal_velocity is None and K0.radial_velocity is None
    h, v, s = np.asarray(K.horizontal_velocity), np.asarray(K.radial_velocity), np.asarray(K0.surface_velocity)
    if np.max(np.abs(s)) == 0:
        assert np.all(h[-1] == 0) and np.max(np.abs(h[1:-1])) > 0
    else:
        assert _el(h[-1], s) <= SURFACE_TOL
    for row in range(len(K.degrees)):
        scale = np.max(np.abs(v[:, row]))
        assert np.max(np.abs(v[[0, -1], row])) <= BOUNDARY_UR_TOL * scale
    for o in ("geoid", "surface_topography", "cmb_topography", "surface_velocity", "degree_one_imbalance"):
        a, b = getattr(K, o), getattr(K0, o)
        if b is None:
            assert a is None
            continue
        a, b = np.asarray(a), np.asarray(b)
        scale = np.max(np.abs(b))
        assert np.max(np.abs(a - b)) <= SAME_TOL * (scale if scale > 0 else 1.0), o


# ---------------------------------------------------------------------------
# I4: fields.
# ---------------------------------------------------------------------------


def test_i4_fields():
    """I4: ``apply`` gives the interior fields ``(K, 2, L+1, L+1)`` with the trapezoid rule
    of the kernels; the field of the surface node equals ``Fields.surface_velocity``; a
    batch axis of the density follows the output axis; ``Layers.fields`` maps the sources
    of the interior kernels to the input table as for the other kernels."""
    L, B, eta = tcc.layers("FJ3")
    q = L(B, np.log(eta))
    n = int(np.shape(q.radius)[0])
    cfg = sj.StokesConfig(lmax=5, formulation=tcc.FORMS["tala"])
    nodes = (3, 12, n - 1)
    K = sj.stokes_kernels(q, cfg, velocity_nodes=nodes)
    rng = np.random.default_rng(3)
    density = rng.normal(size=(n, 2, 6, 6))
    density[:, 1, :, 0] = 0.0
    F = sj.apply(K, density, q)
    assert F.velocity_nodes == nodes
    assert F.horizontal_velocity.shape == (3, 2, 6, 6) and F.radial_velocity.shape == (3, 2, 6, 6)
    w = np.asarray(sj.quadrature_weights(q))
    d0 = K.degrees[0]
    for name in ("horizontal_velocity", "radial_velocity"):
        Kv = np.asarray(getattr(K, name))
        ref = np.zeros((3, 2, 6, 6))
        ref[:, :, d0:, :] = np.einsum("qlj,j,jclm->qclm", Kv, w, density[:, :, d0:6, :6])
        assert _el(getattr(F, name), ref) <= SAME_TOL * 10
    assert _el(np.asarray(F.horizontal_velocity)[-1], F.surface_velocity) <= SURFACE_TOL
    # A batch axis of the density comes after the output axis.
    Fb = sj.apply(K, np.stack([density, 2 * density], axis=1), q)
    assert Fb.horizontal_velocity.shape == (3, 2, 2, 6, 6)
    assert _el(np.asarray(Fb.horizontal_velocity)[:, 1], 2 * np.asarray(F.horizontal_velocity)) <= SAME_TOL * 10
    # Layers.fields: the input table equals the construction table here, so the map is the
    # identity on the sources.
    Fl = L.fields(K, density)
    assert Fl.velocity_nodes == nodes
    assert _el(Fl.horizontal_velocity, F.horizontal_velocity) <= SAME_TOL * 10
    assert _el(Fl.radial_velocity, F.radial_velocity) <= SAME_TOL * 10
    # Without the option the fields carry no interior arrays.
    F0 = sj.apply(sj.stokes_kernels(q, cfg), density, q)
    assert F0.velocity_nodes is None and F0.horizontal_velocity is None and F0.radial_velocity is None


# ---------------------------------------------------------------------------
# I5: jit, vmap and derivatives.
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _program():
    """A jitted functional of the interior speed (the largest mean-square horizontal speed
    over the output nodes, smoothed by a log-sum-exp, over the surface mean square) of the
    overlapping FJ3 profile under TALA with the interval table, and its gradient with
    respect to ``log eta`` and the cut radii."""
    p = overlapping_fj3()
    cfg = sj.StokesConfig(lmax=5, formulation=tcc.FORMS["tala"])
    table = sj.interval_exponentials(p, cfg)
    n = int(np.shape(p.radius)[0])
    nodes = tuple(range(n - 8, n))
    rng = np.random.default_rng(7)
    density = rng.normal(size=(n, 2, 6, 6))
    density[:, 1, :, 0] = 0.0

    def ratio(log_eta, cut, density, table):
        q = p.replace(eta=jnp.exp(log_eta), cut_radius=cut)
        F = sj.apply(sj.stokes_kernels(q, cfg, exponentials=table, velocity_nodes=nodes), density, q)
        ms = jnp.sum(F.horizontal_velocity[:, :, 1:] ** 2, axis=(1, 2, 3))
        surface = jnp.sum(F.surface_velocity[:, 1:] ** 2)
        return jnp.log(jnp.sum(jnp.exp(10.0 * ms / surface))) / 10.0

    return p, table, density, jax.jit(ratio), jax.jit(jax.grad(ratio, argnums=(0, 1)))


def test_i5_gradient():
    """I5a: the reverse-mode gradient of the functional of ``_program`` with respect to
    ``log eta`` and the cut radii against the jvp (dot product) and against a central
    difference in ``log eta``; finite everywhere."""
    p, table, density, f, g = _program()
    log_eta, cut = jnp.log(p.eta), jnp.asarray(p.cut_radius)
    ge, gc = g(log_eta, cut, density, table)
    assert np.all(np.isfinite(np.asarray(ge))) and np.all(np.isfinite(np.asarray(gc)))
    assert np.max(np.abs(np.asarray(ge))) > 0
    rng = np.random.default_rng(11)
    d = jnp.asarray(rng.normal(size=log_eta.shape))
    dc = jnp.asarray(rng.normal(size=cut.shape) * 1e3)
    _, jvp = jax.jvp(lambda a, b: f(a, b, density, table), (log_eta, cut), (d, dc))
    rev = float(jnp.dot(ge, d) + jnp.dot(gc, dc))
    assert abs(float(jvp) - rev) <= DOT_RTOL * abs(rev)
    fd = (float(f(log_eta + FD_STEP * d, cut, density, table))
          - float(f(log_eta - FD_STEP * d, cut, density, table))) / (2 * FD_STEP)
    assert abs(fd - float(jnp.dot(ge, d))) <= FD_RTOL * abs(fd)


def test_i5_vmap_and_one_trace():
    """I5b: a vmap over four viscosity profiles equals four single calls; a second call
    with new values of the same shapes does not compile again."""
    p, table, density, f, _ = _program()
    rng = np.random.default_rng(5)
    log_eta = np.log(np.asarray(p.eta))[None] + rng.normal(scale=0.5, size=(4, int(np.shape(p.eta)[0])))
    cut = np.broadcast_to(np.asarray(p.cut_radius), (4,) + np.shape(p.cut_radius))
    batch = jax.vmap(f, in_axes=(0, 0, None, None))(log_eta, cut, density, table)
    single = np.array([float(f(log_eta[b], cut[b], density, table)) for b in range(4)])
    assert np.max(np.abs(np.asarray(batch) - single)) <= VMAP_TOL * np.max(np.abs(single))
    before = f._cache_size()
    f(log_eta[0] + 0.1, cut[0], density, table)
    assert f._cache_size() == before


# ---------------------------------------------------------------------------
# I6: refusals.
# ---------------------------------------------------------------------------


def test_i6_refusals():
    """I6: the output nodes are static node indices: an empty sequence, an index outside
    the table, a node named twice (also as ``-1`` and ``N - 1``), a float, a bool and a
    bare integer raise."""
    r = np.linspace(3480e3, 6371e3, 12)
    p = sj.RadialProfile(r, np.full_like(r, 4000.0), np.full_like(r, 1e21), core_density=9900.0)
    cfg = sj.StokesConfig(lmax=3)
    for bad, err in (((), ValueError), ((12,), ValueError), ((-13,), ValueError), ((3, 3), ValueError),
                     ((11, -1), ValueError), ((2.0,), TypeError), ((True,), TypeError), (3, TypeError)):
        with pytest.raises(err):
            sj.stokes_kernels(p, cfg, velocity_nodes=bad)
    K = sj.stokes_kernels(p, cfg, velocity_nodes=np.array([2, 5]))
    assert K.velocity_nodes == (2, 5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        K = sj.stokes_kernels(p, cfg, velocity_nodes=[-1])
    assert K.velocity_nodes == (11,)


# ---------------------------------------------------------------------------
# I7, I8: the reckless configuration.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("form_name", ["tala", "default"])
def test_i7_oracle_overlapping_cuts_table(form_name):
    """I7: the profile of ``overlapping_fj3`` (three cuts whose ranges are the whole table, one in
    an interval of uniform viscosity) with the table of interval exponentials, every node an
    output node, against the cut oracle of ``reference_cut`` with the same three cuts (built from
    the input table and the layer viscosities, not from the profile)."""
    import reference_mpmath as ro
    _, B, eta = tcc.layers("FJ3")
    p = overlapping_fj3()
    r = np.asarray(p.radius)
    n = r.size
    cfg = sj.StokesConfig(lmax=max(ORACLE_DEGREES), formulation=tcc.FORMS[form_name])
    K = sj.stokes_kernels(p, cfg, exponentials=sj.interval_exponentials(p, cfg), velocity_nodes=tuple(range(n)))
    T0, cuts = rc.cut_table(tcc.ref_input("FJ3"), B, eta, tcc.cut_index("FJ3"))
    spare = float(np.asarray(p.cut_radius)[-1])
    a = int(np.searchsorted(r, spare, side="right") - 1)
    assert T0.eta[a] == T0.eta[a + 1]                      # the third cut changes no viscosity
    cuts = tuple((int(i), repr(float(c))) for i, c in list(cuts) + [(a + 1, spare)])
    table, physics = rc.as_node_table(T0), tcc.physics(form_name)
    CutModel = rc._cut_model_class()
    ref = _oracle_velocity(lambda l: CutModel(table, physics, ro.Discretisation(), l, cuts), table, physics,
                           ORACLE_DEGREES, n)
    worst = 0.0
    for l in ORACLE_DEGREES:
        row = K.row(l)
        e = max(_el(np.asarray(K.horizontal_velocity)[:, row], ref[l][0]),
                _el(np.asarray(K.radial_velocity)[:, row], ref[l][1]))
        print(f"{form_name} l = {l}: {e:.2e}")
        worst = max(worst, e)
    assert worst <= ORACLE_TOL


def _cumulative_trapezoid(f, x):
    """Cumulative trapezoid integral of ``f`` (first axis) over ``x``, zero at ``x[0]``."""
    dx = np.diff(x).reshape((-1,) + (1,) * (f.ndim - 1))
    return np.concatenate([np.zeros((1,) + f.shape[1:]), np.cumsum(0.5 * (f[1:] + f[:-1]) * dx, axis=0)])


@pytest.mark.parametrize("compressible", [True, False])
def test_i8_mass_balance(compressible):
    """I8: on a 290-node table (10 km) with five cuts with overlapping ranges (four layer
    boundaries between nodes, viscosities 1e23 / 10^19.5 / 1e21 / 10^22.5 / 1e22 Pa s, and one cut
    in an interval of uniform viscosity) and the table of interval exponentials, at lmax 7, every
    node an output node: the fields of a smooth density satisfy the continuity equation,
    ``rho0 r^2 u_r(r) = integral from r_c to r of sqrt(L) rho0 r' (u_t sqrt(L)) dr'`` under TALA
    (``rho0 = 1`` incompressible), by the trapezoid rule. This ties the horizontal velocity of
    every node to the radial velocity of the same solution; the velocity of the neighbouring node
    must miss (negative control)."""
    r = np.linspace(3480e3, 6371e3, 290)
    rho0 = 5560.0 - 2200.0 * (r - r[0]) / (r[-1] - r[0])
    tops = np.array([6371e3 - 100e3, 6371e3 - 402e3, 6371e3 - 657e3, 6371e3 - 1496e3])
    eta = 10.0 ** np.select([r >= tops[0], r >= tops[1], r >= tops[2], r >= tops[3]], [23.0, 19.5, 21.0, 22.5], 22.0)
    cut = np.concatenate([tops, [0.5 * (r[10] + r[11])]])
    st = sj.NodeStructure.from_radius(r, consistent_core=False, cuts=[(0, r.size - 1)] * cut.size,
                                      overlapping_cuts=True)
    p = sj.RadialProfile(r, rho0, eta, core_density=9900.0, core_mass=1.9355e24, cut_radius=cut, structure=st)
    cfg = sj.StokesConfig(lmax=7, formulation=sj.Formulation(compressible=compressible))
    K = sj.stokes_kernels(p, cfg, exponentials=sj.interval_exponentials(p, cfg), velocity_nodes=tuple(range(r.size)))
    x = (r - r[0]) / (r[-1] - r[0])
    rng = np.random.default_rng(1)
    density = np.zeros((r.size, 2, 8, 8))
    for l in range(1, 8):
        for m in range(l + 1):
            for cs in range(2 if m else 1):
                a = rng.normal(size=3)
                density[:, cs, l, m] = a[0] + a[1] * np.cos(np.pi * x) + a[2] * np.sin(2 * np.pi * x)
    F = sj.apply(K, density, p)
    h, ur = np.asarray(F.horizontal_velocity), np.asarray(F.radial_velocity)        # (N, 2, 8, 8)
    l = np.arange(8.0)
    sqrt_L = np.sqrt(l * (l + 1))[None, None, :, None]
    rr = r[:, None, None, None]
    rho = rho0[:, None, None, None] if compressible else 1.0
    lhs = rho * rr ** 2 * ur
    scale = np.max(np.abs(lhs))
    f = rho * rr * sqrt_L * h
    e = np.max(np.abs(lhs - _cumulative_trapezoid(f, r))) / scale
    shifted = np.concatenate([f[1:], f[-1:]])
    e_neg = np.max(np.abs(lhs - _cumulative_trapezoid(shifted, r))) / scale
    print(f"compressible={compressible}: {e:.2e}, neighbouring node {e_neg:.2e}")
    assert e <= MASS_TOL and e_neg >= MASS_NEG_MIN
