# Copyright 2026 The swirl_lm Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Copyright 2022 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Multigrid Poisson solver for the JAX framework.

This module provides a geometric multigrid solver for the Poisson equation.
It implements a V-cycle multigrid method with weighted Jacobi smoothing,
standard restriction (full weighting), and prolongation (bilinear
interpolation).

Coarsening is per axis. Each level halves whichever axes can be halved and
leaves the rest at full resolution, so the grid does not have to be a power
of two and a thin axis does not cap the hierarchy at the depth it alone can
reach. The axes are chosen by extent and parity alone, never by spacing, so
this is not semi-coarsening matched to an anisotropic operator, and a
hierarchy that can be built is not thereby one the cycle converges on; see
"Known limitations" below.

Nothing is padded or interpolated to make an extent a power of two. An axis is
halved while its per-core interior extent (`grid_size` less the halos) is even
and the result stays at or above the floors in `_coarsenable_axes`; after that
it is carried at the extent it reached while the other axes go on. With the
default floor of 8 on one device, 24 goes to 12 and stops (6 is below the
floor), 36 goes to 18 and then to 9 (odd), 30 goes to 15, and 15 is never
halved. The price is paid at the bottom of the hierarchy, which is smoothed
rather than solved and is now longer than 8 along that axis, so the smoothest
error there is removed more slowly; an extent with few factors of two
(250 = 2 * 125) pays the most. A grid on which no axis can be halved is
rejected in the constructor.

Known limitations. The smoother is weighted Jacobi with one weight for every
level, and the bottom level is smoothed rather than solved. A level that
halves only some of the axes leaves a coarse operator that is anisotropic even
on a grid of uniform spacing, and on such an operator this smoother can be
unstable at the default weight (see the TODO in `_smooth`). The constructor
accepts every grid below, and `solve` does not check its result, so a
diverged solve returns `inf` or NaN rather than raising. Measured with the
default weight of 2/3, uniform spacing and Dirichlet faces on the long axes,
unless noted; the tests named are in `multigrid_solver_test`:

* All axes halved together, at least on the first level (16^3, 32^3,
  18 x 16 x 16, 24 x 32 x 32): converges, the residual falling by a factor of
  about 0.21 per cycle.
* Quasi-two-dimensional with one coarsening, the thin span never being halved
  (16 x 16 x 4, 16 x 16 x 2): converges, at 0.37 to 0.38 per cycle over the
  first six cycles.
* Quasi-two-dimensional with two coarsenings (32 x 32 x 4, 32 x 32 x 2,
  24 x 40 x 4): diverges. After six cycles the residual has overflowed on the
  32 x 32 grids with a periodic span and exceeds 1e11 on the others; after 30
  it is NaN on every one. On 32 x 32 x 4 with a periodic span a weight of 0.4
  converges and 0.5 does not (`test_quasi_two_dimensional_grid_converges`).
* Quasi-one-dimensional, a single axis being halved two or three times
  (64 x 8 x 8, 64 x 4 x 4, 64 x 2 x 2, 48 x 4 x 4): stagnates. The residual
  falls, but after 30 cycles the error is still more than half of the
  solution, and a lower weight does not help
  (`test_quasi_one_dimensional_grid_converges`).
* Spacing along one axis half that along the others (32 x 16 x 16, mixed
  faces): diverges (`test_anisotropic_grid_converges`).

Until these are fixed, do not use this solver on a quasi-one- or
quasi-two-dimensional grid whose long axes are halved more than once, or on
an anisotropic grid.

This is the JAX port of `swirl_lm.linalg.multigrid`. The multigrid algorithm
operates on single-device 3D arrays using JAX operations.
"""


# pylint: disable=g-bad-todo
# TODO: The V-cycle is symmetric (R = P^T, matching pre- and
# post-smoothing), so it can serve as the `preconditioner` of
# `conjugate_gradient_solver`, which would also bring CG's reprojection and
# tolerance handling. Offer that, and benchmark wall-clock time against
# `fast_diagonalization_solver` on constant-coefficient grids.

import functools
import math
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from swirl_lm.jax.communication import halo_exchange
from swirl_lm.jax.linalg import base_poisson_solver
from swirl_lm.jax.linalg import poisson_solver_pb2
from swirl_lm.jax.utility import common_ops
from swirl_lm.jax.utility import get_kernel_fn
from swirl_lm.jax.utility import grid_parametrization
from swirl_lm.jax.utility import types

ScalarField = types.ScalarField


def _first(axis: int):
  """An index selecting the first slice along `axis`."""
  return (slice(None),) * axis + (0,)


def _last(u: jnp.ndarray, axis: int):
  """An index selecting the last slice along `axis`."""
  return (slice(None),) * axis + (u.shape[axis] - 1,)


def _interior_diagonal(
    operator, shape: tuple[int, ...]
) -> jnp.ndarray:
  """The diagonal entry of a translation-invariant stencil operator.

  Weighted Jacobi needs the diagonal of whatever operator it is smoothing. A
  Galerkin operator has no closed form for it, but away from the boundary
  these operators are translation invariant, so one probe suffices: apply the
  operator to a unit impulse and read the value back at the same cell. The
  boundary rows differ, and the damping absorbs that.

  Args:
    operator: The linear operator.
    shape: The grid shape at this level.

  Returns:
    The diagonal entry, as a scalar.
  """
  centre = tuple(extent // 2 for extent in shape)
  impulse = jnp.zeros(shape, jnp.float32).at[centre].set(1.0)
  return operator(impulse)[centre]


# Probe columns this far apart share no row while a band reaches at most three
# cells; the Galerkin factors reach two.
_PROBE_STRIDE = 7

# A 1D banded operator: `band[radius + o]` multiplies `u[i + o]` in row `i`,
# as a float where every row agrees, else one value per row of the global line.
_Band = tuple[float | np.ndarray, ...]


def _face_ghost(kind, edge: jnp.ndarray, inner: jnp.ndarray) -> jnp.ndarray:
  """The cell a homogeneous condition puts past a face, as `halo_exchange` does.

  Args:
    kind: The condition's `BCType`.
    edge: The cell at the face.
    inner: Its neighbour inside.

  Returns:
    The ghost cell.

  Raises:
    NotImplementedError: For a type `Pressure._build_dp_bc` never emits.
  """
  bc_type = halo_exchange.BCType
  if kind in (bc_type.DIRICHLET, bc_type.NONREFLECTING):
    return jnp.zeros_like(edge)
  if kind == bc_type.NEUMANN:
    return edge
  if kind == bc_type.NEUMANN_2:
    return 4.0 / 3.0 * edge - inner / 3.0
  raise NotImplementedError(
      f'The multigrid solver has no coarse operators for a {kind} face.'
  )


def _line_exchange(condition):
  """The `exchange` of a 1D line along axis 0, without collectives.

  Args:
    condition: None if periodic, else the `BCType` at the low and high face.

  Returns:
    A function `(u, axis) -> (beyond_low, beyond_high)`.
  """

  def exchange(u, axis):
    del axis
    if condition is None:
      return u[-1], u[0]
    low, high = condition
    return _face_ghost(low, u[0], u[1]), _face_ghost(high, u[-1], u[-2])

  return exchange


def _read_band(operator, length: int, periodic: bool) -> _Band:
  """Reads a 1D banded operator off probes, at trace time.

  Args:
    operator: The operator, on a line of `length` cells along axis 0.
    length: The line's length.
    periodic: Whether every row is the same, so one impulse reads them all.

  Returns:
    The band, trimmed to its radius.
  """
  reach = _PROBE_STRIDE // 2
  offsets = range(-reach, reach + 1)
  if periodic:
    centre = length // 2
    impulse = jnp.zeros(length, jnp.float32).at[centre].set(1.0)
    response = np.asarray(operator(impulse))
    rows = np.array([[response[centre - o]] for o in offsets], np.float32)
  else:
    cells = np.arange(length)
    combs = cells[:, None] % _PROBE_STRIDE == np.arange(_PROBE_STRIDE)
    response = np.asarray(operator(jnp.asarray(combs, jnp.float32)))
    rows = np.zeros((len(offsets), length), np.float32)
    for o in offsets:
      column = cells + o
      inside = (column >= 0) & (column < length)
      rows[o + reach, inside] = response[
          cells[inside], column[inside] % _PROBE_STRIDE
      ]
  used = np.flatnonzero(np.any(rows != 0.0, axis=1)) - reach
  # Empty for a one-cell line with Neumann at both ends.
  radius = int(np.abs(used).max()) if used.size else 0
  rows = rows[reach - radius : reach + radius + 1]
  if np.all(rows == rows[:, :1]):
    return tuple(float(c) for c in rows[:, 0])
  return tuple(rows)


def _level_factors(
    plan: list[tuple[int, ...]],
    spacings: tuple[float, ...],
    lines: tuple,
) -> list[tuple[tuple[_Band, _Band], ...]]:
  """Every level's operator as 1D factors, finest first.

  The fine operator is a sum of one second difference per axis and every
  transfer acts on one axis, so level k's operator is
  `sum_a L_a^k (x) prod_(b != a) M_b^k` with `L^k = R L^(k-1) P`,
  `M^k = R M^(k-1) P` and `M^0 = I`, boundary rows included. Each factor is
  composed on a 1D line with the cycle's own transfers and read off at trace
  time: no device work and no collective.

  Args:
    plan: The axes halved at each coarsening, from `_coarsening_plan`.
    spacings: The fine grid spacing along each array axis.
    lines: Per array axis, None if periodic, else the fine global extent and
      the `BCType` at the low and high face.

  Returns:
    Per level, per array axis, the stiffness band `L` and the mass band `M`.
  """
  per_axis = []
  conditions = []
  for axis, (h, line) in enumerate(zip(spacings, lines)):
    if line is None:
      # Any length reads a periodic band; this one leaves the coarsest line
      # `_MIN_COARSEST_EXTENT` cells, wider than the probe.
      length = _MIN_COARSEST_EXTENT * 2 ** sum(axis in axes for axes in plan)
      condition = None
    else:
      length, condition = line
    exchange = _line_exchange(condition)
    conditions.append(condition)

    def stiffness(u, exchange=exchange, h=h):
      beyond_low, beyond_high = exchange(u, 0)
      return (
          _shift_up(u, 0, beyond_high) - 2.0 * u + _shift_down(u, 0, beyond_low)
      ) / h**2

    per_axis.append([stiffness, lambda u: u, length, exchange])

  levels = []
  with jax.ensure_compile_time_eval():
    for axes in (*plan, ()):
      levels.append(
          tuple(
              (
                  _read_band(stiffness, length, condition is None),
                  _read_band(mass, length, condition is None),
              )
              for (stiffness, mass, length, _), condition in zip(
                  per_axis, conditions
              )
          )
      )
      for axis in axes:
        stiffness, mass, length, exchange = per_axis[axis]
        coarsen = functools.partial(
            _coarsen_operator, exchange=exchange, axes=(0,)
        )
        per_axis[axis] = [
            functools.partial(coarsen, fine_operator=stiffness),
            functools.partial(coarsen, fine_operator=mass),
            length // 2,
            exchange,
        ]
  return levels


def _level_diagonals(
    plan: list[tuple[int, ...]], spacings: tuple[float, ...]
) -> list[float]:
  """The interior diagonal of every level's operator, finest first.

  `sum_a L_a^k[i, i] prod_(b != a) M_b^k[i, i]`, from factors read on periodic
  lines, where every row is interior.

  Args:
    plan: The axes halved at each coarsening, from `_coarsening_plan`.
    spacings: The fine grid spacing along each array axis.

  Returns:
    One diagonal per level, `len(plan) + 1` of them.
  """
  diagonals = []
  for factors in _level_factors(plan, spacings, (None,) * len(spacings)):
    stiffness, mass = zip(
        *((s[len(s) // 2], m[len(m) // 2]) for s, m in factors)
    )
    diagonals.append(
        sum(
            stiffness[a] * math.prod(mass[:a] + mass[a + 1 :])
            for a in range(len(factors))
        )
    )
  return diagonals


def _scoped(name: str, fn):
  """`fn`, with every op it emits under the named scope `name`."""

  def scoped(*args, **kwargs):
    with jax.named_scope(name):
      return fn(*args, **kwargs)

  return scoped


def _smooth(
    u: jnp.ndarray,
    b: jnp.ndarray,
    operator,
    diagonal: jnp.ndarray,
    weight: float,
    n_smooth: int,
) -> jnp.ndarray:
  """Applies `n_smooth` weighted Jacobi sweeps against `operator`.

  Args:
    u: The current iterate.
    b: The right hand side.
    operator: The linear operator at this level.
    diagonal: Its diagonal entry, from `_level_diagonals`.
    weight: The damping factor; 2/3 is the usual choice.
    n_smooth: How many sweeps.

  Returns:
    The smoothed iterate.
  """
  # TODO: A fixed `weight` is unstable on the Galerkin levels: there
  # lambda_max(D^-1 A) reaches 2.8 to 5.1 (2.0 on the fine grid), so
  # `weight * lambda_max > 2` and each sweep amplifies the most oscillatory
  # mode; anisotropic grids diverge (`test_anisotropic_grid_converges`), and so
  # do uniform quasi-two-dimensional grids once two levels halve the long axes
  # alone (`test_quasi_two_dimensional_grid_converges`; on 32 x 32 x 4 a weight
  # of 0.4 converges and 0.5 does not). Scale the weight per level by a bound
  # on the spectrum, e.g. the Gershgorin bound `||A e||_1 / |a_ii|` from the
  # 1D factors of `_level_factors` (exactly 2 on the fine grid, so
  # `weight * 2 / bound` leaves it unchanged there), or switch to a Chebyshev
  # smoother.

  def sweep(_, current):
    return current + weight * (b - operator(current)) / diagonal

  return jax.lax.fori_loop(0, n_smooth, sweep, u)


_XYZ = ('x', 'y', 'z')


def _make_exchange(mesh, grid_params, boundary_conditions):
  """Builds `(u, axis) -> (beyond_low, beyond_high)` for any level's shape.

  Transfers need a plane, which is produced by a halo exchange of width one.
  Uses the neighbour's edge plane at an inter-device seam, and the boundary
  condition's own plane at a face of the domain. One mechanism covers both,
  which is why the ghost factors this replaces could not be made to work, since
  at a seam there is no factor relating the cell outside a block to the cell
  inside it.

  `inplace_halo_exchange` serves every level unchanged because it reads all
  extents from `array.shape` and takes the halo width as an argument,
  consulting `grid_params` only for the axis-order permutation. The width is
  one here regardless of the caller's, since one plane is all a transfer
  reaches.

  Three axis orders meet in this function and they do not agree, so each is
  indexed by name rather than by position:

  * `axis` is an index into the array, so the exchange is told
    `data_axis_order[axis]`;
  * `grid_params.periodic_dims` is in data axis order, indexed by `axis`;
  * `boundary_conditions` comes from `Pressure._build_dp_bc`, which is in
    x, y, z order, indexed by the axis's name.

  Args:
    mesh: The device mesh.
    grid_params: The grid parametrization, for the axis-order permutation.
    boundary_conditions: The conditions the problem is posed with, per axis in
      x, y, z order, as `Pressure._build_dp_bc` returns them.

  Returns:
    A function taking a field and an array axis and returning the two planes
    immediately outside that axis's faces.
  """
  # TODO: Each call pads the whole field to obtain two planes. Derive the
  # planes from the edge planes and the boundary condition on an unpartitioned
  # axis, and `ppermute` only the edge planes on a partitioned one.

  def exchange(u: jnp.ndarray, axis: int):
    axis_name = grid_params.data_axis_order[axis]
    widths = [(0, 0)] * 3
    widths[axis] = (1, 1)
    padded = halo_exchange.inplace_halo_exchange(
        jnp.pad(u, widths),
        axes=(axis_name,),
        mesh=mesh,
        grid_params=grid_params,
        periodic_dims=[grid_params.periodic_dims[axis]],
        boundary_conditions=(boundary_conditions[_XYZ.index(axis_name)],),
        halo_width=1,
    )
    return padded[_first(axis)], padded[_last(padded, axis)]

  return exchange


def _coarsen_operator(error, fine_operator, exchange, axes):
  """`R A P`, the Galerkin coarse operator built from `fine_operator`.

  `axes` has to be the same subset the cycle restricts and prolongates with
  at this level. The hierarchy composes it on 1D lines only, in
  `_level_factors`; nested in 3D, each application would cost a fine-grid
  operator and its exchanges.

  Args:
    error: The coarse field to apply it to.
    fine_operator: The operator one level finer.
    exchange: Supplies the planes outside each face, from `_make_exchange`.
    axes: The axes coarsened between the fine level and this one.

  Returns:
    The coarse operator applied to `error`.
  """
  return _restrict(
      fine_operator(_prolongate(error, exchange, axes)), exchange, axes
  )


def _make_halo(grid_params, cores: tuple[int, ...]):
  """Builds `(u, widths) -> u` padded by `widths[axis]` cells per axis.

  The padding is the neighbour's cells at a seam or a periodic wrap, and zero
  past a face of the domain: the bands carry the boundary conditions in their
  boundary rows. Axes are padded in turn, each sending what the previous ones
  added, which fills the corners. One message each way per axis, or one in all
  on a 2-core axis.

  Args:
    grid_params: The grid parametrization, for axis names and periodicity.
    cores: Devices along each array axis.

  Returns:
    The padding function.
  """

  def halo(u: jnp.ndarray, widths: tuple[int, ...]) -> jnp.ndarray:
    with jax.named_scope('HaloExchange'):
      for axis, width in enumerate(widths):
        if not width:
          continue
        name = grid_params.data_axis_order[axis]
        periodic = grid_params.periodic_dims[axis]
        extent = u.shape[axis]
        low = jax.lax.slice_in_dim(u, 0, width, axis=axis)
        high = jax.lax.slice_in_dim(u, extent - width, extent, axis=axis)
        with jax.named_scope(name):
          if cores[axis] == 1:
            below, above = (
                (high, low)
                if periodic
                else (jnp.zeros_like(high), jnp.zeros_like(low))
            )
          elif cores[axis] == 2:
            # Both neighbours are the same core: one message.
            received = jax.lax.ppermute(
                jnp.stack([high, low]), name, perm=[(0, 1), (1, 0)]
            )
            below, above = received[0], received[1]
            if not periodic:
              index = jax.lax.axis_index(name)
              below = jnp.where(index == 0, 0, below)
              above = jnp.where(index == 1, 0, above)
          else:
            # A device that no pair sends to receives zeros.
            last = cores[axis] - 1
            up = [(j, j + 1) for j in range(last)]
            down = [(j + 1, j) for j in range(last)]
            if periodic:
              up.append((last, 0))
              down.append((0, last))
            below = jax.lax.ppermute(high, name, perm=up)
            above = jax.lax.ppermute(low, name, perm=down)
        u = jnp.concatenate([below, u, above], axis=axis)
    return u

  return halo


def _apply_band(
    v: jnp.ndarray, band: _Band, axis: int, width: int
) -> jnp.ndarray:
  """`band` along `axis` of `v`, consuming the `width` cells past each end."""
  radius = len(band) // 2
  extent = v.shape[axis] - 2 * width
  result = None
  for start, coefficient in enumerate(band, start=width - radius):
    if isinstance(coefficient, float) and coefficient == 0.0:
      continue
    term = jax.lax.slice_in_dim(v, start, start + extent, axis=axis)
    if not isinstance(coefficient, float) or coefficient != 1.0:
      term = coefficient * term
    result = term if result is None else result + term
  if result is None:
    result = jnp.zeros_like(
        jax.lax.slice_in_dim(v, width, width + extent, axis)
    )
  return result


def _assembled_operator(
    u: jnp.ndarray,
    factors: tuple[tuple[_Band, _Band], ...],
    halo,
    grid_params,
    cores: tuple[int, ...],
) -> jnp.ndarray:
  """`sum_a L_a (x) prod_(b != a) M_b`, from `_level_factors`, after one halo.

  Args:
    u: The field, per core.
    factors: This level's stiffness and mass band per array axis.
    halo: From `_make_halo`.
    grid_params: The grid parametrization, for the mesh axis names.
    cores: Devices along each array axis.

  Returns:
    The operator applied to `u`.
  """

  def local(band, axis):
    """`band`'s per-row coefficients for this core, shaped to broadcast."""
    extent = u.shape[axis]
    shape = [1] * u.ndim
    shape[axis] = extent
    rows = []
    for coefficient in band:
      if not isinstance(coefficient, float):
        coefficient = jnp.asarray(coefficient)
        if cores[axis] > 1:
          start = jax.lax.axis_index(grid_params.data_axis_order[axis]) * extent
          coefficient = jax.lax.dynamic_slice_in_dim(coefficient, start, extent)
        coefficient = coefficient.reshape(shape)
      rows.append(coefficient)
    return tuple(rows)

  widths = tuple(max(len(s), len(m)) // 2 for s, m in factors)
  # `mass` is `prod M u` over the axes done so far, `total` the operator.
  mass, total = halo(u, widths), None
  for axis, (stiffness_band, mass_band) in enumerate(factors):
    width = widths[axis]
    stiffness_band = local(stiffness_band, axis)
    mass_band = local(mass_band, axis)
    term = _apply_band(mass, stiffness_band, axis, width)
    if total is not None:
      term = term + _apply_band(total, mass_band, axis, width)
    total = term
    if axis < len(factors) - 1:
      mass = _apply_band(mass, mass_band, axis, width)
  return total


def _shift_up(
    u: jnp.ndarray, axis: int, beyond_high: jnp.ndarray
) -> jnp.ndarray:
  """`u[i+1]`, taking `beyond_high` in place of the cell past the last.

  A plane rather than a factor times the edge cell. Everything inside the
  domain can be written either way, but only a plane can carry a neighbouring
  device's data, and a factor cannot: at an inter-device seam there is no
  multiple of this block's edge cell that equals the neighbour's first cell.
  Taking the plane is what will let the same code serve a partitioned grid.

  Args:
    u: The field.
    axis: The axis to shift along.
    beyond_high: What lies immediately past the high face, shaped like one
      slice of `u` along `axis`.

  Returns:
    The shifted field.
  """
  # TODO: `roll` computes a wrap-around that `.at[].set` then discards;
  # concatenate a slice with the plane instead. Same in `_shift_down`.
  shifted = jnp.roll(u, -1, axis=axis)
  return shifted.at[_last(u, axis)].set(beyond_high)


def _shift_down(
    u: jnp.ndarray, axis: int, beyond_low: jnp.ndarray
) -> jnp.ndarray:
  """`u[i-1]`, taking `beyond_low` in place of the cell before the first.

  See `_shift_up` for why this is a plane and not a factor.

  Args:
    u: The field.
    axis: The axis to shift along.
    beyond_low: What lies immediately before the low face, shaped like one
      slice of `u` along `axis`.

  Returns:
    The shifted field.
  """
  shifted = jnp.roll(u, 1, axis=axis)
  return shifted.at[_first(axis)].set(beyond_low)


def _interleave(even: jnp.ndarray, odd: jnp.ndarray, axis: int) -> jnp.ndarray:
  """Weaves `even` and `odd` back together along `axis`."""
  stacked = jnp.stack([even, odd], axis=axis + 1)
  shape = list(even.shape)
  shape[axis] = even.shape[axis] * 2
  return stacked.reshape(shape)


def _prolongate_axis(coarse: jnp.ndarray, axis: int, exchange) -> jnp.ndarray:
  """Interpolates linearly along one axis, doubling its length.

  Cell centred, so each coarse cell covers two fine cells and each of those
  takes three quarters from the cell it sits in and one quarter from the
  neighbour it leans towards. Beyond the ends that neighbour is zero, which
  is the homogeneous Dirichlet condition the rest of the cycle assumes.

  Linear rather than piecewise constant because for Poisson the orders of
  restriction and prolongation must sum to more than two; constant paired
  with averaging sums to exactly two, which leaves the per-cycle convergence
  degrading as the grid grows.

  Args:
    coarse: The coarse field.
    axis: The axis to refine.
    exchange: Supplies the planes outside each face.

  Returns:
    The field with `axis` twice as long.
  """
  beyond_low, beyond_high = exchange(coarse, axis)
  lower = 0.75 * coarse + 0.25 * _shift_down(coarse, axis, beyond_low)
  upper = 0.75 * coarse + 0.25 * _shift_up(coarse, axis, beyond_high)
  return _interleave(lower, upper, axis)


def _restrict_axis(fine: jnp.ndarray, axis: int, exchange) -> jnp.ndarray:
  """The exact transpose of `_prolongate_axis`, halving the axis.

  With `lower[i] = 3/4 c[i] + 1/4 c[i-1]` and
  `upper[i] = 3/4 c[i] + 1/4 c[i+1]`, gathering the coefficient of `c[i]`
  in `<f, P c>` gives

      (P^T f)[i] = 3/4 (lower[i] + upper[i])
                 + 1/4 lower[i+1] + 1/4 upper[i-1].

  Args:
    fine: The fine field. `axis` must have even length.
    axis: The axis to coarsen.
    exchange: Supplies the planes outside each face.

  Returns:
    The field with `axis` halved.
  """
  lower = jax.lax.slice_in_dim(fine, 0, fine.shape[axis], stride=2, axis=axis)
  upper = jax.lax.slice_in_dim(fine, 1, fine.shape[axis], stride=2, axis=axis)

  # `lower[N]` and `upper[-1]` are the fine field's own ghosts, `f[2N]` and
  # `f[-1]`: the neighbour's cell at a seam or periodic wrap, the
  # condition's at a face. Exact wherever a ghost copies one cell or is zero,
  # which covers every condition `_build_dp_bc` emits; not `NEUMANN_2`.
  beyond_low, beyond_high = exchange(fine, axis)
  return (
      0.75 * (lower + upper)
      + 0.25 * _shift_up(lower, axis, beyond_high)
      + 0.25 * _shift_down(upper, axis, beyond_low)
  )


def _restrict(
    fine: jnp.ndarray, exchange, axes: tuple[int, ...]
) -> jnp.ndarray:
  """Restricts by transposing the prolongation along each axis in `axes`.

  Being the exact transpose is what the coarse-grid correction rests on: it
  makes the correction minimise the error over the coarse space rather than
  merely change it. The operators this replaced were plain injection against
  an interpolating prolongation, giving ratios of 1.12, 0.068 and 4.47 on
  fine grids of 8, 16 and 32 where a consistent pair gives one constant.

  Adjointness survives any subset: the per-axis restriction is the exact
  transpose of the per-axis prolongation, and factors acting on different
  axes commute, so the composite over a subset is the transpose of the
  composite over that same subset whatever order they are applied in.

  Args:
    fine: The fine field, of even length along each axis in `axes`.
    exchange: Supplies the planes outside each face.
    axes: The axes to coarsen. Axes outside it are passed through untouched.

  Returns:
    The coarse field, half the length along each axis in `axes`.
  """
  coarse = fine
  with jax.named_scope('restrict'):
    for axis in axes:
      coarse = _restrict_axis(coarse, axis, exchange)
  return coarse


def _prolongate(
    coarse: jnp.ndarray, exchange, axes: tuple[int, ...]
) -> jnp.ndarray:
  """Interpolates onto the fine grid along each axis in `axes`.

  Args:
    coarse: The coarse field.
    exchange: Supplies the planes outside each face.
    axes: The axes to refine. Axes outside it are passed through untouched.

  Returns:
    The fine field, twice the length along each axis in `axes`.
  """
  fine = coarse
  with jax.named_scope('prolongate'):
    for axis in axes:
      fine = _prolongate_axis(fine, axis, exchange)
  return fine


# The Galerkin coarse operator spans five points along each **coarsened**
# axis, so the coarsest grid has to hold at least that; eight is the first
# power of two that does. This is a bound on the *global* coarse extent,
# which is what the stencil sees. It was measured on one device, where global
# and per-core are identical.
#
# It bounds coarsened axes only, and an axis the hierarchy never halves keeps
# the three-point stencil it started with, so there is no five-point support to
# clip and a short axis cannot clip one. A four-cell span is safe from
# clipping for exactly that reason, and that is all it is safe from: how the
# cycle behaves on a grid with such a span is under "Known limitations" in the
# module docstring.
_MIN_COARSEST_EXTENT = 8

# The smallest a per-core block may become. Two cells would be enough for the
# transfers, which only de-interleave with stride two, and for the halo of the
# assembled operators; lowering it to that is untested, and changes the
# coarsening plan on narrow partitions.
_MIN_PER_CORE_EXTENT = 4

# TODO: 5 coarsenings diverges, need to investigate.
# It counts coarsenings rather than axis halvings because every candidate
# scales with the number of nested `R A P` wrappings, and a level adds one of
# those however many axes it touches.
# TODO: Likely candidates: the smoother instability noted in `_smooth`
# (lambda_max(D^-1 A) grows with depth), and float32 cancellation in the
# Galerkin products, now in the 1D probes of `_level_factors`. Lift the cap
# once the smoother weight is bounded.
_MAX_COARSENINGS = 4


class _Level(NamedTuple):
  """One level of the hierarchy, with the step down to the next."""

  shape: tuple[int, ...]
  operator: Callable[[jnp.ndarray], jnp.ndarray]
  diagonal: float
  # The axes halved between this level and the next, empty on the coarsest.
  # Recorded forwards because that is the direction every reader needs: the
  # same tuple is bound into the next level's Galerkin operator and used by
  # both transfers of the cycle that descends from here.
  coarsen_axes: tuple[int, ...]


def _coarsened(shape: tuple[int, ...], axes: tuple[int, ...]):
  """`shape` with the axes in `axes` halved and the rest left alone."""
  return tuple(
      extent // 2 if axis in axes else extent
      for axis, extent in enumerate(shape)
  )


def _coarsenable_axes(
    shape: tuple[int, ...],
    cores: tuple[int, ...],
    coarsest: tuple[int, ...],
) -> tuple[int, ...]:
  """The axes that can be halved and leave a usable grid.

  Coarsening is per axis: an axis that cannot be halved is kept at full
  resolution while the others are halved.

  The coarsest shape bounds the **global** extent to accommodate the
  five-point Galerkin stencil. `_MIN_PER_CORE_EXTENT` bounds the local block.

  `shape`, `cores` and `coarsest` must be in the same axis order, and the
  returned indices are in that order. Whether the result is empty does not
  depend on that order, which is what lets the constructor ask the question
  in x, y, z order while the hierarchy works in array axis order.

  Args:
    shape: The current per-core grid shape, unknowns only.
    cores: Devices along each axis.
    coarsest: The smallest global extent each axis may be taken to.

  Returns:
    The indices of the coarsenable axes, ascending.
  """
  # TODO: Axes are chosen by extent and parity alone, never by spacing,
  # so a strongly anisotropic grid coarsens its weakly coupled axes too and
  # point Jacobi cannot smooth what is left. Coarsen only the axes whose
  # spacing is within about sqrt(2) of the smallest (as PFMG does), or add
  # line relaxation along the strongly coupled axis.
  return tuple(
      axis
      for axis, (extent, cores_, coarsest_) in enumerate(
          zip(shape, cores, coarsest)
      )
      if extent % 2 == 0
      and extent // 2 >= _MIN_PER_CORE_EXTENT
      and cores_ * (extent // 2) >= coarsest_
  )


def _coarsening_plan(
    shape: tuple[int, ...],
    cores: tuple[int, ...],
    coarsest: tuple[int, ...],
) -> list[tuple[int, ...]]:
  """The axes to halve at each level, finest first.

  The depth cap is enforced here, as the bound on this loop, rather than inside
  `_coarsenable_axes`. The predicate stays a local, order-free test on one
  shape; how many levels have already been taken is a property of the path to
  that shape, not of the shape, and folding the two together would also cost
  the partition-invariance argument its readability.

  Args:
    shape: The finest per-core grid shape, unknowns only.
    cores: Devices along each axis.
    coarsest: The smallest global extent each axis may be taken to.

  Returns:
    One tuple of axes per coarsening, at most `_MAX_COARSENINGS` of them.
    Empty if nothing can be coarsened.
  """
  plan = []
  current = shape
  while len(plan) < _MAX_COARSENINGS:
    axes = _coarsenable_axes(current, cores, coarsest)
    if not axes:
      break
    plan.append(axes)
    current = _coarsened(current, axes)
  return plan


def _validate_coarsenable(
    grid_params: grid_parametrization.GridParametrization,
    coarsest_xyz: tuple[int, ...],
) -> None:
  """Refuses a grid that wants coarsening but admits none.

  Coarsening is per axis. An axis that cannot be halved is simply kept at full
  resolution. Two edge cases may occur:
  - A grid already at or below `coarsest_subgrid_shape` on every axis
    has nothing to coarsen: the V-cycle correctly degenerates to its
    smoother.
  - A grid above that floor which still cannot be halved (e.g., odd node extent,
    or split into per-core blocks below `_MIN_PER_CORE_EXTENT`) is refused
    here rather than silently costing a hierarchy's compile time to run weighted
    Jacobi.

  Passing this check says that a hierarchy can be built, not that the cycle
  converges on it. A quasi-one- or quasi-two-dimensional grid passes, since
  its long axes can be halved, and then stagnates or diverges; see "Known
  limitations" in the module docstring.

  Order is in x, y, z rather than array axis order.

  Args:
    grid_params: The grid parametrization.
    coarsest_xyz: The coarsest global extent per axis, in x, y, z order,
      before it is permuted into array axis order.

  Raises:
    ValueError: If no axis can be halved and the grid is not already at the
      coarsest shape, naming why each axis cannot be halved.
  """
  interior = (grid_params.core_nx, grid_params.core_ny, grid_params.core_nz)
  cores = (grid_params.cx, grid_params.cy, grid_params.cz)
  if _coarsenable_axes(interior, cores, coarsest_xyz):
    return

  # Already at the floor on every axis: nothing to coarsen, nothing wrong.
  if all(
      cores_ * extent <= coarsest_
      for extent, cores_, coarsest_ in zip(interior, cores, coarsest_xyz)
  ):
    return

  halo = grid_params.halo_width
  reasons = []
  for axis, (extent, cores_, coarsest_) in enumerate(
      zip(interior, cores, coarsest_xyz)
  ):
    name = f'dim_{axis}'
    if extent % 2:
      reasons.append(
          f'{name} is {extent}, which is odd; set `grid_size.{name}` to '
          f'{extent + 1 + 2 * halo} for an interior of {extent + 1}'
      )
    elif extent // 2 < _MIN_PER_CORE_EXTENT:
      reasons.append(
          f'{name} is {extent} per core, which halves to {extent // 2}, '
          f'below the floor of {_MIN_PER_CORE_EXTENT} cells per core; set '
          f'`grid_size.{name}` to '
          f'{2 * _MIN_PER_CORE_EXTENT + 2 * halo} or more'
      )
    else:
      # Only offer to lower the floor when there is room to lower it.
      remedy = (
          f'raise `grid_size.{name}`'  # pylint: disable=g-long-ternary
          if coarsest_ <= _MIN_COARSEST_EXTENT
          else (
              f'raise `grid_size.{name}` or lower '
              f'`coarsest_subgrid_shape.dim_{axis}` to as little as '
              f'{_MIN_COARSEST_EXTENT}'
          )
      )
      reasons.append(
          f'{name} is {extent} per core on {cores_} cores, which halves to a '
          f'global {cores_ * (extent // 2)}, below the coarsest extent '
          f'{coarsest_}; {remedy}'
      )

  raise ValueError(
      'The multigrid solver cannot halve a single axis of this grid, so its '
      "V-cycle would be weighted Jacobi with a hierarchy's compile time on "
      f'top, and got a per-core interior of {interior}. An axis is coarsened '
      f'while it is even, stays at {_MIN_PER_CORE_EXTENT} cells or more per '
      'core once halved, and keeps a global extent of at least '
      f'`coarsest_subgrid_shape`, which is {coarsest_xyz}. '
      + '; '.join(reasons)
      + f'. Note `grid_size` counts the halos, so the interior is '
      f'`grid_size - 2 * {halo}`. Coarsening is per axis, so one axis that '
      'can be halved is enough for the grid to be accepted. Accepted is not '
      'the same as converging: on a grid that keeps a thin span while its '
      'other axes are halved more than once (quasi-one- or '
      'quasi-two-dimensional), the cycle stagnates or diverges at the default '
      '`weight`. Use the Jacobi or conjugate gradient solver for a grid that '
      'cannot give an axis to halve, and for such a thin grid.'
  )


def _validate_coarsest_shape(shape: tuple[int, ...]) -> None:
  """Requires the coarsest grid to be wide enough to hold the coarse stencil.

  The Galerkin operators are not three-point. Linear prolongation paired with
  averaging restriction widens a three-point fine stencil to five points per
  axis, which cannot be represented on a coarse grid of four cells.

  Args:
    shape: The coarsest subgrid shape, in array axis order.

  Raises:
    ValueError: If any extent is below `_MIN_COARSEST_EXTENT`.
  """
  if all(extent >= _MIN_COARSEST_EXTENT for extent in shape):
    return
  raise ValueError(
      f'The multigrid solver needs a coarsest subgrid of at least '
      f'{_MIN_COARSEST_EXTENT} cells per axis, and got {shape}. The Galerkin '
      'coarse operator spans five points per axis, so a smaller grid clips it '
      'and the coarse-grid correction stops solving the problem it was handed. '
      f'Set `coarsest_subgrid_shape` to {_MIN_COARSEST_EXTENT} or more on '
      'every axis.'
  )


class MultigridSolver(base_poisson_solver.PoissonSolver):
  """Multigrid Poisson solver using V-cycle with Jacobi smoothing.

  Converges on grids whose axes are halved together. It accepts, but stagnates
  or diverges on, quasi-one- and quasi-two-dimensional grids whose long axes
  are halved more than once, and anisotropic grids; see "Known limitations" in
  the module docstring.
  """

  def __init__(
      self,
      grid_params: grid_parametrization.GridParametrization,
      kernel_op: get_kernel_fn.ApplyKernelOp,
      solver_option: poisson_solver_pb2.PoissonSolver,
      use_stretched_grid: tuple[bool, ...] = (False, False, False),
  ):
    """Initializes the multigrid solver.

    Args:
      grid_params: The grid parametrization.
      kernel_op: An object holding a library of kernel operations.
      solver_option: The solver configuration proto.
      use_stretched_grid: Whether each dimension is stretched. Accepted so
        that the factory can pass it; this solver cannot honour it and says
        so rather than returning a plausible wrong answer.

    Raises:
      NotImplementedError: If any dimension uses a stretched grid.
    """
    super().__init__(grid_params, kernel_op, solver_option)

    # The cycle carries one spacing per axis, and the coarse operators are
    # built by halving it. A stretched grid has a spacing that varies cell by
    # cell, supplied through `additional_states`, which nothing here reads.
    # Jacobi handles it, via `_generate_weights_and_modified_rhs`; until this
    # does too, refuse.
    if any(use_stretched_grid):
      raise NotImplementedError(
          'The multigrid solver does not support stretched grids: it holds a '
          'single spacing per axis and halves it on each coarsening, whereas '
          f'{tuple(use_stretched_grid)} asks for a spacing that varies per '
          'cell. Use the Jacobi or conjugate gradient solver, which read the '
          'scale factors from `additional_states`.'
      )

    mg_config = solver_option.multigrid

    # TODO: `use_a_inv` (default true) and `boundary_condition` in the
    # proto are read nowhere; honour them or reject them.
    self._num_iterations = mg_config.num_iterations
    self._n_smooth = mg_config.n_smooth
    self._weight = mg_config.weight
    self._n_coarse = mg_config.n_coarse

    # Coarsest shape: coarsening stops when halving any axis would take the
    # *global* extent below this. Named `coarsest_subgrid_shape` in the proto,
    # which reads as per-core, but the bound it expresses is on the stencil and
    # the stencil spans the global grid. The two coincide on one device, which
    # is where the value came from. Held in array axis order, like every other
    # triple here, so the proto's x, y and z are permuted rather than assumed:
    # the previous `(dim_z, dim_x, dim_y)` hard-coded `data_axis_order == 'zxy'`
    # which is the required order in TensorFlow.
    if mg_config.HasField('coarsest_subgrid_shape'):
      cs = mg_config.coarsest_subgrid_shape
      coarsest_xyz = (cs.dim_x, cs.dim_y, cs.dim_z)
    else:
      coarsest_xyz = (_MIN_COARSEST_EXTENT,) * 3
    self._coarsest_shape = tuple(
        grid_params.to_data_axis_order(*coarsest_xyz)
    )
    _validate_coarsest_shape(self._coarsest_shape)

    # Refuse a grid no axis of which can be halved. Checked here rather than
    # at the top of the constructor because it needs the coarsest shape, and
    # asked in x, y, z order (the order `coarsest_xyz` is still in) so
    # that the message can name the `grid_size` fields the caller set.
    _validate_coarsenable(grid_params, coarsest_xyz)

    # Devices per axis, in array axis order, so the hierarchy can reason about
    # the global extent rather than the per-core one.
    self._cores = tuple(
        grid_params.to_data_axis_order(
            grid_params.cx, grid_params.cy, grid_params.cz
        )
    )

  def _hierarchy(
      self,
      shape: tuple[int, ...],
      fine_operator,
      spacings: tuple[float, ...],
  ):
    """Builds the operator for every level, coarsest last.

    The coarse operators are Galerkin, `A_coarse = R A_fine P`, rather than
    the Laplacian rediscretised at twice the spacing. Rediscretisation is
    only consistent when it happens to agree with the Galerkin product, which
    it does for a piecewise constant transfer pair, where the two differ by
    exactly a factor of two and the stencils match. It does not agree for a
    linear prolongation: there the Galerkin stencil is wider than three
    points, the measured ratio drifts with the grid, and no scalar can reconcile
    them. Defining the coarse operator by the transfers removes the question.

    Each coarse operator is assembled from 1D factors (`_level_factors`) with
    `boundary_conditions`, which must be the conditions `fine_operator`
    applies; `Pressure` builds both from `_build_dp_bc`.

    Args:
      shape: The finest grid shape, unknowns only.
      fine_operator: The operator on the finest level.
      spacings: The spacing of `fine_operator` along each array axis.

    Returns:
      A list of `_Level`, finest first.
    """
    gp = self._grid_params
    lines = []
    for axis, name in enumerate(gp.data_axis_order):
      if gp.periodic_dims[axis]:
        lines.append(None)
        continue
      faces = self.boundary_conditions[_XYZ.index(name)] or (None, None)
      lines.append((
          self._cores[axis] * shape[axis],
          tuple(
              halo_exchange.BCType.DIRICHLET if face is None else face[0]
              for face in faces
          ),
      ))
    plan = _coarsening_plan(shape, self._cores, self._coarsest_shape)
    diagonals = _level_diagonals(plan, spacings)
    factors = _level_factors(plan, spacings, tuple(lines))
    halo = _make_halo(gp, self._cores)
    levels = []
    current = shape
    # One record per coarsening, plus the coarsest; level k's operator is
    # scoped `A<k>`.
    for index, (axes, diagonal) in enumerate(zip((*plan, ()), diagonals)):
      operator = fine_operator if index == 0 else functools.partial(
          _assembled_operator,
          factors=factors[index],
          halo=halo,
          grid_params=gp,
          cores=self._cores,
      )
      levels.append(
          _Level(current, _scoped(f'A{index}', operator), diagonal, axes)
      )
      current = _coarsened(current, axes)
    return levels

  def _v_cycle(self, levels, index: int, u, b):
    """Performs one V-cycle starting at `levels[index]`.

    Args:
      levels: The hierarchy from `_hierarchy`.
      index: Which level to start on, 0 being finest.
      u: The current iterate.
      b: The right hand side.

    Returns:
      The iterate after one cycle.
    """
    level = levels[index]
    operator, diagonal = level.operator, level.diagonal
    axes = level.coarsen_axes
    # Phases sit under `L<k>`, closed before descending so levels stay flat.
    scope = f'L{index}'
    with jax.named_scope(scope), jax.named_scope('pre_smooth'):
      u = _smooth(u, b, operator, diagonal, self._weight, self._n_smooth)

    if not axes:
      # Nothing coarser to fall back on, so smooth harder instead. Testing
      # the axes rather than the position in the list also rules out
      # descending through a transfer pair that would do nothing.
      # TODO: Solve here instead of smoothing. A few Jacobi sweeps
      # barely reduce the smoothest error on a coarsest grid that can still be
      # 16^3 or more, so convergence degrades as the grid grows. With the
      # factors of `_level_factors` this is an exact fast-diagonalization
      # solve (pseudo-inverse when singular); otherwise a fixed number of CG
      # iterations.
      with jax.named_scope(scope), jax.named_scope('coarsest_smooth'):
        return _smooth(
            u, b, operator, diagonal, self._weight, self._n_smooth * 4
        )

    with jax.named_scope(scope):
      with jax.named_scope('residual'):
        residual = b - operator(u)
      coarse_residual = _restrict(residual, self._exchange, axes)
    # TODO: The first pre-smoothing sweep on this zero guess computes
    # `operator(0)`; start it as `weight * b / diagonal`. Also replace the
    # Python loops here and over `num_iterations` in `solve` with
    # `lax.fori_loop`: unrolled, the trace grows with
    # `num_iterations * n_coarse**levels`.
    coarse_error = jnp.zeros_like(coarse_residual)
    for _ in range(max(self._n_coarse, 1)):
      coarse_error = self._v_cycle(
          levels, index + 1, coarse_error, coarse_residual
      )

    with jax.named_scope(scope):
      u = u + _prolongate(coarse_error, self._exchange, axes)
      with jax.named_scope('post_smooth'):
        return _smooth(u, b, operator, diagonal, self._weight, self._n_smooth)

  def solve(
      self,
      rhs: ScalarField,
      p0: ScalarField,
      mesh: jax.sharding.Mesh,
      halo_update_fn: Callable[[ScalarField], ScalarField] | None = None,
      additional_states: dict[str, jax.Array] | None = None,
  ) -> base_poisson_solver.PoissonSolverSolution:
    """Solves the Poisson equation with multigrid V-cycles.

    The halos are stripped on the way in and restored on the way out, so the
    cycle works on unknowns alone, with the boundary conditions applied by
    `halo_update_fn` inside the fine operator and carried by the boundary rows
    of the assembled coarse ones. The transfers reach one cell past
    each face and get it from an exchange of their own, at that level's shape
    and a halo width of one, so the coarse grids are partitioned too: at an
    inter-device seam the plane is the neighbour's, at a face of the domain it
    is the boundary condition's.

    Coarsening is per axis: each level halves the axes that can be halved and
    leaves the rest, so an axis too short or too odd to coarsen stops itself
    rather than the hierarchy. The depth is currently capped at
    `_MAX_COARSENINGS`.

    The bottom of the hierarchy is smoothed rather than solved, so how small
    the coarsest grid gets is a cost in convergence per cycle rather than an
    error. An axis that never coarsens keeps its full extent there, which on
    a quasi-two-dimensional grid is the bulk of what the bottom level holds.

    The cycle is not guaranteed to converge on every grid the constructor
    accepts. On a quasi-two-dimensional grid whose long axes are halved twice
    it diverges at the default weight, and on a quasi-one-dimensional grid it
    stagnates; see "Known limitations" in the module docstring. Nothing here
    checks for that: the cycles are run to `num_iterations` regardless, and a
    diverged solve returns `inf` or NaN in the solution and the residual norm
    rather than raising, so a caller on such a grid has to check the returned
    residual itself.

    Args:
      rhs: The right hand side.
      p0: The initial guess.
      mesh: The device mesh.
      halo_update_fn: The boundary conditions. Defaults to homogeneous
        Neumann, matching the other solvers.
      additional_states: Not used; a stretched grid is rejected in
        `__init__` rather than silently ignored here.

    Returns:
      The solution, the residual norm and the cycle count.
    """
    del additional_states

    halo = self._grid_params.halo_width
    interior = (slice(halo, -halo),) * 3

    if halo_update_fn is None:
      halo_update_fn = base_poisson_solver._halo_update_homogeneous_neumann(  # pylint: disable=protected-access
          mesh, self._grid_params
      )

    def fine_operator(unknowns: jnp.ndarray) -> jnp.ndarray:
      """The Laplacian subject to the configured boundary conditions.

      Deliberately the same composition conjugate gradient uses: pad the
      unknowns back out to a full array, let `halo_update_fn` fill the halos
      with whatever the boundary conditions say, take the Laplacian, discard
      the halos again. The cycle sees only unknowns; the conditions live
      entirely in this function, and the Galerkin construction carries them
      to every coarser level.

      Args:
        unknowns: The interior field.

      Returns:
        The operator applied to it, interior only.
      """
      padded = jnp.pad(unknowns, ((halo, halo),) * 3)
      result = self._laplacian(padded, halo_update=halo_update_fn)
      return halo_exchange.set_halos_to_zero(
          result, halo, self._grid_params
      )[interior]

    # The transfers have to agree with the operator about what lies outside
    # each face. While they assumed Dirichlet regardless, a Neumann problem
    # converged two to three orders of magnitude worse than a Dirichlet one
    # and degraded as the grid grew.
    if not self.boundary_conditions:
      raise ValueError(
          'The multigrid solver needs the boundary conditions the problem is '
          'posed with, and `boundary_conditions` is empty. `solve` is given a '
          'halo update, which applies them but cannot be asked what they are, '
          'and the coarse levels exchange at their own shapes so they cannot '
          'reuse it. `Pressure` sets this from `_build_dp_bc`; a caller '
          'constructing the solver directly must set it too.'
      )
    # pylint: disable=g-bad-todo
    # TODO: Pass the exchange to `_hierarchy` and `_v_cycle` explicitly
    # rather than storing it on `self` inside a traced function.
    self._exchange = _make_exchange(
        mesh, self._grid_params, self.boundary_conditions
    )

    # TODO: With no Dirichlet face the operator is singular and nothing
    # removes the mean: any mean in `b` cannot be reduced, so the residual
    # floors and `x` drifts by a constant every sweep. Remove the global mean
    # from `b` in that case, as conjugate gradient's `reprojection` does.
    b = rhs[interior]
    x = p0[interior]

    gp = self._grid_params
    spacings = tuple(
        {'x': gp.dx, 'y': gp.dy, 'z': gp.dz}[name]
        for name in gp.data_axis_order
    )
    levels = self._hierarchy(b.shape, fine_operator, spacings)
    for _ in range(self._num_iterations):
      with jax.named_scope('vcycle'):
        x = self._v_cycle(levels, 0, x, b)

    with jax.named_scope('final_residual'):
      residual = b - fine_operator(x)
    # Restore the halos which were zeroed by `jnp.pad`.
    # `velocity.correction_step` takes a centred difference of the returned
    # field with no exchange in between, so a cleared halo becomes a one-sided
    # jump at every interface instead of a gradient.
    return {
        base_poisson_solver.X: halo_update_fn(
            jnp.pad(x, ((halo, halo),) * 3)
        ),
        # Reduced across devices, not a local sum: with `out_specs=P()` an
        # unreduced norm silently returns whichever shard the caller happens
        # to read. `global_dot` rather than `compute_norm`, which all-gathers
        # to produce a scalar. `residual` is interior-only (both `b` and the
        # operator's output carry the unknowns alone) so no cell is counted
        # twice and the halos need no clearing first.
        base_poisson_solver.RESIDUAL_L2_NORM: jnp.sqrt(
            common_ops.global_dot(residual, residual, mesh)
        ),
        base_poisson_solver.ITERATIONS: jnp.asarray(
            self._num_iterations, jnp.int32
        ),
    }
