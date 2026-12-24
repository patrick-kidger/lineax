# Copyright 2023 Google LLC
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

from typing import Any

import equinox as eqx
import equinox.internal as eqxi
import jax.lax as lax
import jax.numpy as jnp
from jaxtyping import Array

from ._custom_types import sentinel
from ._operator import (
    AbstractLinearOperator,
    IdentityLinearOperator,
    in_dtype,
    is_hermitian,
    is_negative_semidefinite,
    is_positive_semidefinite,
    is_semidefinite,
    rank_range,
    TangentLinearOperator,
    trace,
)
from ._solve import (
    AbstractDirectLinearSolver,
    check_truncated_derivative,
    invert,
    is_empty,
    partial_isometry_fast_path,
)
from ._solver import AutoLinearSolver
from ._solver.normal import Normal


def _det_sign_error_msg(
    solver: "AbstractDirectLinearSolver | Normal",
    operator: AbstractLinearOperator,
) -> str:
    if isinstance(solver, Normal):
        return (
            "`lx.determinant` with `Normal`: sign of the determinant is not "
            "recoverable — the gram matrix construction destroys sign information. "
            "To recover the sign of a full-rank rectangular matrix's "
            "pseudodeterminant, use `lx.QR()`."
        )
    return (
        f"`lx.determinant` with `{type(solver).__name__}`: sign of the determinant "
        "is not available from this solver's factorisation. "
        "For Hermitian matrices (including rank-deficient ones) use `lx.HEVD()`, "
        "which returns the pseudodeterminant sign. "
        "For non-Hermitian rank-deficient matrices, lineax does not support "
        "pseudodeterminant sign recovery; use `jnp.linalg.eig` directly."
    )


def _hermitian_partial_isometry_slogdet(
    operator: AbstractLinearOperator,
    solver: "AbstractDirectLinearSolver | Normal",
) -> tuple[Array, Array]:
    """`slogdet` of a Hermitian partial isometry, without a factorisation.

    Its eigenvalues are all in `{-1, 0, 1}`, so `logabsdet` is zero, and the sign
    `HEVD` would return is `(-1)**q`, for `q` the number of `-1`s. With `p` the number
    of `1`s, `trace(A) = p - q` and `rank = p + q`, so `q = (rank - trace(A)) / 2`.
    The rank is known statically if `rank_range` is exact, as it always is when the
    solver assumes that the operator is full rank (see `partial_isometry_fast_path`).
    Otherwise it is `|trace(A)|` if the operator is semidefinite (as then `p` or `q` is
    zero), and failing that `trace(A @ A) = ||A||_F**2`. Both traces only need
    diagonals, so structured operators keep their fast paths, and even a dense one costs
    `O(n**2)` rather than an `O(n**3)` eigendecomposition.
    """
    dtype = in_dtype(operator)
    logabsdet = jnp.zeros((), dtype=jnp.finfo(dtype).dtype)
    # (See `slogdet` for why the identity is checked separately.)
    if isinstance(operator, IdentityLinearOperator) or is_positive_semidefinite(
        operator
    ):
        return jnp.ones((), dtype=dtype), logabsdet
    # (If the solver assumes that the operator is full rank then `rank_range` is exact.)
    lo, hi = rank_range(operator)
    if is_negative_semidefinite(operator) and lo == hi:
        return jnp.asarray((-1) ** lo, dtype=dtype), logabsdet
    t = jnp.real(trace(operator))
    if lo == hi:
        rank = lo
    elif is_semidefinite(operator):
        rank = jnp.abs(t)
    else:
        # `A` is Hermitian, so `A @ A = A^H @ A`.
        rank = jnp.real(trace(operator @ operator))
    q = jnp.round((rank - t) / 2)
    sign = jnp.where(q % 2 == 1, -1, 1).astype(dtype)
    return sign, logabsdet


@eqx.filter_custom_jvp
def _slogdet(operator, solver, options, state):
    return solver.slogdet(state, options)


@_slogdet.def_jvp
def _slogdet_jvp(primals, tangents):
    operator, solver, options, state = primals
    t_operator, _, _, _ = tangents
    check_truncated_derivative(solver, operator)

    custom = solver.slogdet_jvp(operator, t_operator, state, options)
    if custom is not None:
        return custom

    # Not `solver.slogdet(state, options)`: `state` has no derivative, so under
    # higher-order differentiation neither would this output.
    sign, lad = _slogdet(operator, solver, options, state)

    # The default rule: d(lad)/dA = trace(A† dA), where A† is the pseudoinverse.
    # operator is the only differentiable argument, so t_operator is always present.
    #
    # `invert` shares this primal's factorised state, and composing it with the
    # tangent operator lets `lx.trace` dispatch on structure: `invert` propagates the
    # inversion-closed tags and the tangent operator inherits its primal's, so for a
    # diagonal operator this is one solve and an elementwise product. With no
    # structure, `diagonal(ComposedLinearOperator)` falls back to one solve per
    # column of the materialised tangent -- the same work as a hand-rolled loop.
    #
    # `throw=True` mirrors `linear_solve`'s own JVP rule (see `_linear_solve_jvp`): a
    # failed tangent solve has nowhere to pipe an error result, so we surface it
    # loudly rather than silently returning a `nan` gradient. Pseudoinverse solvers
    # (SVD, HEVD, ...) never raise here, so the pseudodeterminant path is unchanged.
    # This applies to the default rule only: a solver with its own `slogdet_jvp` may
    # instead return a non-finite gradient for a singular operator, where
    # `d log|det A|` genuinely does not exist.
    dA = TangentLinearOperator(operator, t_operator)
    inverse = invert(operator, solver, options=options, state=state, throw=True)
    lad_dot = trace(inverse @ dA)

    if jnp.issubdtype(lad_dot.dtype, jnp.complexfloating):
        # For complex A: sign carries the imaginary part of the trace
        sign_dot = (lad_dot - jnp.real(lad_dot).astype(lad_dot.dtype)) * sign
        lad_dot = jnp.real(lad_dot)
    else:
        sign_dot = jnp.zeros_like(sign)

    return (sign, lad), (sign_dot, lad_dot)


def slogdet(
    operator: AbstractLinearOperator,
    solver: "AbstractDirectLinearSolver | Normal" = AutoLinearSolver(well_posed=True),
    *,
    options: dict[str, Any] | None = None,
    state: Any = sentinel,
) -> tuple[Array, Array]:
    """Compute `(sign, log|det(operator)|)` using the given direct solver.

    Follows the same convention as `numpy.linalg.slogdet`, except that solvers which
    allow rank deficiency (e.g. [`lineax.SVD`][], or
    [`lineax.AutoLinearSolver`][]`(well_posed=False)`) return the pseudo-determinant of
    a singular operator.

    **Arguments:**

    - `operator`: a linear operator.
    - `solver`: an [`lineax.AbstractDirectLinearSolver`][] or [`lineax.Normal`][].
        Defaults to [`lineax.AutoLinearSolver`][]`(well_posed=True)`, matching
        [`lineax.linear_solve`][].
    - `options`: any extra options to pass to the solver.
    - `state`: if provided, use this pre-computed factorised state instead of
        calling `solver.init`. Allows multiple determinant computations to share
        the same factorisation. This should be the result of calling
        [`lineax.AbstractLinearSolver.init`][] on the same `operator`. Derivatives are
        with respect to `operator` only, and not `state`.

    **Returns:**

    A 2-tuple of `(sign, logabsdet)`. `sign` is `nan` when the solver cannot
    recover it cheaply (e.g. [`lineax.SVD`][] on a full-rank square matrix, or
    [`lineax.Normal`][]).

    Where [`lineax.partial_isometry_tag`][] lets the solver be skipped (see there),
    `logabsdet` is exactly `0`, so if only `logabsdet` is used under JIT, no
    factorisation is computed. The `sign` still needs the solver, unless the operator is
    also Hermitian (e.g. an orthogonal projector or a reflection).
    """
    if eqx.is_array(operator):
        raise ValueError(
            "`lineax.slogdet(operator=...)` should be an `AbstractLinearOperator`, not "
            "a raw JAX array. If you are trying to pass a matrix then this should be "
            "passed as `lineax.MatrixLinearOperator(matrix)`."
        )
    if not isinstance(solver, AbstractDirectLinearSolver | Normal):
        raise TypeError(
            "`lx.slogdet` requires a direct solver: an "
            "`lx.AbstractDirectLinearSolver`, or `lx.Normal` wrapping one. Got "
            f"`{type(solver).__name__}`, which has no factorisation to compute a "
            "determinant from."
        )
    if options is None:
        options = {}
    partial_isometry = partial_isometry_fast_path(solver, operator, options)
    # The (pseudo)determinant of a partial isometry has unit modulus, but its sign is
    # cheap only if it is also Hermitian: a reflection has determinant -1 while a
    # unitary operator any unit complex number.
    #
    # The identity is only considered Hermitian (and positive semidefinite) when its
    # input and output structures match, but its determinant is `1` either way. The
    # same goes for an operator of size zero, whose determinant is the empty product.
    if partial_isometry and (
        isinstance(operator, IdentityLinearOperator)
        or is_empty(operator)
        or is_hermitian(operator)
    ):
        return _hermitian_partial_isometry_slogdet(operator, solver)
    if state is sentinel:
        dynamic_op, static_op = eqx.partition(operator, eqx.is_array)
        stopped_op = eqx.combine(lax.stop_gradient(dynamic_op), static_op)
        state = solver.init(stopped_op, options)
    dynamic_state, static_state = eqx.partition(state, eqx.is_array)
    state = eqx.combine(lax.stop_gradient(dynamic_state), static_state)
    state = eqxi.nondifferentiable(state, name="`lx.slogdet` state")
    options = eqxi.nondifferentiable(options, name="`lineax.slogdet(..., options=...)`")
    solver = eqxi.nondifferentiable(solver, name="`lineax.slogdet(..., solver=...)`")
    sign, logabsdet = _slogdet(operator, solver, options, state)
    if partial_isometry:
        # Returning a constant here (rather than the solver's own, numerically
        # near-zero, value) means that under JIT, a caller that uses only `logabsdet`
        # leaves the factorisation dead, and XLA eliminates it through DCE.
        logabsdet = jnp.zeros_like(logabsdet)
    return sign, logabsdet


def determinant(
    operator: AbstractLinearOperator,
    solver: "AbstractDirectLinearSolver | Normal" = AutoLinearSolver(well_posed=True),
    *,
    options: dict[str, Any] | None = None,
    state: Any = sentinel,
    throw: bool = True,
) -> Array:
    """Compute det(operator) using the given direct solver.

    **Arguments:**

    - `operator`: a linear operator.
    - `solver`: an [`lineax.AbstractDirectLinearSolver`][] or [`lineax.Normal`][].
        Defaults to [`lineax.AutoLinearSolver`][]`(well_posed=True)`, matching
        [`lineax.linear_solve`][].
    - `options`: any extra options to pass to the solver.
    - `state`: if provided, use this pre-computed factorised state instead of
        calling `solver.init`. Allows multiple determinant computations to share
        the same factorisation. This should be the result of calling
        [`lineax.AbstractLinearSolver.init`][] on the same `operator`. Derivatives are
        with respect to `operator` only, and not `state`.
    - `throw`: if `True` (the default), raise an error when the sign of the
        determinant is not available (e.g. when using [`lineax.Normal`][] or
        [`lineax.SVD`][] on a full-rank square matrix). If `False`, a `nan`
        result is returned silently.

    **Returns:**

    A scalar array equal to the determinant.
    """
    if eqx.is_array(operator):
        raise ValueError(
            "`lineax.determinant(operator=...)` should be an `AbstractLinearOperator`, "
            "not a raw JAX array. If you are trying to pass a matrix then this should "
            "be passed as `lineax.MatrixLinearOperator(matrix)`."
        )
    if options is None:
        options = {}
    sign, lad = slogdet(operator, solver, options=options, state=state)
    # `lad` is always real; cast `exp(lad)` to `sign`'s dtype so the product is
    # well-typed under strict dtype promotion when `sign` is complex.
    det = sign * jnp.exp(lad).astype(sign.dtype)
    if throw:
        msg = _det_sign_error_msg(solver, operator)
        det = eqx.error_if(det, jnp.isnan(sign), msg)
    return det
