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
import jax
import jax.lax as lax
import jax.numpy as jnp
from equinox.internal import ω
from jaxtyping import Array, ArrayLike, Float, Inexact, PyTree

from ._custom_types import sentinel
from ._misc import inexact_asarray, num_columns
from ._norm import quad_form, tree_dot_columns
from ._operator import (
    AbstractLinearOperator,
    is_hermitian,
    linearise,
    matmat,
    TangentLinearOperator,
)
from ._solve import (
    AbstractLinearSolver,
    assumed_full_rank,
    check_truncated_derivative,
    linear_solve,
    partial_isometry_fast_path,
)
from ._solver import AutoLinearSolver


def _is_none(x):
    return x is None


# Below, `matrix` and `x` are matrices of vectors, as in `matmat`: every leaf has one
# extra trailing axis, indexing the columns.
def _solve(operator, matrix, state, options, solver, throw):
    def solve(v):
        return linear_solve(
            operator, v, solver, state=state, options=options, throw=throw
        ).value

    return jax.vmap(solve, in_axes=-1, out_axes=-1)(matrix)


@eqx.filter_custom_jvp
def _inv_quad(operator, matrix, state, options, solver, throw):
    return tree_dot_columns(
        matrix, _solve(operator, matrix, state, options, solver, throw)
    )


@_inv_quad.def_jvp
def _inv_quad_jvp(primals, tangents):
    operator, x, state, options, solver, throw = primals
    t_operator, t_x, _, _, _, _ = tangents

    # With `W = A⁺X` and `A` Hermitian (so `A⁺ᴴ = A⁺`),
    #
    # d(XᴴA⁺X) = Xᴴ (A⁺)' X + G + Gᴴ, where G = X'ᴴW,
    #
    # and the derivative of the pseudoinverse (as in `_linear_solve_jvp`) is
    #
    # (A⁺)' = -A⁺A'A⁺ + A⁺A⁺ᴴA'ᴴ(I - AA⁺) + (I - A⁺A)A'ᴴA⁺ᴴA⁺.
    #
    # The first term gives `-WᴴA'W`, a matvec per column against the solution we
    # already have. With `R = (I - AA⁺)X = X - AW` and `Y = A⁺W`, the other two give
    # `YᴴA'ᴴR + RᴴA'ᴴY`, which vanish when `A` is nonsingular. Tangents preserve the
    # properties of their primal, and thus `A'` must be Hermitian too, so these two
    # terms are `G + Gᴴ` with `G = RᴴA'Y`. (For a single column, `G + Gᴴ = 2 Re(G)`.)
    #
    # The primal solve respects `throw`; the tangent solve uses `throw=True`, as there
    # is nowhere to pipe its error (see `_linear_solve_jvp`).
    w = _solve(operator, x, state, options, solver, throw)
    out = tree_dot_columns(x, w)
    t_out = jnp.zeros_like(out)
    if any(t is not None for t in jax.tree.leaves(t_x, is_leaf=_is_none)):
        t_x = jax.tree.map(eqxi.materialise_zeros, x, t_x, is_leaf=_is_none)
        g = tree_dot_columns(t_x, w)
        t_out = t_out + (g + g.conj().T)
    if any(t is not None for t in jax.tree.leaves(t_operator, is_leaf=_is_none)):
        check_truncated_derivative(solver, operator)
        t_operator = linearise(TangentLinearOperator(operator, t_operator))
        t_out = t_out - quad_form(t_operator, w)
        # As in `_linear_solve_jvp`, the correction is exactly zero if the operator is
        # full rank, whether guaranteed by its tags or structure or assumed by the
        # solver.
        if not assumed_full_rank(solver, operator):
            r = (x**ω - matmat(operator, w) ** ω).ω
            y = _solve(operator, w, state, options, solver, True)
            g = tree_dot_columns(r, matmat(t_operator, y))
            t_out = t_out + (g + g.conj().T)
    return out, t_out


def inv_quad(
    operator: AbstractLinearOperator,
    vector: PyTree[ArrayLike],
    solver: AbstractLinearSolver = AutoLinearSolver(well_posed=True),
    *,
    options: dict[str, Any] | None = None,
    state: PyTree[Any] = sentinel,
    throw: bool = True,
) -> Float[Array, ""] | Inexact[Array, "k k"]:
    r"""Computes the inverse quadratic form $x^\mathrm{H} A^\dagger x$ of a Hermitian
    operator $A$, where $A^\dagger$ is its (pseudo)inverse.

    (Strictly, for complex $x$ this is a Hermitian form rather than a quadratic form,
    and it is the *dual* Hermitian form of $A$: the Hermitian form of $A^\dagger$.)

    This is the quadratic term of a Gaussian log-likelihood (the squared Mahalanobis
    distance). The operator must be Hermitian (real symmetric included); if it is
    singular then the pseudoinverse is used, as in [`lineax.linear_solve`][] with the
    same solver. Its derivatives are cheaper than those of
    `tree_dot(x, linear_solve(A, x).value)`: differentiating with respect to the
    operator costs a matvec rather than a second linear solve.

    **Arguments:**

    - `operator`: the Hermitian linear operator $A$.
    - `vector`: the vector $x$. Should have the structure of `operator.in_structure()`.
        Alternatively, a matrix $X$ whose $k$ columns are vectors: every leaf has one
        extra trailing axis, of the same size $k$ on every leaf; see below.
    - `solver`: the linear solver to use. Defaults to
        `AutoLinearSolver(well_posed=True)`.
    - `options`: additional options passed to the solver. Defaults to `None`.
    - `state`: if passed, this should be the state of the solver, as initialised by
        `solver.init(operator, options)`. If not passed then it will be initialised,
        with gradients stopped through the operator (as in [`lineax.linear_solve`][]).
    - `throw`: as [`lineax.linear_solve`][]. Defaults to `True`.

    **Returns:**

    A real scalar array. If `vector` is a matrix $X$, then the $k \times k$ array
    $X^\mathrm{H} A^\dagger X$, as `X.conj().T @ jnp.linalg.solve(A, X)` would give
    (Hermitian, and real if the inputs are real). For example, with `X` the
    cross-covariance between training and test points, this is the term subtracted in
    a Gaussian process's posterior covariance. This uses $k$ solves, and its
    derivatives are as cheap as above. (For only the diagonal, e.g. variances,
    `jax.vmap` over the columns instead.)
    """
    if eqx.is_array(operator):
        raise ValueError(
            "`lineax.inv_quad(operator=...)` should be an "
            "`AbstractLinearOperator`, not a raw JAX array. If you are trying to pass "
            "a matrix then this should be passed as "
            "`lineax.MatrixLinearOperator(matrix)`."
        )
    if not is_hermitian(operator):
        raise ValueError(
            "`lineax.inv_quad` requires a Hermitian operator. For a "
            "non-Hermitian operator, take the inner product of `vector` with "
            "`lineax.linear_solve(operator, vector).value` instead."
        )
    if options is None:
        options = {}
    if "preconditioner" in options:
        # As in `linear_solve`: a preconditioner never changes the solution, so stop its
        # gradient rather than let the `nondifferentiable` guard below raise.
        dynamic_pre, static_pre = eqx.partition(options["preconditioner"], eqx.is_array)
        options = {
            **options,
            "preconditioner": eqx.combine(lax.stop_gradient(dynamic_pre), static_pre),
        }
    vector = jax.tree.map(inexact_asarray, vector)
    try:
        k = num_columns(vector, operator.in_structure())
    except ValueError as e:
        e.add_note(
            "`lineax.inv_quad(vector=...)` should have the structure of "
            "`operator.in_structure()`, optionally with one extra trailing axis "
            "(of the same size on every leaf) indexing several vectors."
        )
        raise
    is_matrix = k is not None
    if k == 0:
        # No vectors, so nothing to solve. (A batched solve of size zero fails.)
        dtypes = [x.dtype for x in jax.tree.leaves((vector, operator.out_structure()))]
        return jnp.zeros((0, 0), jnp.result_type(*dtypes))
    matrix = vector if is_matrix else jax.tree.map(lambda v: v[..., None], vector)
    # For a partial isometry `linear_solve` never uses the state, so don't factorise.
    if state is sentinel and not partial_isometry_fast_path(solver, operator, options):
        dynamic_operator, static_operator = eqx.partition(operator, eqx.is_array)
        stopped_operator = eqx.combine(
            lax.stop_gradient(dynamic_operator), static_operator
        )
        state = solver.init(stopped_operator, options)
    dynamic_state, static_state = eqx.partition(state, eqx.is_array)
    state = eqx.combine(lax.stop_gradient(dynamic_state), static_state)
    options = eqxi.nondifferentiable(
        options, name="`lineax.inv_quad(..., options=...)`"
    )
    solver = eqxi.nondifferentiable(solver, name="`lineax.inv_quad(..., solver=...)`")
    out = _inv_quad(operator, matrix, state, options, solver, throw)
    return out if is_matrix else out[0, 0].real
