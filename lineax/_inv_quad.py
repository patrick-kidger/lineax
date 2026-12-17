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
import jax.tree_util as jtu
from equinox.internal import ω
from jaxtyping import Array, ArrayLike, Float, Inexact, PyTree

from ._custom_types import sentinel
from ._misc import inexact_asarray
from ._norm import tree_dot
from ._operator import (
    AbstractLinearOperator,
    is_full_rank,
    is_hermitian,
    linearise,
    TangentLinearOperator,
)
from ._solve import (
    AbstractLinearSolver,
    check_rank_compat,
    linear_solve,
    partial_isometry_fast_path,
)
from ._solver import AutoLinearSolver


def _is_none(x):
    return x is None


# Below, each leaf of `matrix` has one extra trailing axis, indexing its columns.
def _solve(matrix, operator, state, options, solver, throw):
    def solve(v):
        return linear_solve(
            operator, v, solver, state=state, options=options, throw=throw
        ).value

    return jax.vmap(solve, in_axes=-1, out_axes=-1)(matrix)


def _mv(operator, matrix):
    return jax.vmap(operator.mv, in_axes=-1, out_axes=-1)(matrix)


def _gram(x, y):
    # `out[i, j] = x[..., i]ᴴ y[..., j]`, i.e. `xᴴ y`, which XLA computes as a matmul.
    return jax.vmap(jax.vmap(tree_dot, (None, -1)), (-1, None))(x, y)


def _plus_adjoint(g):
    return g + g.conj().T


@eqx.filter_custom_jvp
def _hermitian_quad(x, operator):
    # `XᴴBX` for a Hermitian operator `B`.
    return _gram(x, _mv(operator, x))


@_hermitian_quad.def_jvp
def _hermitian_quad_jvp(primals, tangents):
    # As `B` is Hermitian, `XᴴBX' = ((BX)ᴴX')`, so differentiating with respect to `X`
    # reuses `BX` rather than computing `BX'`. This saves a matvec in each second-order
    # derivative of `inv_quad`, where `B = A'`.
    x, operator = primals
    t_x, t_operator = tangents
    bx = _mv(operator, x)
    out = _gram(x, bx)
    t_out = jnp.zeros_like(out)
    if any(t is not None for t in jtu.tree_leaves(t_x, is_leaf=_is_none)):
        t_x = jtu.tree_map(eqxi.materialise_zeros, x, t_x, is_leaf=_is_none)
        t_out = t_out + _plus_adjoint(_gram(t_x, bx))
    if any(t is not None for t in jtu.tree_leaves(t_operator, is_leaf=_is_none)):
        t_operator = linearise(TangentLinearOperator(operator, t_operator))
        t_out = t_out + _gram(x, _mv(t_operator, x))
    return out, t_out


@eqx.filter_custom_jvp
def _inv_quad(matrix, operator, state, options, solver, throw):
    return _gram(matrix, _solve(matrix, operator, state, options, solver, throw))


@_inv_quad.def_jvp
def _inv_quad_jvp(primals, tangents):
    x, operator, state, options, solver, throw = primals
    t_x, t_operator, _, _, _, _ = tangents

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
    w = _solve(x, operator, state, options, solver, throw)
    out = _gram(x, w)
    t_out = jnp.zeros_like(out)
    if any(t is not None for t in jtu.tree_leaves(t_x, is_leaf=_is_none)):
        t_x = jtu.tree_map(eqxi.materialise_zeros, x, t_x, is_leaf=_is_none)
        t_out = t_out + _plus_adjoint(_gram(t_x, w))
    if any(t is not None for t in jtu.tree_leaves(t_operator, is_leaf=_is_none)):
        t_operator = linearise(TangentLinearOperator(operator, t_operator))
        t_out = t_out - _hermitian_quad(w, t_operator)
        # As in `_linear_solve_jvp`, the correction is exactly zero if the operator is
        # declared full rank, whether or not the solver assumes it.
        if not (solver.assume_full_rank() or is_full_rank(operator)):
            r = (x**ω - _mv(operator, w) ** ω).ω
            y = _solve(w, operator, state, options, solver, True)
            t_out = t_out + _plus_adjoint(_gram(r, _mv(t_operator, y)))
    return out, t_out


def _is_matrix(vector, operator) -> bool:
    leaves, treedef = jtu.tree_flatten(vector)
    struct_leaves, struct_treedef = jtu.tree_flatten(operator.in_structure())
    shapes = [jnp.shape(x) for x in leaves]
    expected = [s.shape for s in struct_leaves]
    if treedef == struct_treedef:
        if shapes == expected:
            return False
        if (
            len(shapes) > 0
            and all(s[:-1] == e for s, e in zip(shapes, expected))
            and len({s[-1:] for s in shapes}) == 1
        ):
            return True
    raise ValueError(
        "`lineax.inv_quad(vector=...)` should have the structure of "
        "`operator.in_structure()`, optionally with one extra trailing axis (of the "
        "same size on every leaf) indexing several vectors."
    )


def inv_quad(
    vector: PyTree[ArrayLike],
    operator: AbstractLinearOperator,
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

    - `vector`: the vector $x$. Should have the structure of `operator.in_structure()`.
        Alternatively, a matrix $X$ whose $k$ columns are vectors: every leaf has one
        extra trailing axis, of the same size $k$ on every leaf; see below.
    - `operator`: the Hermitian linear operator $A$.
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
    vector = jtu.tree_map(inexact_asarray, vector)
    is_matrix = _is_matrix(vector, operator)
    if is_matrix and jtu.tree_leaves(vector)[0].shape[-1] == 0:
        # No vectors, so nothing to solve. (A batched solve of size zero fails.)
        dtypes = [x.dtype for x in jtu.tree_leaves((vector, operator.out_structure()))]
        return jnp.zeros((0, 0), jnp.result_type(*dtypes))
    matrix = vector if is_matrix else jtu.tree_map(lambda v: v[..., None], vector)
    check_rank_compat(solver, operator)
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
    out = _inv_quad(matrix, operator, state, options, solver, throw)
    return out if is_matrix else out[0, 0].real
