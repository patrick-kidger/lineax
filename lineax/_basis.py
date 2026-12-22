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

"""Lazy orthonormal bases for the row space and null space of an operator.

Each solver reads its basis `Z` off its factorisation (`solver.basis`), as a plain
linear operator. This module wraps it in a primitive, one per space, so that `Z` and
`Zᴴ` are applied with derivatives defined under an explicit gauge, rather than by
differentiating through the factorisation.
"""

import functools as ft
from typing import Any, Literal

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.interpreters.ad as ad
import jax.lax as lax
import jax.numpy as jnp
import jax.tree_util as jtu
from equinox.internal import ω
from jaxtyping import Array, ArrayLike, PyTree

from ._custom_types import sentinel
from ._misc import strip_weak_dtype, to_shapedarray, to_struct
from ._operator import (
    AbstractLinearOperator,
    FunctionLinearOperator,
    IdentityLinearOperator,
    in_dtype,
    is_hermitian,
    is_unitary,
    linearise,
    TangentLinearOperator,
)
from ._solve import (
    AbstractDirectLinearSolver,
    AbstractLinearSolver,
    check_rank_compat,
    check_truncated_derivative,
    linear_solve,
    partial_isometry_fast_path,
)
from ._solver import AutoLinearSolver
from ._tags import partial_isometry_tag, unitary_tag


_Space = Literal["row", "null"]


#
# Primitives
#
# Both primitives take `(operator, state, vector, options, solver, adjoint, throw)` and
# apply `Z` (or `Zᴴ`, if `adjoint`) to `vector`, where `Z = solver.basis(state, options,
# space)`.
#
# `adjoint` is a flag, rather than riding on the state as for `linear_solve`. The
# adjoint of `A⁺` is the solve against `Aᴴ`, because inverse commutes with adjoint; but
# "basis of" does not. The state for `Aᴴ` has as its bases the range and left null
# space of `A`, not `Zᴴ`, which is the analysis map from the domain to the
# coefficients.
#
# Every rule re-binds a primitive rather than calling `_basis_mv`. This is what keeps
# autodiff from descending into the factorisation (whose own rules are either missing,
# e.g. `ormqr` has no JVP, or singular at repeated singular values).
#


def _primitive(space: _Space):
    return _row_space_mv_p if space == "row" else _null_space_mv_p


def _bind(space: _Space, operator, state, vector, options, solver, adjoint, throw):
    (out,) = eqxi.filter_primitive_bind(
        _primitive(space), operator, state, vector, options, solver, adjoint, throw
    )
    return out


def _basis_mv(space: _Space, operator, state, vector, options, solver, adjoint, throw):
    del operator, throw
    basis = solver.basis(state, options, space)
    assert basis is not None  # Handled in `_basis`, before binding.
    # `basis.H` transposes `basis` by `jax.linear_transpose` of its mv, which runs
    # forward here, inside the impl. This is the only inner transposition, and is the
    # reason for the `ormqr` transpose rule in `_solver/qr.py`.
    return (basis.H.mv(vector) if adjoint else basis.mv(vector),)


def _basis_mv_abstract_eval(
    space: _Space, operator, state, vector, options, solver, adjoint, throw
):
    state, vector, options, solver = jtu.tree_map(
        to_struct, (state, vector, options, solver)
    )
    out = eqx.filter_eval_shape(
        _basis_mv, space, operator, state, vector, options, solver, adjoint, throw
    )
    return jtu.tree_map(to_shapedarray, out)


def _is_none(x: Any) -> bool:
    return x is None


def _is_undefined(x: Any) -> bool:
    return isinstance(x, ad.UndefinedPrimal)


def _keep_undefined(v: Any, ct: Any) -> Any:
    if _is_undefined(v):
        return ct
    else:
        return None


def _adjoint_pinv(operator, state, vector, options, solver):
    """`(A⁺)ᴴ v`, as the solve against `Aᴴ` reusing the factorisation of `A`."""
    if is_hermitian(operator):
        adjoint_state, adjoint_options = state, options
    else:
        adjoint_state, adjoint_options = solver.conj(*solver.transpose(state, options))
    return linear_solve(
        operator.H,
        vector,
        solver,
        state=adjoint_state,
        options=adjoint_options,
        throw=True,
    ).value


def _basis_mv_jvp(space: _Space, primals, tangents):
    # Differentiating a basis is only defined up to a gauge: `Z` and `ZG`, for unitary
    # `G`, span the same subspace. We fix the horizontal gauge `ZᴴŻ = 0`, which gives
    #
    #   null: Ż = -A⁺ A' Z                 (from `AZ = 0`)
    #   row:  Ż = (I - ZZᴴ) A'ᴴ (A⁺)ᴴ Z    (the same, applied to the range of `Aᴴ`)
    #
    # where ' denotes tangents. No spectral gap `σᵢ² - σⱼ²` appears, unlike in the
    # derivatives of `lax`'s SVD, so repeated singular values (e.g. the conjugate pairs
    # of a circulant) are harmless. The derivative of the projector `ZZᴴ` is then
    # exactly Golub-Pereyra's, `Ṗ = ŻZᴴ + ZŻᴴ`, with no further term; this is
    # deliberate. A masked column of `Z` is zero, so its tangent is zero too.
    #
    # As for `linear_solve`, the tangent solves use `throw=True`, as there is nowhere to
    # pipe their error.
    operator, state, vector, options, solver, adjoint, throw = primals
    t_operator, _, t_vector, _, _, _, _ = tangents
    bind = ft.partial(_bind, space, operator, state)
    out = bind(vector, options, solver, adjoint, throw)

    if any(t is not None for t in jtu.tree_leaves(t_vector, is_leaf=_is_none)):
        t_vector = jtu.tree_map(
            eqxi.materialise_zeros, vector, t_vector, is_leaf=_is_none
        )
        t_out = bind(t_vector, options, solver, adjoint, True)
    else:
        t_out = jtu.tree_map(jnp.zeros_like, out)

    if all(t is None for t in jtu.tree_leaves(t_operator, is_leaf=_is_none)):
        return (out,), (t_out,)

    check_truncated_derivative(solver, operator)
    t_operator = linearise(TangentLinearOperator(operator, t_operator))
    if space == "null":
        if adjoint:
            # (Żᴴ) v = -Zᴴ A'ᴴ (A⁺)ᴴ v
            w = _adjoint_pinv(operator, state, vector, options, solver)
            term = (-(bind(t_operator.H.mv(w), options, solver, True, True) ** ω)).ω
        else:
            # Ż v = -A⁺ A' (Zv)
            term = linear_solve(
                operator,
                t_operator.mv(out),
                solver,
                state=state,
                options=options,
                throw=True,
            ).value
            term = (-(term**ω)).ω
    else:
        if adjoint:
            # (Żᴴ) v = Zᴴ A⁺ A' (I - ZZᴴ) v
            residual = (vector**ω - bind(out, options, solver, False, True) ** ω).ω
            w = linear_solve(
                operator,
                t_operator.mv(residual),
                solver,
                state=state,
                options=options,
                throw=True,
            ).value
            term = bind(w, options, solver, True, True)
        else:
            # Ż v = (I - ZZᴴ) A'ᴴ (A⁺)ᴴ (Zv)
            w = _adjoint_pinv(operator, state, out, options, solver)
            y = t_operator.H.mv(w)
            zzy = bind(
                bind(y, options, solver, True, True), options, solver, False, True
            )
            term = (y**ω - zzy**ω).ω
    return (out,), ((t_out**ω + term**ω).ω,)


def _basis_mv_transpose(space: _Space, inputs, cts_out):
    # The map `v -> Zv` is linear, so its transpose applies `Zᵀ`. The `adjoint` flag
    # gives `Zᴴ`, so `Zᵀ ct = conj(Zᴴ conj(ct))`; likewise for `v -> Zᴴv`. On the real
    # path `iscomplexobj` is False, and no conjugation is emitted.
    operator, state, vector, options, solver, adjoint, throw = inputs
    (ct_out,) = cts_out
    is_complex = any(jnp.iscomplexobj(x) for x in jtu.tree_leaves(ct_out))
    if is_complex:
        ct_out = jtu.tree_map(jnp.conj, ct_out)
    ct_vector = _bind(
        space, operator, state, ct_out, options, solver, not adjoint, throw
    )
    if is_complex:
        ct_vector = jtu.tree_map(jnp.conj, ct_vector)
    ct_vector = jtu.tree_map(_keep_undefined, vector, ct_vector, is_leaf=_is_undefined)
    # The operator enters nonlinearly, so its cotangent comes from the JVP rule. The
    # other inputs are nondifferentiable.
    ct_operator = jtu.tree_map(lambda _: None, operator)
    ct_state = jtu.tree_map(lambda _: None, state)
    ct_options = jtu.tree_map(lambda _: None, options)
    ct_solver = jtu.tree_map(lambda _: None, solver)
    return ct_operator, ct_state, ct_vector, ct_options, ct_solver, None, None


# `create_vprim` vmaps the rules themselves, which keeps batching behind the primitive
# boundary too.
def _make_primitive(space: _Space):
    return eqxi.create_vprim(
        f"{space}_space_mv",
        eqxi.filter_primitive_def(ft.partial(_basis_mv, space)),
        eqxi.filter_primitive_def(ft.partial(_basis_mv_abstract_eval, space)),
        eqxi.filter_primitive_jvp(ft.partial(_basis_mv_jvp, space)),
        eqxi.filter_primitive_transpose(materialise_zeros=True)(  # pyright: ignore
            ft.partial(_basis_mv_transpose, space)
        ),
    )


_null_space_mv_p = _make_primitive("null")
_row_space_mv_p = _make_primitive("row")


#
# Public API
#


def _is_flat(structure: PyTree[jax.ShapeDtypeStruct]) -> bool:
    return isinstance(structure, jax.ShapeDtypeStruct) and structure.ndim == 1


def _independent_columns_basis(
    space: _Space, operator: AbstractLinearOperator
) -> AbstractLinearOperator:
    """The basis for an operator with independent columns: its row space is the whole
    domain, and its null space is trivial. Neither depends on the operator's values, so
    there is nothing to differentiate.
    """
    structure = strip_weak_dtype(operator.in_structure())
    if space == "row":
        return IdentityLinearOperator(structure)
    return FunctionLinearOperator(
        lambda _: jtu.tree_map(lambda x: jnp.zeros(x.shape, x.dtype), structure),
        jax.ShapeDtypeStruct((0,), in_dtype(operator)),
        unitary_tag,  # Zero columns are trivially orthonormal.
    )


def _basis(
    space: _Space,
    name: str,
    operator: AbstractLinearOperator,
    solver: AbstractLinearSolver,
    options: dict[str, Any] | None,
    state: PyTree[Any],
    throw: bool,
) -> AbstractLinearOperator:
    if eqx.is_array(operator):
        raise ValueError(
            f"`lineax.{name}(operator=...)` should be an `AbstractLinearOperator`, not "
            "a raw JAX array. If you are trying to pass a matrix then this should be "
            "passed as `lineax.MatrixLinearOperator(matrix)`."
        )
    if not isinstance(solver, AbstractDirectLinearSolver):
        raise ValueError(
            f"`lineax.{name}` requires a `lineax.AbstractDirectLinearSolver`, which "
            f"can read a basis off its factorisation. Got {type(solver).__name__}."
        )
    m = operator.out_size()
    n = operator.in_size()
    if m == 0 or n == 0:
        raise ValueError(
            f"operator cannot have zero dimensions, got out_size={m}, in_size={n}"
        )
    check_rank_compat(solver, operator)
    if options is None:
        options = {}
    if is_unitary(operator) and partial_isometry_fast_path(solver, operator, options):
        # No factorisation needed: either the columns are orthonormal, so independent,
        # or the rows are, in which case they are already a basis of the row space.
        # (The null space still needs the solver.)
        if n <= m:
            return _independent_columns_basis(space, operator)
        if space == "row" and _is_flat(operator.out_structure()):
            return operator.H
    if state is sentinel:
        dynamic_operator, static_operator = eqx.partition(operator, eqx.is_array)
        stopped_operator = eqx.combine(
            lax.stop_gradient(dynamic_operator), static_operator
        )
        state = solver.init(stopped_operator, options)
    dynamic_state, static_state = eqx.partition(state, eqx.is_array)
    state = eqx.combine(lax.stop_gradient(dynamic_state), static_state)

    basis = solver.basis(state, options, space)
    if basis is None:
        return _independent_columns_basis(space, operator)

    options = eqxi.nondifferentiable(options, name=f"`lineax.{name}(..., options=...)`")
    solver = eqxi.nondifferentiable(solver, name=f"`lineax.{name}(..., solver=...)`")

    def mv(vector: PyTree[ArrayLike]) -> PyTree[Array]:
        return _bind(space, operator, state, vector, options, solver, False, throw)

    # Orthonormal columns (no mask) are also full rank, so solving against them needs no
    # factorisation even with a full-rank solver.
    tags = unitary_tag if is_unitary(basis) else partial_isometry_tag
    return FunctionLinearOperator(mv, basis.in_structure(), tags)


def null_space(
    operator: AbstractLinearOperator,
    solver: AbstractLinearSolver = AutoLinearSolver(well_posed=None),
    *,
    options: dict[str, Any] | None = None,
    state: PyTree[Any] = sentinel,
    throw: bool = True,
) -> AbstractLinearOperator:
    r"""Returns an orthonormal basis for the null space `{x : Ax = 0}` of `operator`.

    This is a subspace of the domain (input space) of `operator`. For the left null
    space, `{y : Aᴴy = 0}`, pass `operator.H`.

    The basis is returned lazily, as the linear operator `Z` from `k` coefficients into
    the domain whose columns are the basis vectors: `Z.mv(c)` synthesises a vector of
    the subspace, and `Z.H.mv(x)` analyses one into coefficients. The basis vectors are
    applied from the solver's factorisation, and never materialised, so this is cheap
    even when `k` is large. (As with [`lineax.invert`][], the factorisation is computed
    once and reused across every mv.)

    `Z` is tagged as a partial isometry: `ZᴴZ` is a projection, and `ZZᴴ` is the
    orthogonal projector onto the subspace. When the rank of `operator` is known
    exactly (from its type, or its tags: see [`lineax.rank_range`][]), `Z` has
    orthonormal columns, `ZᴴZ = I`. Otherwise `k` is an upper bound on the dimension
    of the subspace, and columns that turn out not to lie in it (by the solver's rcond
    cutoff) are zero. When the subspace is the whole domain, this returns a
    [`lineax.IdentityLinearOperator`][]; when it is trivial, `Z` has `k == 0`.

    The returned operator supports forward- and reverse-mode autodiff with respect to
    `operator`, to any order, and `vmap`. As any basis of the subspace would do, the
    derivative of `Z` fixes a gauge: that `ZᴴŻ = 0`. Quantities that do not depend on
    the choice of basis, such as `ZZᴴ`, have their true derivatives; for instance that
    of `ZZᴴ` is the [Golub-Pereyra](https://doi.org/10.1137/0710036) formula. The
    derivative stays finite at repeated singular values.

    !!! warning

        The default solver assumes that `operator` has full rank, so that the null space
        of a square `operator` is always trivial. If it may be rank-deficient, then use
        a solver that handles this:

        ```python
        operator = lx.MatrixLinearOperator(jnp.array([[1., 1.], [1., 1.]]))
        lx.null_space(operator).in_size()  # 0, which is wrong!
        solver = lx.AutoLinearSolver(well_posed=False)
        lx.null_space(operator, solver).as_matrix()  # [[0, -0.707], [0, 0.707]]
        ```

        The column of zeros is there because the rank was not declared. With the tag
        `lx.RankTag(1)`, only the other column is returned.

    !!! warning

        The null space is only available from a solver whose factorisation holds it.
        [`lineax.SVD`][] computes an economy SVD, which for a wide `operator` does not,
        and so raises. Note that `AutoLinearSolver(well_posed=False)` selects
        [`lineax.SVD`][] for a rank-deficient non-Hermitian `operator`. For a wide
        `operator` with independent rows, use [`lineax.QR`][] (as the default solver
        does).

    **Arguments:**

    - `operator`: the linear operator `A`. May be any shape. (Raw arrays are not
        accepted; wrap them as `lineax.MatrixLinearOperator(matrix)`.)
    - `solver`: the [`lineax.AbstractDirectLinearSolver`][] to use. Defaults to
        `AutoLinearSolver(well_posed=None)`, which assumes `operator` has full rank. For
        a rank-deficient `operator`, use a solver that handles it, such as
        `AutoLinearSolver(well_posed=False)`.
    - `options`: additional options passed to the solver. Defaults to `None`.
    - `state`: as [`lineax.invert`][]. Defaults to being initialised with gradients
        stopped through the operator.
    - `throw`: as [`lineax.linear_solve`][]. Defaults to `True`.

    **Returns:**

    A linear operator `Z`, whose output structure is `operator.in_structure()`.
    """
    return _basis("null", "null_space", operator, solver, options, state, throw)


def row_space(
    operator: AbstractLinearOperator,
    solver: AbstractLinearSolver = AutoLinearSolver(well_posed=None),
    *,
    options: dict[str, Any] | None = None,
    state: PyTree[Any] = sentinel,
    throw: bool = True,
) -> AbstractLinearOperator:
    r"""Returns an orthonormal basis for the row space `range(Aᴴ)` of `operator`.

    This is a subspace of the domain (input space) of `operator`: the orthogonal
    complement of its null space. For the range (column space) of `operator`, pass
    `operator.H`.

    The basis is returned lazily, as the linear operator `Z` from `k` coefficients into
    the domain whose columns are the basis vectors: `Z.mv(c)` synthesises a vector of
    the subspace, and `Z.H.mv(x)` analyses one into coefficients. The basis vectors are
    applied from the solver's factorisation, and never materialised, so this is cheap
    even when `k` is large. (As with [`lineax.invert`][], the factorisation is computed
    once and reused across every mv.)

    `Z` is tagged as a partial isometry: `ZᴴZ` is a projection, and `ZZᴴ` is the
    orthogonal projector onto the subspace. When the rank of `operator` is known
    exactly (from its type, or its tags: see [`lineax.rank_range`][]), `Z` has
    orthonormal columns, `ZᴴZ = I`. Otherwise `k` is an upper bound on the dimension
    of the subspace, and columns that turn out not to lie in it (by the solver's rcond
    cutoff) are zero. When the subspace is the whole domain, this returns a
    [`lineax.IdentityLinearOperator`][]; when it is trivial, `Z` has `k == 0`.

    The returned operator supports forward- and reverse-mode autodiff with respect to
    `operator`, to any order, and `vmap`. As any basis of the subspace would do, the
    derivative of `Z` fixes a gauge: that `ZᴴŻ = 0`. Quantities that do not depend on
    the choice of basis, such as `ZZᴴ`, have their true derivatives; for instance that
    of `ZZᴴ` is the [Golub-Pereyra](https://doi.org/10.1137/0710036) formula. The
    derivative stays finite at repeated singular values.

    If `operator` is wide and tagged with [`lineax.unitary_tag`][], then its rows are
    already orthonormal, and this returns `operator.H` without a factorisation. The
    derivative of `Z` is then simply that of `operator.H`, rather than having the gauge
    above.

    **Arguments:**

    - `operator`: the linear operator `A`. May be any shape. (Raw arrays are not
        accepted; wrap them as `lineax.MatrixLinearOperator(matrix)`.)
    - `solver`: the [`lineax.AbstractDirectLinearSolver`][] to use. Defaults to
        `AutoLinearSolver(well_posed=None)`, which assumes `operator` has full rank. For
        a rank-deficient `operator`, use a solver that handles it, such as
        `AutoLinearSolver(well_posed=False)`.
    - `options`: additional options passed to the solver. Defaults to `None`.
    - `state`: as [`lineax.invert`][]. Defaults to being initialised with gradients
        stopped through the operator.
    - `throw`: as [`lineax.linear_solve`][]. Defaults to `True`.

    **Returns:**

    A linear operator `Z`, whose output structure is `operator.in_structure()`.
    """
    return _basis("row", "row_space", operator, solver, options, state, throw)
