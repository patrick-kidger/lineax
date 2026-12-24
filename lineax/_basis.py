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

Each solver reads its basis `B` off its factorisation (`solver.basis`), as a plain
linear operator. This module wraps it in a primitive, one per space, so that `B` and
`Bᴴ` are applied with derivatives defined under an explicit gauge, rather than by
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
    is_full_rank,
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
    truncated_rank,
)
from ._solver import AutoLinearSolver
from ._tags import partial_isometry_tag, unitary_tag


_Space = Literal["row", "null"]


#
# Primitives
#
# Both primitives take `(operator, state, vector, options, solver, adjoint, throw)` and
# apply `B` (or `Bᴴ`, if `adjoint`) to `vector`, where `B = solver.basis(state, options,
# space)`.
#
# `adjoint` is a flag, rather than riding on the state as for `linear_solve`. The
# adjoint of `A⁺` is the solve against `Aᴴ`, because inverse commutes with adjoint; but
# "basis of" does not. The state for `Aᴴ` has as its bases the range and left null
# space of `A`, not `Bᴴ`, which is the analysis map from the domain to the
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
    assert basis is not None  # Checked in `_basis`, before binding.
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
    # Write `Z` for the basis of the null space, `Y` for that of the row space, and `B`
    # for either.
    #
    # Differentiating a basis is only defined up to a gauge: `B` and `BG`, for unitary
    # `G`, span the same subspace. We fix the horizontal gauge `BᴴḂ = 0`, which gives
    #
    #   null: Ż = -A⁺ A' Z                 (from `AZ = 0`)
    #   row:  Ẏ = (I - YYᴴ) A'ᴴ (A⁺)ᴴ Y    (the same, applied to the range of `Aᴴ`)
    #
    # where ' denotes tangents. No spectral gap `σᵢ² - σⱼ²` appears, unlike in the
    # derivatives of `lax`'s SVD, so repeated singular values (e.g. the conjugate pairs
    # of a circulant) are harmless. The derivative of the projector `BBᴴ` is then
    # exactly Golub-Pereyra's, `Ṗ = ḂBᴴ + BḂᴴ`, with no further term; this is
    # deliberate. A masked column of `B` is zero, so its tangent is zero too.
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
            # (Ẏᴴ) v = Yᴴ A⁺ A' (I - YYᴴ) v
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
            # Ẏ v = (I - YYᴴ) A'ᴴ (A⁺)ᴴ (Yv)
            w = _adjoint_pinv(operator, state, out, options, solver)
            u = t_operator.H.mv(w)
            yyu = bind(
                bind(u, options, solver, True, True), options, solver, False, True
            )
            term = (u**ω - yyu**ω).ω
    return (out,), ((t_out**ω + term**ω).ω,)


def _basis_mv_transpose(space: _Space, inputs, cts_out):
    # The map `v -> Bv` is linear, so its transpose applies `Bᵀ`. The `adjoint` flag
    # gives `Bᴴ`, so `Bᵀ ct = conj(Bᴴ conj(ct))`; likewise for `v -> Bᴴv`. On the real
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
    operator: AbstractLinearOperator,
    solver: AbstractLinearSolver,
    options: dict[str, Any] | None,
    state: PyTree[Any],
    throw: bool,
) -> AbstractLinearOperator:
    name = f"lineax.{space}_space"
    if eqx.is_array(operator):
        raise ValueError(
            f"`{name}(operator=...)` should be an `AbstractLinearOperator`, not a raw "
            "JAX array. If you are trying to pass a matrix then this should be passed "
            "as `lineax.MatrixLinearOperator(matrix)`."
        )
    if not isinstance(solver, AbstractDirectLinearSolver):
        raise ValueError(
            f"`{name}` requires a `lineax.AbstractDirectLinearSolver`, which can read "
            f"a basis off its factorisation. Got {type(solver).__name__}."
        )
    check_rank_compat(solver, operator)
    if options is None:
        options = {}
    if (
        operator.in_size() <= operator.out_size()
        and (solver.assume_full_rank() or is_full_rank(operator))
        and truncated_rank(solver, operator) is None
    ):
        # Independent columns, so no factorisation is needed. Trace `init` abstractly,
        # as it makes the solver's own checks, e.g. that the operator is square.
        eqx.filter_eval_shape(solver.init, operator, options)
        return _independent_columns_basis(space, operator)
    if (
        space == "row"
        and is_unitary(operator)
        and _is_flat(operator.out_structure())
        and partial_isometry_fast_path(solver, operator, options)
    ):
        # Wide, with orthonormal rows, which are already a basis of the row space.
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
        raise NotImplementedError(
            f"`{type(solver).__name__}` does not provide a basis for the {space} space "
            "of this operator."
        )

    options = eqxi.nondifferentiable(options, name=f"`{name}(..., options=...)`")
    solver = eqxi.nondifferentiable(solver, name=f"`{name}(..., solver=...)`")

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
    r"""Returns an orthonormal basis for the null space of `operator`: the vectors `x`
    for which `operator.mv(x)` is zero.

    The basis is a linear operator `Z`, whose columns are the basis vectors. So `Z.mv`
    maps coefficients to a vector in the null space, `Z.H.mv` finds the coefficients of
    a vector, and `Z @ Z.H` is the orthogonal projection onto the null space.

    !!! warning

        The default solver (`lx.AutoLinearSolver(well_posed=None)`) assumes that
        `operator` has full rank, in which case a square `operator` has no null space.
        If it may be rank-deficient then pass `lx.AutoLinearSolver(well_posed=False)`.

    **Arguments:**

    - `operator`: a linear operator.
    - `solver`: the [`lineax.AbstractDirectLinearSolver`][] to use. Defaults to
        `AutoLinearSolver(well_posed=None)`. Note that [`lineax.SVD`][] does not support
        the null space of a wide operator.
    - `options`: additional options passed to the solver. Defaults to `None`.
    - `state`: as [`lineax.invert`][].
    - `throw`: as [`lineax.linear_solve`][].

    **Returns:**

    A linear operator, whose output structure is `operator.in_structure()`.
    """
    return _basis("null", operator, solver, options, state, throw)


def row_space(
    operator: AbstractLinearOperator,
    solver: AbstractLinearSolver = AutoLinearSolver(well_posed=None),
    *,
    options: dict[str, Any] | None = None,
    state: PyTree[Any] = sentinel,
    throw: bool = True,
) -> AbstractLinearOperator:
    r"""Returns an orthonormal basis for the row space of `operator`: the vectors that
    are orthogonal to its null space.

    The basis is a linear operator `Y`, whose columns are the basis vectors. It is used
    in the same way as the basis `Z` returned by [`lineax.null_space`][].

    For the range (column space) of `operator`, use `lineax.row_space(operator.H)`. This
    is different from `lineax.row_space(operator).H`, which maps a vector to its
    coefficients in the basis for the row space.

    **Arguments:**

    - `operator`: a linear operator.
    - `solver`: the [`lineax.AbstractDirectLinearSolver`][] to use. Defaults to
        `AutoLinearSolver(well_posed=None)`, which assumes that `operator` has full
        rank. If it may be rank-deficient then pass
        `AutoLinearSolver(well_posed=False)`.
    - `options`: additional options passed to the solver. Defaults to `None`.
    - `state`: as [`lineax.invert`][].
    - `throw`: as [`lineax.linear_solve`][].

    **Returns:**

    A linear operator, whose output structure is `operator.in_structure()`.
    """
    return _basis("row", operator, solver, options, state, throw)
