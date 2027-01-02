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

import functools as ft
from typing import Any, TypeVar

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.core
import jax.interpreters.ad as ad
import jax.numpy as jnp
import jax.tree_util as jtu
from equinox.internal import ω
from jax._src.ad_util import stop_gradient_p
from jaxtyping import ArrayLike, PyTree

from ._custom_types import sentinel
from ._misc import (
    filter_stop_gradient,
    inexact_asarray,
    strip_weak_dtype,
    structure_equal,
)
from ._operator import (
    AbstractLinearOperator,
    FunctionLinearOperator,
    has_adjoint_pseudoinverse,
    IdentityLinearOperator,
    is_full_rank,
    is_hermitian,
    is_semidefinite,
    linearise,
    maps_complex_to_real,
    maps_real_to_complex,
    max_rank,
    min_rank,
    rank_range,
    TaggedLinearOperator,
    TangentLinearOperator,
)
from ._solution import RESULTS, Solution
from ._solver import (
    AbstractHEVD,
    AutoLinearSolver,
    Cholesky,
    LSMR,
    Normal,
    QR,
)
from ._solver.base import (
    AbstractDirectLinearSolver as AbstractDirectLinearSolver,
    AbstractLinearSolver as AbstractLinearSolver,
)
from ._solver.misc import without_y0
from ._solver.randomised import AbstractSketchingSolver
from ._tags import (
    hermitian_tag,
    invert_tags,
    lower_triangular_tag,
    negative_semidefinite_tag,
    positive_semidefinite_tag,
    RankRangeTag,
    semidefinite_tag,
    tags_from_checks,
    upper_triangular_tag,
)


_Solver = TypeVar("_Solver", bound=AbstractLinearSolver)


#
# _linear_solve_p
#


def _to_shapedarray(x):
    if isinstance(x, jax.ShapeDtypeStruct):
        return jax.core.ShapedArray(x.shape, x.dtype)
    else:
        return x


def _to_struct(x):
    if isinstance(x, jax.core.ShapedArray):
        return jax.ShapeDtypeStruct(x.shape, x.dtype)
    elif isinstance(x, jax.core.AbstractValue):
        raise NotImplementedError(
            "`lineax.linear_solve` only supports working with JAX arrays; not "
            f"other abstract values. Got abstract value {x}."
        )
    else:
        return x


def _assert_false(x):
    assert False


def _is_none(x):
    return x is None


def _sum(*args):
    return sum(args)


# The JVP and transpose rules pass one of these as `throw`, instead of a bool. Their
# solves always raise an error if they fail, as there is nowhere to return their
# `result`, and these describe which solve it was. (The stack trace may not identify it,
# as JAX may reuse the trace of an earlier solve.) See the maths in `_linear_solve_jvp`.
_jvp_solve = (
    "`A^+ v` in the JVP rule, where `v` depends on the tangents of `A` and `b`."
)
_jvp_residual_solve = (
    "`(A^H)^+ w` in the JVP rule, where `w` depends on the residual `b - A x`. This is "
    "needed as the rows of `A` may be linearly dependent."
)
_jvp_gram_solve = (
    "`(A^H A)^+ w` in the JVP rule, where `w` depends on the residual `b - A x`. This "
    "is needed as the rows of `A` may be linearly dependent."
)
_jvp_null_space_solve = (
    "`(A^H)^+ x` in the JVP rule. This is needed as the columns of `A` may be linearly "
    "dependent. (It is in the forward pass, even with reverse-mode autodiff.)"
)
_transpose_solve = (
    "`(A^T)^+ g` in the transpose rule, i.e. the backward pass, where `g` is the "
    "gradient with respect to `x`."
)
# What to describe the transpose of each solve as. (Including of an ordinary solve, for
# which `throw` is a bool, but excluding higher-order transposes.)
_transposes = {
    _jvp_solve: _transpose_solve,
    **{
        solve: "the transpose, i.e. in the backward pass, of " + solve
        for solve in (_jvp_residual_solve, _jvp_gram_solve, _jvp_null_space_solve)
    },
}

_derivative_msg = """
This error occurred when computing the derivative of a linear solve `x = A^+ b`, which
needs further linear solves. (`A^+` is the pseudoinverse, or the inverse if `A` is
nonsingular.) The solve that failed was:

{}

Such solves always raise an error if they fail, even if using `throw=False`, as there is
nowhere to return their `result`. The derivative would be incorrect. See the Lineax FAQ
for how to investigate this. The error was:

""".lstrip()

# Every message for every solve, starting with ordinary solves. We use a single list,
# and offset into it, as Equinox caches its tracing of errors by their messages.
# (Otherwise each solve would increase compile time.)
_derivative_solves = (*_transposes.keys(), *_transposes.values())
_results_msgs = RESULTS._index_to_message
_error_msgs = [
    *_results_msgs,
    *(
        _derivative_msg.format(solve) + msg
        for solve in _derivative_solves
        for msg in _results_msgs
    ),
]


def _linear_solve_impl(_, state, vector, options, solver, throw, *, check_closure):
    out = solver.compute(state, vector, options)
    if check_closure:
        out = eqxi.nontraceable(
            out, name="lineax.linear_solve with respect to a closed-over value"
        )
    solution, result, stats = out
    has_nonfinite_output = jnp.any(
        jnp.stack(
            [jnp.any(jnp.invert(jnp.isfinite(x))) for x in jtu.tree_leaves(solution)]
        )
    )
    result = RESULTS.where(
        (result == RESULTS.successful) & has_nonfinite_output,
        RESULTS.singular,
        result,
    )
    has_nonfinite_input = jnp.any(
        jnp.stack(
            [jnp.any(jnp.invert(jnp.isfinite(x))) for x in jtu.tree_leaves(vector)]
        )
    )
    result = RESULTS.where(
        (result == RESULTS.singular) & has_nonfinite_input,
        RESULTS.nonfinite_input,
        result,
    )
    if throw:
        # This is `result.error_if`, but with a longer message for derivatives.
        index = result._value
        if isinstance(throw, str):
            offset = 1 + _derivative_solves.index(throw)
            index = index + offset * len(_results_msgs)
        solution, result, stats = eqx.branched_error_if(
            (solution, result, stats),
            result != RESULTS.successful,
            index,
            _error_msgs,
        )
    return solution, result, stats


@eqxi.filter_primitive_def
def _linear_solve_abstract_eval(operator, state, vector, options, solver, throw):
    state, vector, options, solver = jtu.tree_map(
        _to_struct, (state, vector, options, solver)
    )
    out = eqx.filter_eval_shape(
        _linear_solve_impl,
        operator,
        state,
        vector,
        options,
        solver,
        throw,
        check_closure=False,
    )
    out = jtu.tree_map(_to_shapedarray, out)
    return out


def assumed_full_rank(
    solver: AbstractLinearSolver, operator: AbstractLinearOperator
) -> bool:
    """Whether `solver` treats `operator` as full rank: either its tags or structure
    guarantee that it is, or the solver assumes so and they do not rule it out. Always
    `False` if the solver truncates the operator to a lower rank.
    """
    if _truncated_rank(solver, operator) is not None:
        return False
    dim_bound = min(operator.in_size(), operator.out_size())
    rank = max_rank(operator) if solver.assume_full_rank() else min_rank(operator)
    return rank == dim_bound


def _truncated_rank(
    solver: AbstractLinearSolver, operator: AbstractLinearOperator
) -> int | None:
    """If `solver` keeps fewer components than `operator` may have on purpose, i.e. if
    it solves with a lower-rank approximation of `operator`, returns the rank of that
    approximation. Otherwise returns `None`.
    """
    if isinstance(solver, Normal):
        # Its inner operator, `AᴴA` or `AAᴴ`, has the same rank as `A`.
        return _truncated_rank(solver.inner_solver, operator)
    if (
        isinstance(solver, AbstractSketchingSolver)
        and solver.target_rank is not None
        and solver.target_rank < max_rank(operator)
    ):
        return solver.target_rank
    return None


def check_truncated_derivative(
    solver: AbstractLinearSolver, operator: AbstractLinearOperator
) -> None:
    """Raises if `solver` solves with a lower-rank approximation of `operator`. Called
    for derivatives with respect to `operator`.
    """
    if _truncated_rank(solver, operator) is not None:
        raise NotImplementedError(
            "Derivatives with respect to the operator are not supported for a solver "
            "with a `target_rank` below the declared rank of the operator: those of "
            "the lower-rank approximation that it solves with can be far from those of "
            "a truncated solve. Derivatives with respect to the vector are supported. "
            "To differentiate with respect to the operator, use `target_rank=None`. If "
            "the operator should be treated as a constant, apply "
            "`jax.lax.stop_gradient` to the arrays that it is built from. If your "
            "workflow needs these derivatives, please raise an issue at "
            "https://github.com/patrick-kidger/lineax describing it."
        )


def resolve_state(
    operator: AbstractLinearOperator,
    solver: AbstractLinearSolver,
    state: PyTree[Any],
    options: dict[str, Any],
    *,
    only_solves: bool = False,
) -> PyTree[Any]:
    """Returns `state`, or initialises it if it is `sentinel`, i.e. was not passed.

    Either way it is treated as a constant: derivatives come from `operator` instead.

    Set `only_solves` if the state is only passed on to `linear_solve`. That never uses
    it for a partial isometry, so then this does not factorise one, and returns
    `sentinel`.
    """
    if state is sentinel and not (
        only_solves and partial_isometry_fast_path(solver, operator, options)
    ):
        state = solver.init(filter_stop_gradient(operator), options)
    return filter_stop_gradient(state)


def nondifferentiable_inputs(
    name: str, options: dict[str, Any], solver: _Solver
) -> tuple[dict[str, Any], _Solver]:
    """Makes differentiating `lineax.<name>` with respect to `options` or `solver` raise
    an error, other than for a preconditioner.
    """
    if "preconditioner" in options:
        # A preconditioner never changes the solution, only convergence, so its
        # derivative contribution is zero: stop it rather than raise. Other options
        # raise, as e.g. `y0` can change the solution.
        preconditioner = filter_stop_gradient(options["preconditioner"])
        options = {**options, "preconditioner": preconditioner}
    options = eqxi.nondifferentiable(options, name=f"`lineax.{name}(..., options=...)`")
    solver = eqxi.nondifferentiable(solver, name=f"`lineax.{name}(..., solver=...)`")
    return options, solver


def adjoint_state(
    operator: AbstractLinearOperator,
    solver: AbstractLinearSolver,
    state: PyTree[Any],
    options: dict[str, Any],
) -> tuple[PyTree[Any], dict[str, Any]]:
    """Returns the state and options for solving with `operator.H`, given those for
    `operator`.
    """
    if is_hermitian(operator):
        # `Aᴴ = A`, so `init(Aᴴ) == init(A)`: the existing state already serves as the
        # adjoint state. This holds for any solver, so the fast path is keyed on the
        # operator rather than on the solver.
        return state, options
    return solver.transpose(*solver.conj(state, options))


@eqxi.filter_primitive_jvp
def _linear_solve_jvp(primals, tangents):
    operator, state, vector, options, solver, throw = primals
    t_operator, t_state, t_vector, t_options, t_solver, t_throw = tangents
    jtu.tree_map(_assert_false, (t_state, t_options, t_solver, t_throw))
    del t_state, t_options, t_solver, t_throw

    rows, columns = operator.out_size(), operator.in_size()
    # If the operator is full rank, whether guaranteed by its tags or structure or
    # assumed by the solver, then the pseudoinverse terms below are exactly zero.
    # (A solver that handles rank deficiency checks a declared rank in `init`.)
    full_rank = assumed_full_rank(solver, operator)
    # These sizes count a complex number once, but it has two real dimensions. So a
    # square operator from real to complex is really tall, and one from complex to
    # real is really wide.
    assume_independent_rows = (
        full_rank and rows <= columns and not maps_real_to_complex(operator)
    )
    assume_independent_columns = (
        full_rank and columns <= rows and not maps_complex_to_real(operator)
    )
    has_t_operator = any(
        t is not None for t in jtu.tree_leaves(t_operator, is_leaf=_is_none)
    )
    if has_t_operator and not (assume_independent_rows and assume_independent_columns):
        # Optimise for matvecs, as the pseudoinverse terms need several. Otherwise we
        # only need a single matvec, with the tangent, for which this would be slower.
        operator, t_operator = eqx.filter_jvp(linearise, (operator,), (t_operator,))

    # This is the primal solve, so we can respect the original `throw`. All of the
    # solves below throw unconditionally, as a JVP rule can only return the primal and
    # tangent outputs, so there is nowhere to return the `result` of a tangent solve.
    solution, result, stats = eqxi.filter_primitive_bind(
        linear_solve_p, operator, state, vector, options, solver, throw
    )
    # Every solve below is a tangent solve, so drop the initial guess `y0`: it guesses
    # the primal solution, which says nothing about these solves' right-hand sides.
    # Dropping it is safe, as without a null space a converged solve is independent of
    # where it starts. It is also necessary: with one, an iterative solver keeps the
    # null-space component of its start, which would add a constant to the tangent.
    y0 = options.get("y0")
    options = without_y0(options)

    #
    # Consider the primal problem of linearly solving for x in Ax=b.
    # Let ^ denote pseudoinverses, ᵀ denote transposes, and ' denote tangents.
    # The linear_solve routine returns specifically the pseudoinverse solution, i.e.
    #
    # x = A^b
    #
    # Therefore x' = A^'b + A^b'
    #
    # Now A^' = -A^A'A^ + A^A^ᵀAᵀ'(I - AA^) + (I - A^A)Aᵀ'A^ᵀA^
    #
    # (Source: https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse#Derivative)
    #
    # This results in:
    #
    # x' = A^(-A'x + A^ᵀAᵀ'(b - Ax) - Ay + b') + y
    #
    # where
    #
    # y = Aᵀ'A^ᵀx
    #
    # note that if A has linearly independent columns, then the y - A^Ay
    # term disappears and gives
    #
    # x' = A^(-A'x + A^ᵀAᵀ'(b - Ax) + b')
    #
    # and if A has linearly independent rows, then the A^A^ᵀAᵀ'(b - Ax) term
    # disappears giving:
    #
    # x' = A^(-A'x - Ay + b') + y
    #
    # if A has linearly independent rows and columns, then A is nonsingular and
    #
    # x' = A^(-A'x + b')
    #
    # Lastly, an LSMR solve started from an initial guess y0 keeps the component of y0
    # in the null space, and so returns x = A^b + P_⊥ y0, where P_⊥ = I - A^A projects
    # onto the null space. We require y0 to be constant (`linear_solve` wraps `options`
    # in `eqxi.nondifferentiable`), so
    #
    # x' = A^'b + A^b' + P_⊥' y0,  where  P_⊥' = -(A^A)' = -A^A'P_⊥ - P_⊥Aᵀ'A^ᵀ.
    #
    # The -A^A'P_⊥ y0 part is already accounted for, as the -A'x term above uses this x,
    # which includes P_⊥ y0. The -P_⊥Aᵀ'A^ᵀ y0 part merges with the y term, which
    # becomes y = Aᵀ'A^ᵀ(x - y0). (Using this x in y rather than A^b is harmless, as
    # A^ᵀP_⊥ = 0.)

    vecs = []
    sols = []
    if any(t is not None for t in jtu.tree_leaves(t_vector, is_leaf=_is_none)):
        # b' term
        vecs.append(
            jtu.tree_map(eqxi.materialise_zeros, vector, t_vector, is_leaf=_is_none)
        )
    if has_t_operator:
        check_truncated_derivative(solver, operator)
        t_operator = TangentLinearOperator(operator, t_operator)
        # -A'x term
        vec = (-(t_operator.mv(solution) ** ω)).ω
        vecs.append(vec)
        if not assume_independent_rows or not assume_independent_columns:
            operator_conj_transpose = operator.H
            t_operator_conj_transpose = t_operator.H
            state_conj_transpose, options_conj_transpose = adjoint_state(
                operator, solver, state, options
            )
        if not assume_independent_rows:
            lst_sqr_diff = (vector**ω - operator.mv(solution) ** ω).ω
            tmp = t_operator_conj_transpose.mv(lst_sqr_diff)  # pyright: ignore
            # This term is `A⁺ (Aᴴ)⁺ w = (AᴴA)⁺ w`. Generically, `(Aᴴ)⁺ w` is an adjoint
            # solve, whose result is left-multiplied by `A⁺` along with the other
            # `vecs`. For a tall QR or `Normal` it is cheaper to solve against the gram
            # matrix `AᴴA` directly, reusing the factorisation: that avoids a pass over
            # the tall factor -- an `ormqr` application for QR, which is far slower than
            # the triangular solves replacing it, and an application of `A` for
            # `Normal`. (For SVD the pass saved is a single cheap matvec, and the gram
            # solve is more expensive to differentiate, so it takes the generic path.)
            if isinstance(solver, QR):
                # A full-rank QR only reaches here when tall, where it factorises `A`
                # itself: `A = QR` gives `AᴴA = RᴴR`, so `R` is the upper Cholesky
                # factor. (A pivoted or rank-revealing QR would need more care.)
                (a, _), _, _ = state
                gram_solver, gram_state = Cholesky(), (a[: a.shape[1]], False)
                gram_options = {}
            elif isinstance(solver, Normal) and state[1].value:
                # Tall: the inner solver already factorises `AᴴA`. (When wide it
                # factorises `AAᴴ` instead.) The primal starting guess is supplied per
                # solve and is absent from the state.
                inner_state, _, _, gram_options = state
                gram_solver, gram_state = solver.inner_solver, inner_state
            else:
                gram_solver = gram_state = gram_options = None
            if gram_solver is not None:
                # The gram operator is never materialised -- the gram solve reads only
                # `gram_state` -- but it carries the right structure and (for
                # higher-order autodiff) tangent.
                gram_operator = TaggedLinearOperator(
                    operator.H @ operator, positive_semidefinite_tag
                )
                gram_inv, _, _ = eqxi.filter_primitive_bind(
                    linear_solve_p,
                    gram_operator,
                    gram_state,
                    tmp,
                    gram_options,
                    gram_solver,
                    _jvp_gram_solve,
                )
                # `(AᴴA)⁺ w` already lives in the input space, so it bypasses the
                # outer `A⁺`: append directly to the already-solved `sols`.
                sols.append(gram_inv)
            else:
                tmp, _, _ = eqxi.filter_primitive_bind(
                    linear_solve_p,
                    operator_conj_transpose,  # pyright: ignore
                    state_conj_transpose,  # pyright: ignore
                    tmp,
                    options_conj_transpose,  # pyright: ignore
                    solver,
                    _jvp_residual_solve,
                )
                vecs.append(tmp)

        if not assume_independent_columns:
            # Of the solvers that admit a null space, only LSMR keeps the null-space
            # component of `y0` (directly, or as a tall `Normal`'s inner solver): direct
            # solvers ignore `y0`, and a wide `Normal` returns `Aᴴy`, in the row space.
            keeps_y0 = isinstance(solver, LSMR) or (
                isinstance(solver, Normal)
                and state[1].value  # is tall
                and isinstance(solver.inner_solver, LSMR)
            )
            if y0 is not None and keeps_y0:
                x_minus_y0 = (solution**ω - y0**ω).ω
            else:
                x_minus_y0 = solution
            tmp1, _, _ = eqxi.filter_primitive_bind(
                linear_solve_p,
                operator_conj_transpose,  # pyright: ignore
                state_conj_transpose,  # pyright:ignore
                x_minus_y0,
                options_conj_transpose,  # pyright: ignore
                solver,
                _jvp_null_space_solve,
            )
            tmp2 = t_operator_conj_transpose.mv(tmp1)  # pyright: ignore
            # tmp2 is the y term
            tmp3 = operator.mv(tmp2)
            tmp4 = (-(tmp3**ω)).ω
            # tmp4 is the Ay term
            vecs.append(tmp4)
            sols.append(tmp2)
    vecs = jtu.tree_map(_sum, *vecs)
    # the A^ term at the very beginning
    sol, _, _ = eqxi.filter_primitive_bind(
        linear_solve_p, operator, state, vecs, options, solver, _jvp_solve
    )
    sols.append(sol)
    t_solution = jtu.tree_map(_sum, *sols)

    out = solution, result, stats
    t_out = (
        t_solution,
        jtu.tree_map(lambda _: None, result),
        jtu.tree_map(lambda _: None, stats),
    )
    return out, t_out


def _is_undefined(x):
    return isinstance(x, ad.UndefinedPrimal)


def _assert_defined(x):
    assert not _is_undefined(x)


def _keep_undefined(v, ct):
    if _is_undefined(v):
        return ct
    else:
        return None


@eqxi.filter_primitive_transpose(materialise_zeros=True)  # pyright: ignore
def _linear_solve_transpose(inputs, cts_out):
    cts_solution, _, _ = cts_out
    operator, state, vector, options, solver, throw = inputs
    jtu.tree_map(
        _assert_defined, (operator, state, options, solver), is_leaf=_is_undefined
    )
    cts_solution = jtu.tree_map(
        ft.partial(eqxi.materialise_zeros, allow_struct=True),
        operator.in_structure(),
        cts_solution,
    )
    operator_transpose = operator.T
    state_transpose, options_transpose = solver.transpose(state, without_y0(options))
    throw_transpose = _transposes.get(throw, _transpose_solve)
    cts_vector, _, _ = eqxi.filter_primitive_bind(
        linear_solve_p,
        operator_transpose,
        state_transpose,
        cts_solution,
        options_transpose,
        solver,
        throw_transpose,
    )
    cts_vector = jtu.tree_map(
        _keep_undefined, vector, cts_vector, is_leaf=_is_undefined
    )
    operator_none = jtu.tree_map(lambda _: None, operator)
    state_none = jtu.tree_map(lambda _: None, state)
    options_none = jtu.tree_map(lambda _: None, options)
    solver_none = jtu.tree_map(lambda _: None, solver)
    throw_none = None
    return operator_none, state_none, cts_vector, options_none, solver_none, throw_none


# Call with `check_closure=False` so that the autocreated vmap rule works.
linear_solve_p = eqxi.create_vprim(
    "linear_solve",
    eqxi.filter_primitive_def(ft.partial(_linear_solve_impl, check_closure=False)),
    _linear_solve_abstract_eval,
    _linear_solve_jvp,
    _linear_solve_transpose,
)
# Then rebind so that the impl rule catches leaked-in tracers.
linear_solve_p.def_impl(
    eqxi.filter_primitive_def(ft.partial(_linear_solve_impl, check_closure=True))
)
eqxi.register_impl_finalisation(linear_solve_p)


#
# linear_solve
#


def _adjoint_is_traceable(operator: AbstractLinearOperator) -> bool:
    """Whether `operator.H.mv` can be traced at all.

    A Hermitian operator is its own adjoint, but otherwise `A^H` transposes `A`, and
    not every operator can be transposed -- e.g. a `FunctionLinearOperator` whose
    function has a `lax.while_loop` with a dynamic trip count is linear, and can be
    applied, differentiated and materialised (which is all a direct or Krylov solver
    needs), but not transposed. Checked abstractly, so this costs trace time only.
    """
    if is_hermitian(operator):
        return True
    try:
        eqx.filter_eval_shape(
            lambda op, v: op.H.mv(v), operator, operator.out_structure()
        )
    except Exception:
        return False
    return True


def is_empty(operator: AbstractLinearOperator) -> bool:
    """Whether `operator` has no rows or no columns. It is then the zero map, with no
    nonzero singular values, so it is vacuously a partial isometry of full rank (zero).
    """
    return operator.in_size() == 0 or operator.out_size() == 0


def partial_isometry_fast_path(
    solver: "AbstractLinearSolver",
    operator: AbstractLinearOperator,
    options: dict[str, Any],
) -> bool:
    """Whether to bypass `solver` for `operator` as a partial isometry: its
    pseudoinverse is its conjugate transpose, and its (pseudo)determinant has unit
    modulus, so neither needs a factorisation.

    This applies only when the solver would compute that same pseudoinverse solution. So
    it excludes an operator that the solver assumes, but which is not known, to be full
    rank (e.g. tagged [`lineax.unitary_tag`][]): that uses the solver after all, so that
    a singular one is reported as such. So does a partial isometry whose conjugate
    transpose cannot be traced, and any operator with a solver that keeps fewer
    components than it may have, such as a randomised solver with a smaller
    `target_rank`.

    An operator of size zero always counts as a partial isometry, so that solvers'
    `compute` and `slogdet` never need to handle one. (Their `init` does, as it is
    traced here, and may be called by the user to build a `state`.)

    Raises if the solver would have rejected the operator statically anyway, or if the
    operator is semidefinite and the solver assumes it is full rank: a nonsingular
    semidefinite partial isometry can only be `±I`.
    """
    if _truncated_rank(solver, operator) is not None:
        # It solves with a lower-rank approximation, not the pseudoinverse.
        return False
    if isinstance(operator, IdentityLinearOperator):
        return True
    if not (
        (has_adjoint_pseudoinverse(operator) or is_empty(operator))
        and _adjoint_is_traceable(operator)
    ):
        return False
    # The solver's own checks -- e.g. that the operator is square, or carries the tags
    # the solver requires -- are made in `init`, so trace it abstractly for them. This
    # costs trace time only.
    eqx.filter_eval_shape(solver.init, operator, options)
    if assumed_full_rank(solver, operator) and not is_full_rank(operator):
        if is_semidefinite(operator):
            raise ValueError(
                "The operator is tagged as a semidefinite partial isometry, and the "
                f"solver ({type(solver).__name__}) assumes that it is full rank. A "
                "full-rank semidefinite partial isometry must be `I` or `-I`, so it is "
                "most likely singular. If it is full rank, tag it with "
                "`lineax.unitary_tag` (or use `lineax.IdentityLinearOperator`); "
                "otherwise use a solver that allows rank deficiency, such as "
                "`lineax.AutoLinearSolver(well_posed=False)`."
            )
        # The operator may be singular, which the solver would report, but a
        # partial isometry's conjugate transpose would silently return the
        # pseudoinverse solution instead.
        return False
    return True


@eqx.filter_jit
def linear_solve(
    operator: AbstractLinearOperator,
    vector: PyTree[ArrayLike],
    solver: AbstractLinearSolver = AutoLinearSolver(well_posed=True),
    *,
    options: dict[str, Any] | None = None,
    state: PyTree[Any] = sentinel,
    throw: bool = True,
) -> Solution:
    r"""Solves a linear system.

    Given an operator represented as a matrix $A$, and a vector $b$: if the operator is
    square and nonsingular (so that the problem is well-posed), then this returns the
    usual solution $x$ to $Ax = b$, defined as $A^{-1}b$.

    If the operator is overdetermined, then this either returns the least-squares
    solution $\min_x \| Ax - b \|_2$, or throws an error. (Depending on the choice of
    solver.)

    If the operator is underdetermined, then this either returns the minimum-norm
    solution $\min_x \|x\|_2 \text{ subject to } Ax = b$, or throws an error. (Depending
    on the choice of solver.)

    !!! info

        This function is equivalent to either `numpy.linalg.solve`, or to its
        generalisation `numpy.linalg.lstsq`, depending on the choice of solver.

    The default solver is `lineax.AutoLinearSolver(well_posed=True)`. This
    automatically selects a solver depending on the structure (e.g. triangular) of your
    problem, and will throw an error if your system is overdetermined or
    underdetermined.

    Use `lineax.AutoLinearSolver(well_posed=False)` if your system is known to be
    overdetermined or underdetermined (although handling this case implies greater
    computational cost).

    !!! tip

        These three kinds of solution to a linear system are collectively known as the
        "pseudoinverse solution" to a linear system. That is, given our matrix $A$, let
        $A^\dagger$ denote the
        [Moore--Penrose pseudoinverse](https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse)
        of $A$. Then the usual/least-squares/minimum-norm solution are all equal to
        $A^\dagger b$.

    **Arguments:**

    - `operator`: a linear operator. This is the '$A$' in '$Ax = b$'.

        Most frequently this operator is simply represented as a JAX matrix (i.e. a
        rank-2 JAX array), but any [`lineax.AbstractLinearOperator`][] is supported.

        Note that if it is a matrix, then it should be passed as an
        [`lineax.MatrixLinearOperator`][], e.g.
        ```python
        matrix = jax.random.normal(key, (5, 5))  # JAX array of shape (5, 5)
        operator = lx.MatrixLinearOperator(matrix)  # Wrap into a linear operator
        solution = lx.linear_solve(operator, ...)
        ```
        rather than being passed directly.

    - `vector`: the vector to solve against. This is the '$b$' in '$Ax = b$'.

    - `solver`: the solver to use. Should be any [`lineax.AbstractLinearSolver`][].
        The default is [`lineax.AutoLinearSolver`][] which behaves as discussed
        above.

        If the operator is overdetermined or underdetermined , then passing
        [`lineax.SVD`][] is typical.

    - `options`: Individual solvers may accept additional runtime arguments; for example
        [`lineax.CG`][] allows for specifying a preconditioner. See each individual
        solver's documentation for more details. Keyword only argument.

    - `state`: If performing multiple linear solves with the same operator, then some
        computation can be saved by recording and reusing some information; for example
        the matrix factorisation of the operator. This value should be the result of
        calling [`lineax.AbstractLinearSolver.init`][] on the provided `operator`.
        (Often unnecessary within a single `jax.jit`; see
        [`lineax.AbstractLinearSolver.init`][].)

        If provided, then the underlying `operator` must still be passed to
        `linear_solve`.

        Keyword only argument.

    - `throw`: How to report any failures. (E.g. an iterative solver running out of
        steps, or a well-posed-only solver being run with a singular operator.)

        If `True` then a failure will raise an error. Note that errors are only reliably
        raised on CPUs. If on GPUs then the error may only be printed to stderr, whilst
        on TPUs then the behaviour is undefined.

        If `False` then the returned solution object will have a `result` field
        indicating whether any failures occured. (See [`lineax.Solution`][].)

        This does not apply to derivatives. If a solve that is used to compute a
        derivative fails, then it always raises an error, as there is nowhere to return
        its `result`. See the [FAQ](../../faq/#why-do-i-get-an-error-when-differentiating-a-linear-solve-even-with-throwfalse).

        Keyword only argument.

    **Returns:**

    An [`lineax.Solution`][] object containing the solution to the linear system.
    """  # noqa: E501

    if eqx.is_array(operator):
        raise ValueError(
            "`lineax.linear_solve(operator=...)` should be an "
            "`AbstractLinearOperator`, not a raw JAX array. If you are trying to pass "
            "a matrix then this should be passed as "
            "`lineax.MatrixLinearOperator(matrix)`."
        )
    if options is None:
        options = {}
    vector = jtu.tree_map(inexact_asarray, vector)
    vector_struct = strip_weak_dtype(jax.eval_shape(lambda: vector))
    operator_out_structure = strip_weak_dtype(operator.out_structure())
    if not structure_equal(vector_struct, operator_out_structure):
        raise ValueError(
            "Vector and operator structures do not match. Got a vector with structure "
            f"{vector_struct} and an operator with out-structure "
            f"{operator_out_structure}"
        )
    if partial_isometry_fast_path(solver, operator, options):
        # The pseudoinverse of a partial isometry is its conjugate transpose, so no
        # factorisation is needed. (For an `IdentityLinearOperator` this is just the
        # same operator with its input and output structures swapped, which matters
        # when those are laid out differently: the solution must have the operator's
        # in-structure, not its out-structure.)
        return Solution(
            value=operator.H.mv(vector),
            result=RESULTS.successful,
            state=state,
            stats={},
        )
    state = resolve_state(operator, solver, state, options)
    options, solver = nondifferentiable_inputs("linear_solve", options, solver)
    solution, result, stats = eqxi.filter_primitive_bind(
        linear_solve_p, operator, state, vector, options, solver, throw
    )
    # TODO: prevent forward-mode autodiff through stats
    stats = eqxi.nondifferentiable_backward(stats)
    return Solution(value=solution, result=result, state=state, stats=stats)


def invert(
    operator: AbstractLinearOperator,
    solver: AbstractLinearSolver = AutoLinearSolver(well_posed=True),
    *,
    options: dict[str, Any] | None = None,
    state: PyTree[Any] = sentinel,
    throw: bool = True,
) -> AbstractLinearOperator:
    r"""Returns a linear operator representing the (pseudo)inverse of `operator`.

    `invert(A).mv(v)` is equivalent to `linear_solve(A, v, solver).value`.
    See [`lineax.linear_solve`][] for details on how the solution is defined
    for square, overdetermined, and underdetermined systems.

    The returned operator fully supports AD (both forward and reverse mode),
    `vmap`, and composition with other operators.

    **Arguments:**

    - `operator`: the linear operator to invert.
    - `solver`: the linear solver to use. Defaults to
        `AutoLinearSolver(well_posed=True)`.
    - `options`: additional options passed to the solver. Defaults to `None`.
    - `state`: if passed, this should be the state of the solver, as initialised by
        `solver.init(operator, options)`. This is useful for reusing the result of an
        already-computed `solver.init` (e.g. a matrix factorisation). If not passed
        then it will be initialised, with gradients stopped through the operator (as
        in [`lineax.linear_solve`][]).
    - `throw`: as [`lineax.linear_solve`][]. Defaults to `True`.

    **Returns:**

    A linear operator whose `mv` solves `operator @ x = v`. Do not rely on which type of
    [`lineax.AbstractLinearOperator`][] this is, as that may change in future versions.
    """
    if options is None:
        options = {}

    # Factorise here, eagerly, so that every `linear_solve` below shares it.
    state = resolve_state(operator, solver, state, options, only_solves=True)

    def solve_fn(vector):
        return linear_solve(
            operator,
            vector,
            solver,
            state=state,
            options=options,
            throw=throw,
        ).value

    tags = invert_tags(tags_from_checks(operator))
    if not assumed_full_rank(solver, operator):
        # The pseudoinverse of a rank-deficient triangular operator is generally not
        # triangular.
        tags -= {lower_triangular_tag, upper_triangular_tag}
    rank = _truncated_rank(solver, operator)
    if rank is not None:
        # The pseudoinverse of a lower-rank approximation of `operator` need not share
        # the properties of `operator`, e.g. its rank, or being triangular. It has at
        # most the rank of the approximation, and at least the declared lower bound,
        # or that rank if it is smaller (as `init` checks). With an `AbstractHEVD` it is
        # still Hermitian, and semidefinite if `operator` is.
        if isinstance(solver, AbstractHEVD):
            tags = tags & {
                hermitian_tag,
                semidefinite_tag,
                positive_semidefinite_tag,
                negative_semidefinite_tag,
            }
        else:
            tags = frozenset()
        lo, _ = rank_range(operator)
        tags = tags | {RankRangeTag(min(lo, rank), rank)}
    return FunctionLinearOperator(solve_fn, operator.out_structure(), tags)


# Work around JAX issue #22011,
# as well as https://github.com/patrick-kidger/diffrax/pull/387#issuecomment-2174488365
def stop_gradient_transpose(ct, x):
    return (ct,)


ad.primitive_transposes[stop_gradient_p] = stop_gradient_transpose
