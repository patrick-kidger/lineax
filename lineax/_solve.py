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
from typing import Any, TypeAlias

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.core
import jax.interpreters.ad as ad
import jax.lax as lax
import jax.numpy as jnp
import jax.tree_util as jtu
from equinox.internal import ω
from jax._src.ad_util import stop_gradient_p
from jaxtyping import ArrayLike, PyTree

from ._custom_types import sentinel
from ._misc import inexact_asarray, strip_weak_dtype
from ._operator import (
    AbstractLinearOperator,
    FunctionLinearOperator,
    IdentityLinearOperator,
    is_hermitian,
    linearise,
    max_rank,
    TaggedLinearOperator,
    TangentLinearOperator,
)
from ._solution import RESULTS, Solution
from ._solver import (
    AutoLinearSolver,
    Cholesky,
    Circulant,
    HEVD,
    LSMR,
    Normal,
    QR,
    SVD,
)
from ._solver.base import (
    AbstractDirectLinearSolver as AbstractDirectLinearSolver,
    AbstractLinearSolver as AbstractLinearSolver,
)
from ._solver.misc import pack_structures, without_y0
from ._tags import (
    invert_tags,
    positive_semidefinite_tag,
    tags_from_checks,
)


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
        solution, result, stats = result.error_if(
            (solution, result, stats),
            result != RESULTS.successful,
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


def _squared_rcond(rcond: float | None, n: int, m: int, dtype) -> float:
    """`resolve_rcond(rcond, n, m, dtype) ** 2`, as a Python `float`.

    A pure-Python mirror of [`resolve_rcond`][] (no `jnp.where`), so the result stays a
    Python scalar -- HEVD's `rcond` is `float | None`, and under the recursive gram
    solve `resolve_rcond` of a non-`None` rcond would otherwise produce a traced array.

    Squaring reproduces the original solver's rank cutoff on the gram's eigenvalues
    `σ²`, since `σ² > rcond²·σ²ₘₐₓ  <=>  σ > rcond·σₘₐₓ`.
    """
    eps = float(jnp.finfo(dtype).eps)
    if rcond is None:
        rcond = 2 * eps * max(n, m)
    elif rcond < 0:
        rcond = eps
    return float(rcond) ** 2


# Solver types whose factorisation *may* cheaply yield the gram (pseudo)inverse
# `(AᴴA)⁺`. Whether one actually does can depend on the state (e.g. `Normal` only when
# tall), so `_has_gram_partner` is the definitive runtime check; see `_gram_partner`.
_MaybeHasGramPartner: TypeAlias = QR | SVD | HEVD | Normal | Circulant


def _has_gram_partner(solver: AbstractLinearSolver, state: Any) -> bool:
    """Can the (pseudo)inverse for A^H A actually be inferred from solver's state?"""
    if isinstance(solver, Normal):
        _, tall, _, _ = state
        return tall.value  # inner operator is `AᴴA`; when wide it is `AAᴴ`
    return isinstance(solver, _MaybeHasGramPartner)


def _gram_partner(
    solver: _MaybeHasGramPartner,
    gram_operator: AbstractLinearOperator,
    state: Any,
) -> tuple[AbstractLinearSolver, Any, dict[str, Any]]:
    """Return the solver, state, and options for solving `(AᴴA)⁺ v`.

    Requires `_has_gram_partner(solver, state)` and `gram_operator = AᴴA`.

    Each candidate solver's gram partner -- a solver representing the (pseudo)inverse of
    the gram matrix `AᴴA` -- is obtained from the existing factorisation with no further
    decomposition:

        QR       `A = QR`    -> `Cholesky`, since `AᴴA = RᴴR` (`R` is the factor)
        SVD      `A = UΣVᴴ`  -> `HEVD` with eigenvectors `V`, eigenvalues `σ²`
        HEVD     `A = VWVᴴ`  -> `HEVD` with eigenvectors `V`, eigenvalues `w²`
        Normal   (tall)      -> its inner solver, which already factorises `AᴴA`
        Circulant `A = FᴴΛF` -> `Circulant` with eigenvalues `|λ|²`

    The JVP uses this to collapse the two nested solves against `Aᴴ` (the inner adjoint
    solve and the outer `A⁺`) into one gram solve. Routing it back through
    `linear_solve_p` -- rather than applying the factors directly -- keeps it correct
    under higher-order autodiff, since the gram solve then uses lineax's
    pseudoinverse-aware adjoint rather than differentiating through the factorisation.
    """
    if isinstance(solver, Normal):
        inner_state, tall, _, inner_options = state
        if not tall.value:
            # Wide: the inner solver factorises `AAᴴ`, not `AᴴA`. `_has_gram_partner`
            # excludes this, so reaching here is a caller bug.
            raise ValueError("`Normal` has a gram partner only for tall operators")
        # For tall A, the cached inner solver already acts on AᴴA. The
        # primal starting guess is supplied per solve and is absent from the state.
        return solver.inner_solver, inner_state, inner_options
    if isinstance(solver, QR):
        if not solver.assume_full_rank():
            # The shortcut below relies on a full-rank, *non-pivoted* factorisation.
            # A future rank-revealing/pivoted QR would give `A P = Q R`, so the gram is
            # `AᴴA = P RᴴR Pᵀ` (permuted) and, when rank-deficient, `RᴴR` is singular --
            # in neither case is a plain `Cholesky(R)` the gram (pseudo)inverse. Fail
            # loudly so such a solver is forced to supply its own gram partner rather
            # than silently returning a permutation-dropped or rank-deficient result.
            # (Inert for the current QR, whose `assume_full_rank()` is always `True`.)
            raise ValueError(
                "the `QR` gram partner assumes a full-rank, non-pivoted "
                "factorisation; a rank-revealing QR must supply its own"
            )
        (a, _), transpose, _ = state
        if transpose.value:
            # Full-rank QR reaches the gram path only when `rows > columns` (tall),
            # where the stored factorisation is of `A` itself (not `Aᴴ`).
            raise ValueError("`QR` has a gram partner only for tall operators")
        # Tall `A = QR` => `AᴴA = RᴴR`: the QR factor `R` is the upper Cholesky factor.
        r = a[: a.shape[1]]
        return Cholesky(), (r, jnp.asarray(False)), {}
    packed = pack_structures(gram_operator)
    if isinstance(solver, Circulant):
        (eigenvalues, is_complex), _ = state
        # `A = Fᴴ diag(λ) F` => `AᴴA = Fᴴ diag(|λ|²) F`, i.e. `AᴴA` is itself circulant
        # with eigenvalues `|λ|²`. (These are real and nonnegative, matching the PSD tag
        # on `gram_operator`; for a real `A` only half the spectrum is stored, and that
        # remains true of the gram, so `is_complex` carries over unchanged.)
        n = gram_operator.in_size()
        rcond = _squared_rcond(solver.rcond, n, n, eigenvalues.dtype)
        # `conj(λ)λ` rather than `abs(λ)**2`, to keep the complex dtype that
        # `Circulant.init` would have produced. (The imaginary part is exactly zero.)
        gram_eigenvalues = eigenvalues.conj() * eigenvalues
        gram_solver = Circulant(well_posed=solver.well_posed, rcond=rcond)
        return gram_solver, ((gram_eigenvalues, is_complex), packed), {}
    if isinstance(solver, SVD):
        (u, s, vt), rank_bound, _ = state
        # `(AᴴA)⁺ = V Σ⁻² Vᴴ`.
        eigenvalues, eigenvectors = s**2, vt.conj().T
        rcond = _squared_rcond(solver.rcond, vt.shape[1], u.shape[0], s.dtype)
    else:
        (w, eigenvectors), rank_bound, _ = state
        # `(AᴴA)⁺ = (A²)⁺ = V W⁻² Vᴴ`.
        eigenvalues = w**2
        m = eigenvectors.shape[0]
        rcond = _squared_rcond(solver.rcond, m, m, w.dtype)
    # Both states hold their retained components as a leading slice ordered by
    # descending magnitude, which squaring preserves, so the rank bound carries over.
    return HEVD(rcond=rcond), ((eigenvalues, eigenvectors), rank_bound, packed), {}


@eqxi.filter_primitive_jvp
def _linear_solve_jvp(primals, tangents):
    operator, state, vector, options, solver, throw = primals
    t_operator, t_state, t_vector, t_options, t_solver, t_throw = tangents
    jtu.tree_map(_assert_false, (t_state, t_options, t_solver, t_throw))
    del t_state, t_options, t_solver, t_throw

    # Note that we pass throw=True unconditionally to all the tangent solves, as there
    # is nowhere we can pipe their error to.
    # This is the primal solve so we can respect the original `throw`.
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
    if any(t is not None for t in jtu.tree_leaves(t_operator, is_leaf=_is_none)):
        t_operator = TangentLinearOperator(operator, t_operator)
        t_operator = linearise(t_operator)  # optimise for matvecs
        # -A'x term
        vec = (-(t_operator.mv(solution) ** ω)).ω
        vecs.append(vec)
        rows, columns = operator.out_size(), operator.in_size()
        assume_independent_rows = solver.assume_full_rank() and rows <= columns
        assume_independent_columns = solver.assume_full_rank() and columns <= rows
        if not assume_independent_rows or not assume_independent_columns:
            operator_conj_transpose = operator.H
            t_operator_conj_transpose = t_operator.H
            if is_hermitian(operator):
                # `Aᴴ = A`, so `init(Aᴴ) == init(A)`: the existing state already serves
                # as the adjoint state. This holds for any solver, so the fast path is
                # keyed on the operator rather than on the solver.
                state_conj_transpose, options_conj_transpose = state, options
            else:
                state_conj, options_conj = solver.conj(state, options)
                state_conj_transpose, options_conj_transpose = solver.transpose(
                    state_conj, options_conj
                )
        if not assume_independent_rows:
            lst_sqr_diff = (vector**ω - operator.mv(solution) ** ω).ω
            tmp = t_operator_conj_transpose.mv(lst_sqr_diff)  # pyright: ignore
            # This term is `A⁺ (Aᴴ)⁺ w = (AᴴA)⁺ w`. If the solver has a gram partner,
            # compute `(AᴴA)⁺ w` in a single gram solve against `AᴴA`; otherwise fall
            # back to the generic nested adjoint solve (whose result is later
            # left-multiplied by `A⁺` along with the other `vecs`). The gram operator
            # is never materialised -- the gram solve reads only `gram_state` -- but it
            # carries the right structure and (for higher-order autodiff) tangent.
            if _has_gram_partner(solver, state):
                gram_operator = TaggedLinearOperator(
                    operator.H @ operator, positive_semidefinite_tag
                )
                gram_solver, gram_state, gram_options = _gram_partner(
                    solver, gram_operator, state
                )
                gram_inv, _, _ = eqxi.filter_primitive_bind(
                    linear_solve_p,
                    gram_operator,
                    gram_state,
                    tmp,
                    gram_options,
                    gram_solver,
                    True,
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
                    True,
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
                True,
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
        linear_solve_p, operator, state, vecs, options, solver, True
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
    operator, state, vector, options, solver, _ = inputs
    jtu.tree_map(
        _assert_defined, (operator, state, options, solver), is_leaf=_is_undefined
    )
    cts_solution = jtu.tree_map(
        ft.partial(eqxi.materialise_zeros, allow_struct=True),
        operator.in_structure(),
        cts_solution,
    )
    operator_transpose = operator.transpose()
    state_transpose, options_transpose = solver.transpose(state, without_y0(options))
    cts_vector, _, _ = eqxi.filter_primitive_bind(
        linear_solve_p,
        operator_transpose,
        state_transpose,
        cts_solution,
        options_transpose,
        solver,
        True,  # throw=True unconditionally: nowhere to pipe result to.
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


def _check_rank_compat(
    solver: "AbstractLinearSolver", operator: AbstractLinearOperator
):
    if solver.assume_full_rank():
        dim_bound = min(operator.in_size(), operator.out_size())
        if max_rank(operator) < dim_bound:
            raise ValueError(
                f"Operator is declared to have rank at most {max_rank(operator)}, "
                f"which is less than its full rank of {dim_bound}. This solver "
                f"({type(solver).__name__}) assumes the operator is full rank. Use a "
                "solver with `assume_full_rank() == False` (e.g. "
                "`AutoLinearSolver(well_posed=False)` or `lineax.SVD()`) to handle "
                "rank-deficient systems via the pseudoinverse."
            )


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

        A preconditioner only affects how quickly a solver converges, not the
        solution it returns, so it is never differentiated through: gradients are
        automatically stopped on `options["preconditioner"]`, and it may safely be
        built from the operator being differentiated. Other entries of `options`
        (such as an initial guess `y0`) must not depend on differentiated
        quantities, and raise an error if they do.

    - `state`: If performing multiple linear solves with the same operator, then some
        computation can be saved by recording and reusing some information; for example
        the matrix factorisation of the operator. This value should be the result of
        calling [`lineax.AbstractLinearSolver.init`][] on the provided `operator`.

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
    if "preconditioner" in options:
        # A preconditioner may change how fast a solve converges, but never which
        # solution it returns: every solver must still return the pseudoinverse
        # solution, which is what the JVP rule below differentiates. Its derivative
        # contribution is therefore exactly zero, so drop it rather than have the
        # `nondifferentiable` guard on `options` below raise for a preconditioner
        # built from a differentiated operator (e.g. a Jacobi or Nyström one).
        # The rest of `options` keeps that guard: `y0` can affect the solution.
        dynamic_pre, static_pre = eqx.partition(options["preconditioner"], eqx.is_array)
        options = {
            **options,
            "preconditioner": eqx.combine(lax.stop_gradient(dynamic_pre), static_pre),
        }
    vector = jtu.tree_map(inexact_asarray, vector)
    vector_struct = strip_weak_dtype(jax.eval_shape(lambda: vector))
    operator_out_structure = strip_weak_dtype(operator.out_structure())
    # `is` to handle tracers
    if eqx.tree_equal(vector_struct, operator_out_structure) is not True:
        raise ValueError(
            "Vector and operator structures do not match. Got a vector with structure "
            f"{vector_struct} and an operator with out-structure "
            f"{operator_out_structure}"
        )
    if isinstance(operator, IdentityLinearOperator):
        # The inverse of an `IdentityLinearOperator` is its transpose: it is square, so
        # this is just the same operator with its input and output structures swapped.
        # (Which matters when those structures are laid out differently: the solution
        # must have the operator's in-structure, not its out-structure.)
        return Solution(
            value=operator.T.mv(vector),
            result=RESULTS.successful,
            state=state,
            stats={},
        )
    if state == sentinel:
        _check_rank_compat(solver, operator)
        dynamic_operator, static_operator = eqx.partition(operator, eqx.is_array)
        stopped_operator = eqx.combine(
            lax.stop_gradient(dynamic_operator), static_operator
        )
        state = solver.init(stopped_operator, options)

    dynamic_state, static_state = eqx.partition(state, eqx.is_array)
    dynamic_state = lax.stop_gradient(dynamic_state)
    state = eqx.combine(dynamic_state, static_state)
    options = eqxi.nondifferentiable(
        options, name="`lineax.linear_solve(..., options=...)`"
    )
    solver = eqxi.nondifferentiable(
        solver, name="`lineax.linear_solve(..., solver=...)`"
    )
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
) -> FunctionLinearOperator:
    r"""Returns a [`lineax.FunctionLinearOperator`][] representing the
    (pseudo)inverse of `operator`.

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

    A [`lineax.FunctionLinearOperator`][] whose `mv` solves `operator @ x = v`.
    """
    if options is None:
        options = {}

    _check_rank_compat(solver, operator)
    if state == sentinel:
        dynamic_operator, static_operator = eqx.partition(operator, eqx.is_array)
        stopped_operator = eqx.combine(
            lax.stop_gradient(dynamic_operator), static_operator
        )
        state = solver.init(stopped_operator, options)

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
    return FunctionLinearOperator(solve_fn, operator.out_structure(), tags)


# Work around JAX issue #22011,
# as well as https://github.com/patrick-kidger/diffrax/pull/387#issuecomment-2174488365
def stop_gradient_transpose(ct, x):
    return (ct,)


ad.primitive_transposes[stop_gradient_p] = stop_gradient_transpose
