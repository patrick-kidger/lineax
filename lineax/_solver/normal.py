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

from typing import Any, TypeVar

import equinox.internal as eqxi
import jax
import jax.numpy as jnp
from jaxtyping import Array, PyTree

from .._operator import (
    AbstractLinearOperator,
    conj,
    linearise,
    maps_complex_to_real,
    maps_real_to_complex,
    materialise,
    TaggedLinearOperator,
)
from .._solution import RESULTS
from .._tags import positive_semidefinite_tag
from .base import AbstractDirectLinearSolver, AbstractLinearSolver
from .misc import check_rank_compat, check_real_or_complex, without_y0
from .randomised import AbstractSketchingSolver


_InnerSolverState = TypeVar("_InnerSolverState")


def _real_size(structure: PyTree[jax.ShapeDtypeStruct]) -> int:
    return sum(
        x.size * (2 if jnp.issubdtype(x.dtype, jnp.complexfloating) else 1)
        for x in jax.tree.leaves(structure)
    )


def _normal_preconditioner(options: dict[str, Any], tall: bool) -> dict[str, Any]:
    """The inner solver's options, but for `y0`: see `_normal_y0`."""
    preconditioner = options.get("preconditioner")
    inner_options = without_y0(options)
    if preconditioner is not None:
        preconditioner = linearise(preconditioner)
        if tall:
            inner_options["preconditioner"] = TaggedLinearOperator(
                preconditioner @ conj(preconditioner.transpose()),
                positive_semidefinite_tag,
            )
        else:
            inner_options["preconditioner"] = TaggedLinearOperator(
                conj(preconditioner.transpose()) @ preconditioner,
                positive_semidefinite_tag,
            )
    return inner_options


def _normal_y0(options: dict[str, Any], tall: bool) -> dict[str, Any]:
    """The inner solver's `y0`, if any, as a dictionary of options.

    This is kept apart from `_normal_preconditioner` because it is not part of the
    solver state: an initial guess belongs to a single solve (see `linear_solve`).
    """
    if "y0" not in options:
        return {}
    y0 = options["y0"]
    if tall:
        return {"y0": y0}
    # When wide, the inner problem is for `y`, where `x = Aᴴy`, so a guess at `x` has to
    # be mapped into it. A preconditioner `M ≈ A⁺` gives the cheap approximation
    # `Mᴴ y0 ≈ (A⁺)ᴴ y0`. Without one there is no cheap map (it would take another
    # solve), so the inner solve starts from zero. This changes only where the
    # iterations start, as the solution `Aᴴy` has the minimum norm whatever the start.
    preconditioner = options.get("preconditioner")
    if preconditioner is None:
        return {}
    return {"y0": conj(preconditioner.transpose()).mv(y0)}


class Normal(
    AbstractLinearSolver[
        tuple[_InnerSolverState, eqxi.Static, AbstractLinearOperator, dict[str, Any]]
    ]
):
    """Wrapper for an inner solver of positive (semi)definite systems. The
    wrapped solver handles possibly nonsquare systems $Ax = b$ by applying the
    inner solver to the normal equations

    $A^* A x = A^* b$

    if $m \\ge n$, otherwise

    $A A^* y = b$,

    where $x = A^* y$.

    If the inner solver solves systems with positive definite $A$, the wrapped
    solver solves systems with full rank $A$.

    If the inner solver solves systems with positive semidefinite $A$, the
    wrapped solver solves systems with arbitrary, possibly rank deficient, $A$.

    Note that this squares the condition number, so applying this method to an
    iterative inner solver may result in slow convergence and high sensitivity
    to roundoff error. In this case it may be advantageous to choose an
    appropriate preconditioner or initial solution guess for the problem.

    This wrapper adjusts the following `options` before passing to the inner
    operator (as passed to `lx.linear_solve(..., options=...)`).

    - `preconditioner`: A [`lineax.AbstractLinearOperator`][] to be used as
        preconditioner. Defaults to [`lineax.IdentityLinearOperator`][]. This
        should be an approximation of the (pseudo)inverse of $A$. When passed
        to the inner solver, the preconditioner $M$ is replaced by $M M^*$ and
        $M^* M$ in the first and second versions of the normal equations,
        respectively.

    - `y0`: An initial estimate of the solution of the linear system $Ax = b$.
        Defaults to all zeros. In the second version of the normal equations,
        $y_0$ is replaced with $M^* y_0$, where $M$ is the given outer
        preconditioner. Without a preconditioner, $y_0$ is ignored in that case.

    !!! Info

        Good choices of inner solvers are the direct [`lineax.Cholesky`][] and
        the iterative [`lineax.CG`][].

    """

    inner_solver: AbstractLinearSolver[_InnerSolverState]

    def init(self, operator, options):
        check_rank_compat(self, operator)
        # Compare real dimensions, of which each complex number has two, as this matters
        # if only one of the input and output is complex. E.g. a real FFT is tall. The
        # Gram operator acts on the input (if tall) or the output. If all of this is
        # real then this gives the correct solution, even if the other one is complex.
        tall = _real_size(operator.out_structure()) >= _real_size(
            operator.in_structure()
        )
        gram_structure = operator.in_structure() if tall else operator.out_structure()
        if any(
            jnp.issubdtype(x.dtype, jnp.complexfloating)
            for x in jax.tree.leaves(gram_structure)
        ):
            check_real_or_complex(self, operator)
        # Direct solvers materialise the operator; materialise first to avoid
        # computing (op^H @ op).as_matrix() twice via the two branches.
        # For iterative and randomised solvers we only linearise to avoid eager
        # materialisation.
        lin_op = (
            materialise(operator)
            if _materialise_first(self.inner_solver)
            else linearise(operator)
        )
        if tall:
            inner_operator = conj(lin_op.transpose()) @ lin_op
        else:
            inner_operator = lin_op @ conj(lin_op.transpose())
        inner_operator = TaggedLinearOperator(inner_operator, positive_semidefinite_tag)
        inner_options = _normal_preconditioner(options, tall)
        inner_state = self.inner_solver.init(inner_operator, inner_options)
        operator_conj_transpose = conj(lin_op.transpose())
        return inner_state, eqxi.Static(tall), operator_conj_transpose, inner_options

    def compute(
        self,
        state: tuple[
            _InnerSolverState, eqxi.Static, AbstractLinearOperator, dict[str, Any]
        ],
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        inner_state, tall, operator_conj_transpose, inner_options = state
        tall = tall.value
        del state
        inner_options = inner_options | _normal_y0(options, tall)
        if tall:
            vector = operator_conj_transpose.mv(vector)
        solution, result, extra_stats = self.inner_solver.compute(
            inner_state, vector, inner_options
        )
        if not tall:
            solution = operator_conj_transpose.mv(solution)
        return solution, result, extra_stats

    def transpose(
        self,
        state: tuple[
            _InnerSolverState, eqxi.Static, AbstractLinearOperator, dict[str, Any]
        ],
        options: dict[str, Any],
    ):
        inner_state, tall, operator_conj_transpose, inner_options = state
        inner_state_transpose, inner_options = self.inner_solver.transpose(
            inner_state, inner_options
        )
        state_transpose = (
            inner_state_transpose,
            eqxi.Static(not tall.value),
            operator_conj_transpose.transpose(),
            inner_options,
        )
        # `y0` is a guess at the solution of this problem, not its transpose.
        return state_transpose, without_y0(options)

    def conj(
        self,
        state: tuple[
            _InnerSolverState, eqxi.Static, AbstractLinearOperator, dict[str, Any]
        ],
        options: dict[str, Any],
    ):
        inner_state, tall, operator_conj_transpose, inner_options = state
        inner_state_conj, inner_options = self.inner_solver.conj(
            inner_state, inner_options
        )
        state_conj = (
            inner_state_conj,
            tall,
            conj(operator_conj_transpose),
            inner_options,
        )
        return state_conj, without_y0(options)

    def assume_full_rank(self):
        return self.inner_solver.assume_full_rank()

    def slogdet(
        self,
        state: tuple[
            _InnerSolverState, eqxi.Static, AbstractLinearOperator, dict[str, Any]
        ],
        options: dict[str, Any],
    ) -> tuple[Array, Array]:
        if not _is_direct(self.inner_solver):
            raise TypeError(
                f"`Normal.slogdet` requires a direct inner solver, "
                f"got {type(self.inner_solver).__name__}. "
                f"Use a direct solver such as `lx.Cholesky()`."
            )
        inner_state, _, conj_transpose, inner_options = state
        if maps_real_to_complex(conj_transpose) or maps_complex_to_real(conj_transpose):
            raise ValueError(
                "`Normal.slogdet` may only be used with operators for which the inputs "
                "and outputs are either all real or all complex."
            )
        # log|det(A^H A)| = 2 * log|det(A)| for tall A (m >= n)
        # log|det(A A^H)| = 2 * log|det(A)| for wide A (m < n)
        # so log|det(A)| = 0.5 * log|det(normal_operator)|
        # The gram matrix construction destroys sign information, so sign is nan.
        inner_sign, inner_lad = self.inner_solver.slogdet(inner_state, inner_options)  # pyright: ignore[reportAttributeAccessIssue]
        lad = 0.5 * inner_lad
        # The gram operator has the operator's dtype, and so does its `sign`: complex
        # for a complex operator, unlike the always-real `lad`.
        sign = jnp.array(jnp.nan, dtype=inner_sign.dtype)
        return sign, lad

    def slogdet_jvp(self, operator, t_operator, state, options):
        del operator, t_operator, state, options
        return None


Normal.__init__.__doc__ = """**Arguments:**

- `inner_solver`: The solver to wrap. It should support solving positive
  definite systems or positive semidefinite systems
"""


def _is_direct(solver: AbstractLinearSolver) -> bool:
    """Returns `True` if `solver` is a direct solver that supports `slogdet`.

    Direct solvers (e.g. [`lineax.LU`][], [`lineax.Cholesky`][],
    [`lineax.SVD`][], [`lineax.Triangular`][], [`lineax.Diagonal`][],
    [`lineax.Tridiagonal`][]) can compute determinants from their factored state.

    [`lineax.Normal`][] with a direct inner solver also satisfies this check.
    """
    if isinstance(solver, Normal):
        return _is_direct(solver.inner_solver)
    return isinstance(solver, AbstractDirectLinearSolver)


def _materialise_first(solver: AbstractLinearSolver) -> bool:
    """Returns `True` if an operator should be materialised before passing its gram
    operator to `solver`.

    This is the case for all direct solvers, except for the randomised ones, as those
    only use matrix-vector products.
    """
    if isinstance(solver, Normal):
        return _materialise_first(solver.inner_solver)
    return _is_direct(solver) and not isinstance(solver, AbstractSketchingSolver)
