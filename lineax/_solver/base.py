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

import abc
from typing import Any, Generic, Literal, TypeVar

import equinox as eqx
from jaxtyping import Array, PyTree

from .._operator import AbstractLinearOperator
from .._solution import RESULTS


_SolverState = TypeVar("_SolverState")


class AbstractLinearSolver(eqx.Module, Generic[_SolverState]):
    """Abstract base class for all linear solvers."""

    @abc.abstractmethod
    def init(
        self, operator: AbstractLinearOperator, options: dict[str, Any]
    ) -> _SolverState:
        """Do any initial computation on just the `operator`.

        For example, an LU solver would compute the LU decomposition of the operator
        (and this does not require knowing the vector yet).

        It is common to need to solve the linear system `Ax=b` multiple times in
        succession, with the same operator `A` and multiple vectors `b`. Within a single
        `jax.jit`, XLA will usually detect the repeated computation on the operator and
        perform it only once.

        This cannot be relied on outside of JIT, across separate JIT-compiled functions,
        between a `jax.lax.cond` branch and the code outside it, or inside a loop (on
        GPU, it is currently repeated on every step). In these cases, call `init`
        yourself and pass the result as `state`.

        !!! Example

            ```python
            # Chord method: find a root of `fn`, using only the Jacobian at `x`.
            operator = lx.MatrixLinearOperator(jax.jacfwd(fn)(x))
            solver = lx.LU()
            state = solver.init(operator, options={})  # Once, before the loop.

            def step(x, _):
                dx = lx.linear_solve(operator, fn(x), solver, state=state).value
                return x - dx, None

            x, _ = jax.lax.scan(step, x, length=20)
            ```

            See also [`optimistix.Chord`](https://docs.kidger.site/optimistix/api/root_find/#optimistix.Chord).

        **Arguments:**

        - `operator`: a linear operator.
        - `options`: a dictionary of any extra options that the solver may wish to
            accept.

        **Returns:**

        A PyTree of arbitrary Python objects.
        """

    @abc.abstractmethod
    def compute(
        self, state: _SolverState, vector: PyTree[Array], options: dict[str, Any]
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        """Solves a linear system.

        **Arguments:**

        - `state`: as returned from [`lineax.AbstractLinearSolver.init`][].
        - `vector`: the vector to solve against.
        - `options`: a dictionary of any extra options that the solver may wish to
            accept. For example, [`lineax.CG`][] accepts a `preconditioner` option.
            A solver accepting a `preconditioner` must return the same solution with
            or without it (only convergence may change): `lineax.linear_solve` stops
            gradients through the preconditioner on that basis.

        **Returns:**

        A 3-tuple of:

        - The solution to the linear system.
        - An integer indicating the success or failure of the solve. This is an integer
            which may be converted to a human-readable error message via
            `lx.RESULTS[...]`.
        - A dictionary of an extra statistics about the solve, e.g. the number of steps
            taken.
        """

    @abc.abstractmethod
    def transpose(
        self, state: _SolverState, options: dict[str, Any]
    ) -> tuple[_SolverState, dict[str, Any]]:
        """Transposes the result of [`lineax.AbstractLinearSolver.init`][].

        That is, it should be the case that
        ```python
        state_transpose, _ = solver.transpose(solver.init(operator, options), options)
        state_transpose2 = solver.init(operator.T, options)
        ```
        must be identical to each other.

        It is relatively common (in particular when differentiating through a linear
        solve) to need to solve both `Ax = b` and `A^T x = b`. This method makes it
        possible to avoid computing both `solver.init(operator)` and
        `solver.init(operator.T)` if one can be cheaply computed from the other.

        **Arguments:**

        - `state`: as returned from `solver.init`.
        - `options`: any extra options that were passed to `solve.init`.

        **Returns:**

        A 2-tuple of:

        - The state of the transposed operator.
        - The options for the transposed operator.
        """

    @abc.abstractmethod
    def conj(
        self, state: _SolverState, options: dict[str, Any]
    ) -> tuple[_SolverState, dict[str, Any]]:
        """Conjugate the result of [`lineax.AbstractLinearSolver.init`][].

        That is, it should be the case that
        ```python
        state_conj, _ = solver.conj(solver.init(operator, options), options)
        state_conj2 = solver.init(conj(operator), options)
        ```
        must be identical to each other.

        **Arguments:**

        - `state`: as returned from `solver.init`.
        - `options`: any extra options that were passed to `solve.init`.

        **Returns:**

        A 2-tuple of:

        - The state of the conjugated operator.
        - The options for the conjugated operator.
        """

    @abc.abstractmethod
    def assume_full_rank(self) -> bool:
        """Does this solver assume that every operator attains its maximum rank
        based on its tags and structure, [`lineax.max_rank`][]? That is full rank,
        unless the operator could not be full rank based on its tags or structure.

        When `False`, or when the operator could not be full rank based on its tags or
        structure, a more expensive backward pass is needed to account for the extra
        generality. In a custom linear solver, it is always safe to return False.

        If a solver cannot handle operators that could not be full rank based on their
        tags or structure, then it should raise an error for them in
        [`lineax.AbstractLinearSolver.init`][].

        **Arguments:**

        Nothing.

        **Returns:**

        Either `True` or `False`.
        """


class AbstractDirectLinearSolver(AbstractLinearSolver[_SolverState]):
    """Abstract base class for direct linear solvers.

    Direct solvers materialise the operator (as a matrix or factorisation) and
    can therefore expose the (log absolute) determinant from their factored state
    without any additional linear solves.
    """

    @abc.abstractmethod
    def slogdet(
        self, state: _SolverState, options: dict[str, Any]
    ) -> tuple[Array, Array]:
        """Compute `(sign, log|det(operator)|)` from the factored state.

        Follows the same convention as `numpy.linalg.slogdet`.

        **Arguments:**

        - `state`: as returned from [`lineax.AbstractLinearSolver.init`][].
        - `options`: any extra options that were passed to `solver.init`.

        **Returns:**

        A 2-tuple of `(sign, logabsdet)`.  `sign` is `nan` when it cannot be
        recovered from the factorisation (e.g. gram-matrix solvers such as
        [`lineax.Normal`][], or [`lineax.SVD`][]).
        """

    @abc.abstractmethod
    def slogdet_jvp(
        self,
        operator: AbstractLinearOperator,
        t_operator: AbstractLinearOperator,
        state: _SolverState,
        options: dict[str, Any],
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]] | None:
        """A custom JVP rule for [`lineax.slogdet`][] with respect to the operator, or
        `None` to use the default of computing `trace(A^-1 dA)` by solving with this
        solver, usually once per column.

        In a custom linear solver, it is always safe to return `None`. Whether this does
        so may only depend on static information, such as the tags of `operator`.

        **Arguments:**

        - `operator`: the operator.
        - `t_operator`: its tangent, a PyTree of the same structure, with `None` for any
            leaves without one. (As in `equinox.filter_jvp`.)
        - `state`: the result of `solver.init(operator, options)`. This has no tangent.
        - `options`: any extra options that were passed to `solver.init`.

        **Returns:**

        Either `None`, or a 2-tuple of the output of
        [`lineax.AbstractDirectLinearSolver.slogdet`][] and its tangent.
        """

    @abc.abstractmethod
    def basis(
        self,
        state: _SolverState,
        options: dict[str, Any],
        space: Literal["row", "null"],
    ) -> AbstractLinearOperator | None:
        """Read an orthonormal basis for a subspace of the operator's domain off the
        factored state. This is what [`lineax.null_space`][] and [`lineax.row_space`][]
        call, and they also provide the derivatives, so use those instead of calling
        this directly.

        This is optional: return `None` if the basis is not available, for example due
        to the factorisation not holding it, or for any `space` other than those below,
        as more may be added in future. (Or raise an error, to be more specific about
        why.) It is not called if the columns of the operator are known to be
        independent, as then neither basis depends on the factorisation. So a solver for
        only nonsingular operators can always return `None`.

        **Arguments:**

        - `state`: as returned from [`lineax.AbstractLinearSolver.init`][].
        - `options`: any extra options that were passed to `solver.init`.
        - `space`: either `"row"`, for the row space, or `"null"`, for the null space.

        **Returns:**

        Either `None`, or a linear operator from an array of shape `(k,)` to
        `operator.in_structure()`. Its range should be the subspace, and its columns
        should be orthonormal, in which case it should have [`lineax.unitary_tag`][]. If
        the dimension of the subspace is only known at runtime, then `k` should be an
        upper bound on it, some columns should be zero instead, and the operator should
        only have [`lineax.partial_isometry_tag`][].

        If a tolerance decides which columns are zero, then it must be the same as in
        `compute`, as derivatives of the basis use both. This method is called every
        time that the basis is applied, so any expensive work belongs in `init`. The
        adjoint of the operator is used as well, so must be available: for a
        [`lineax.FunctionLinearOperator`][], JAX must be able to transpose the function.
        """
