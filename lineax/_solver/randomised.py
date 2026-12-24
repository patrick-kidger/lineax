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

from typing import TypeVar

import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
from equinox import AbstractVar
from jaxtyping import Array, PRNGKeyArray, PyTree

from .._misc import num_columns
from .._operator import (
    AbstractLinearOperator,
    in_dtype,
    is_hermitian,
    matmat,
    max_rank,
)
from .base import AbstractDirectLinearSolver
from .misc import ravel_columns, unravel_columns


_SolverState = TypeVar("_SolverState")


# The concrete solvers list this before their other base class, as that declares the
# `_kept_rank` implemented here as abstract.
class AbstractSketchingSolver(AbstractDirectLinearSolver[_SolverState]):
    """Abstract base class for solvers that sketch the operator: they apply it to a few
    random vectors, and decompose only a small matrix built from the results, instead of
    materialising the operator. See
    [`lineax.RandomisedSVD`][], [`lineax.RandomisedHEVD`][] and
    [`lineax.NystromHEVD`][].

    They use a few more random vectors than the declared rank of the operator. The rank
    is declared with a [`lineax.MaxRankTag`][]; see also [`lineax.max_rank`][]. If the
    rank of the operator is no larger than declared, then they return the same
    pseudoinverse solution as the solver that decomposes the whole operator, up to
    floating point error. (With `probes` in place of the random vectors, this holds if
    the products of the operator with the probes span its range.)

    !!! warning "A smaller `target_rank`"

        With a `target_rank` below the declared rank, they instead give the
        pseudoinverse solution for an approximation of the operator of that rank, built
        from its largest singular values (or eigenvalues of largest magnitude). This
        trades accuracy for fewer matrix-vector products: the approximation is accurate
        if the values that it leaves out are much smaller in magnitude than those that
        it keeps. A larger `oversample` makes it more accurate, as do
        `power_iterations`, especially if the values that it leaves out decay slowly.

        - Derivatives with respect to the operator, also those of
            [`lineax.slogdet`][], raise a `NotImplementedError`, as the derivatives of
            the approximation can be far from those of a truncated solve: even with a
            large `oversample`, their relative error can be about the ratio of the
            largest value left out to the smallest one kept (in magnitude). Derivatives
            with respect to the vector are supported. If you have a use for derivatives
            with respect to the operator, please raise an issue at
            [github.com/patrick-kidger/lineax](https://github.com/patrick-kidger/lineax)
            describing your workflow: it will help us work out how best to support
            them.
        - [`lineax.slogdet`][] gives the log-pseudodeterminant of the approximation:
            only its (at most `target_rank`) nonzero values contribute. This is not an
            approximation of the log-determinant of the operator.
        - [`lineax.invert`][] gives the pseudoinverse of the approximation, without the
            tags of the operator that need not hold for it.

    The fields `target_rank`, `oversample`, `power_iterations`, `key` and `probes` are
    described with the `__init__` of each solver. [`lineax.RandomisedSVD`][] and
    [`lineax.RandomisedHEVD`][] project the operator onto the space that the results
    span, found with Algorithm 4.1 of
    [Halko, Martinsson and Tropp (2011)](https://arxiv.org/abs/0909.4061), or with
    their Algorithm 4.4 if `power_iterations` is positive. [`lineax.NystromHEVD`][]
    refines its random vectors with the same power iterations.
    """

    target_rank: AbstractVar[int | None]
    oversample: AbstractVar[int | None]
    power_iterations: AbstractVar[int]
    key: AbstractVar[PRNGKeyArray | None]
    probes: AbstractVar[PyTree[Array] | None]

    def __check_init__(self):
        if self.oversample is not None and self.oversample < 0:
            raise ValueError("`oversample` must be non-negative.")
        if self.target_rank is not None and self.target_rank < 1:
            raise ValueError("`target_rank` must be at least 1.")
        if self.power_iterations < 0:
            raise ValueError("`power_iterations` must be non-negative.")
        if self.probes is not None:
            if self.key is not None:
                raise ValueError(
                    "`key` cannot be passed with `probes`, which replace the random "
                    "vectors."
                )
            if self.oversample is not None:
                raise ValueError(
                    "`oversample` cannot be passed with `probes`: the probes beyond "
                    "the rank that is kept are the oversampling."
                )

    def _kept_rank(self, operator: AbstractLinearOperator) -> int:
        """Returns how many components of the decomposition `compute` uses: the
        declared upper bound on the rank of `operator`, or `target_rank` if that is
        smaller.
        """
        declared_rank = max_rank(operator)
        if self.target_rank is None:
            return declared_rank
        # Not more than the declared rank: that would only add random vectors, which
        # is what `oversample` is for.
        return min(self.target_rank, declared_rank)

    def _test_matrix(self, operator: AbstractLinearOperator) -> PyTree[Array]:
        """Returns the vectors that `operator` is applied to, as a "matrix" of vectors
        (see `lineax._operator.matmat`): `probes` if passed, and otherwise random
        vectors, `oversample` more than the rank returned by `_kept_rank` but not more
        than the output size of `operator`. With `power_iterations`, these are then
        refined by subspace iteration.
        """
        dtype = in_dtype(operator)
        structures = operator.in_structure(), operator.out_structure()
        if any(x.dtype != dtype for x in jtu.tree_leaves(structures)):
            # A real leaf would discard the imaginary part of a complex vector. And with
            # a float32 leaf next to a float64 one, rounding errors could exceed the
            # default `rcond`, which would give a wrong solution.
            raise ValueError(
                f"`{type(self).__name__}` may only be used with operators for which "
                "every leaf of the input and output has the same dtype. Cast the "
                "leaves to a common dtype, and compute the matrix-vector products in "
                "that dtype."
            )
        rank = self._kept_rank(operator)
        if self.probes is None:
            test_matrix = self._gen_probes(operator, rank)
        else:
            test_matrix = _validate_probes(
                self.probes, operator, rank, self.power_iterations
            )
        if self.power_iterations > 0:
            test_matrix = _subspace_iteration(
                operator, test_matrix, self.power_iterations
            )
        return test_matrix

    def _gen_probes(self, operator: AbstractLinearOperator, rank: int) -> PyTree[Array]:
        """Returns random vectors, `oversample` more than `rank` but not more than the
        output size of `operator` (or with `power_iterations`, than its smaller
        dimension), as a "matrix" of vectors.
        """
        oversample = 10 if self.oversample is None else self.oversample
        # Oversample: this makes the solution more accurate, and allows for checking the
        # declared rank. The limit is the output size, not the input size: `N` random
        # vectors span the input space, but more of them make the sketch of a tall
        # operator better conditioned, which reduces the rounding errors for unlucky
        # keys. With power iterations, though, there are at most `N`, as the loop in
        # `_subspace_iteration` needs the same number of vectors in every pass, and
        # products with the adjoint leave at most `N` independent ones.
        limit = operator.out_size()
        if self.power_iterations > 0:
            limit = min(limit, operator.in_size())
        sketch_size = min(rank + oversample, limit)
        # JAX libraries usually require an explicit key. A fixed default is fine here
        # as, if the operator has rank at most `rank`, the solution does not depend on
        # the key, up to floating point error: there are never fewer probes than its
        # rank, so whichever they are, they explore its whole range (with probability
        # one). Oversampling keeps the floating point error small. A low-rank
        # approximation (with a `target_rank` below the rank) does depend on the key,
        # and a fixed default makes it reproducible.
        key = jr.key(0) if self.key is None else self.key
        # Drawn as one matrix and then split up, so that a key gives the same vectors
        # whatever the structure of the operator's input.
        shape = (operator.in_size(), sketch_size)
        test_matrix = jr.normal(key, shape, in_dtype(operator))
        return unravel_columns(test_matrix, operator.in_structure())


_probes_layout = (
    "`probes` should have the structure of `operator.in_structure()`, with one extra "
    "trailing axis (of the same size on every leaf) indexing the probes."
)


def _validate_probes(
    probes: PyTree[Array],
    operator: AbstractLinearOperator,
    rank: int,
    power_iterations: int,
) -> PyTree[Array]:
    """Checks `probes`, and returns them."""
    try:
        num_probes = num_columns(probes, operator.in_structure())
    except ValueError as e:
        e.add_note(_probes_layout)
        raise
    if num_probes is None:
        raise ValueError(f"`probes` is a single vector. {_probes_layout}")
    dtype = in_dtype(operator)
    if any(x.dtype != dtype for x in jtu.tree_leaves(probes)):
        raise ValueError(
            f"`probes` must have the dtype of the operator's input, {dtype}."
        )
    if num_probes < rank:
        raise ValueError(
            f"There are {num_probes} `probes`, fewer than the {rank} components to "
            "keep: the declared rank of the operator, or `target_rank` if that is "
            "smaller. Pass more probes, or a smaller `target_rank`."
        )
    # With power iterations there can be at most `min(N, M)` vectors (see
    # `_gen_probes`). Raise, rather than use only the first ones, in case they span a
    # smaller space.
    limit = min(operator.in_size(), operator.out_size())
    if power_iterations > 0 and num_probes > limit:
        raise ValueError(
            f"There are {num_probes} `probes`, but with `power_iterations` there may "
            f"be at most {limit}: the smaller dimension of the operator."
        )
    return probes


def _subspace_iteration(
    operator: AbstractLinearOperator, test_matrix: PyTree[Array], power_iterations: int
) -> PyTree[Array]:
    """Applies `power_iterations` passes of subspace iteration to `test_matrix`. Each
    pass makes the leading singular vectors stand out more against the rest, at the
    cost of one product with the operator and one with its adjoint per vector. The
    orthonormalisations keep the smaller singular values from being rounded away.
    """
    # A loop traces the operator once (or twice), instead of twice per pass. It needs
    # the same number of vectors in every pass, which holds as there are at most
    # `min(N, M)` (see `_gen_probes` and `_validate_probes`).
    if is_hermitian(operator):
        # Then the adjoint is the operator itself, and a pass is two products with it.
        def hermitian_body(_, x):
            return orth(matmat(operator, x))

        return lax.fori_loop(0, 2 * power_iterations, hermitian_body, test_matrix)

    def body(_, x):
        return orth(adjoint_matmat(operator, orth(matmat(operator, x))))

    return lax.fori_loop(0, power_iterations, body, test_matrix)


def orth(matrix: PyTree[Array]) -> PyTree[Array]:
    """Orthonormalises the columns of a "matrix" of vectors (see
    `lineax._operator.matmat`): flattens them, takes `Q` of their QR decomposition, and
    splits its columns back up into vectors of the structure of those of `matrix`.
    """
    structure = jtu.tree_map(
        lambda x: jax.ShapeDtypeStruct(x.shape[:-1], x.dtype), matrix
    )
    q, _ = jnp.linalg.qr(ravel_columns(matrix))
    return unravel_columns(q, structure)


def adjoint_matmat(
    operator: AbstractLinearOperator, matrix: PyTree[Array]
) -> PyTree[Array]:
    """Applies the adjoint of `operator` to every column of `matrix`. If `operator` is
    tagged as Hermitian then `operator.H` is `operator` itself, so this needs no
    transpose: only `lineax.RandomisedSVD` can hit the error below.
    """
    try:
        return matmat(operator.H, matrix)
    except Exception as e:
        e.add_note(
            "lineax.RandomisedSVD: this was raised while computing matrix-vector "
            "products with the adjoint of the operator, which this solver requires. "
            "JAX could not transpose the operator, e.g. because it uses a "
            "`lax.while_loop`. If it is a linear function with a `jax.custom_vjp`, "
            'wrapping it in `lineax.JacobianLinearOperator(..., jac="bwd")` uses that '
            "for the adjoint. If the operator is Hermitian, tag it with "
            "`lineax.hermitian_tag` and use `lineax.RandomisedHEVD`. Otherwise, use a "
            "solver that does not require the adjoint, such as `lineax.SVD`."
        )
        raise


randomised_init_doc = """**Arguments**:

- `rcond`: the relative cutoff for the pseudoinverse: {values}
    at most `rcond` times the largest are treated as zero. Defaults to a small multiple
    (currently 2) of `eps * {size}`, where `eps` is machine epsilon and `{shape}` is
    the shape of the operator. This is not small for large operators in single precision
    (about 0.02 for `N = 100000`), so consider passing a smaller value for those. On the
    other hand, pass a larger value if rounding errors in the matrix-vector products are
    larger than that, e.g. because they subtract large numbers that nearly cancel. A
    negative value is replaced with machine epsilon.
- `target_rank`: if this is less than the declared rank of the operator (its
    [`lineax.max_rank`][]), then this solves with an approximation of the operator of
    this rank, as described in [`lineax.AbstractSketchingSolver`][]. Then the declared
    rank is not checked, as the operator is expected to have a larger rank. A declared
    lower bound on the rank that is more than `target_rank` (e.g. from
    [`lineax.full_rank_tag`][]) is checked only up to `target_rank`: an error is raised
    if fewer than `target_rank` values of the approximation lie above the `rcond`
    cutoff. A larger `target_rank` has no effect. Defaults to `None`, for the declared
    rank.
- `oversample`: how many more random vectors to use than the declared rank of the
    operator (or a smaller `target_rank`). (The total is never more than `N`.) These
    keep the rounding errors small, and make it possible to check the declared rank: an
    error is raised if the operator is found to have a larger rank than declared. This
    check only sees the sketch, so it can miss a wrong declaration, especially if
    `oversample` is only one or two. If `oversample` is zero then nothing is checked, so
    a wrong declaration may silently give a wrong solution. Even with a right one, the
    rounding errors can then be large for some keys. With a smaller `target_rank`, the
    declared rank is not checked, and these make the approximation more accurate.
    Defaults to `None`, for 10. Must not be passed with `probes`.
- `power_iterations`: how many passes of subspace iteration to apply to the random
    vectors (or `probes`) before sketching. Each pass takes {power_cost} per vector,
    and makes an approximation with a smaller `target_rank` more accurate, especially
    if the values that it leaves out decay slowly. With at least one pass, there are at
    most {min_size} vectors. Defaults to 0.
- `key`: a PRNG key (e.g. from `jax.random.key`) used to generate the random vectors.
    Defaults to a fixed key, as the solution does not depend on it, up to floating point
    error. (With a smaller `target_rank`, the approximation does depend on it.) Must not
    be passed with `probes`.
- `probes`: vectors to sketch the operator with, in place of random ones. A pytree with
    the structure and dtype of `operator.in_structure()`, plus one trailing axis
    indexing the probes. There must be at least as many as the declared rank (or a
    smaller `target_rank`). Any more are the oversampling, so `oversample` and `key`
    must not be passed; with exactly that many, the declared rank is not checked. The
    solution is that of the whole operator only if the operator's products with the
    probes span its range. Defaults to `None`, for random vectors.
"""
