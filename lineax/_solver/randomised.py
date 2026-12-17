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

import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
from equinox import AbstractVar
from jaxtyping import Array, PRNGKeyArray, Shaped

from .._operator import AbstractLinearOperator, in_dtype, max_rank
from .base import AbstractDirectLinearSolver
from .misc import flat_matmat


_SolverState = TypeVar("_SolverState")


# The concrete solvers list this before their other base class, as that declares the
# `_kept_rank` implemented here as abstract.
class AbstractRandomisedSolver(AbstractDirectLinearSolver[_SolverState]):
    """Abstract base class for randomised linear solvers.

    Randomised solvers apply the operator to random vectors, and decompose only its
    projection onto the space that the results span, instead of materialising the
    operator. See [`lineax.RandomisedSVD`][] and [`lineax.RandomisedHEVD`][].

    All of them have the following fields, which are described there:

    - `oversample`: `int`
    - `key`: `PRNGKeyArray | None`
    - `target_rank`: `int | None`
    """

    oversample: AbstractVar[int]
    key: AbstractVar[PRNGKeyArray | None]
    target_rank: AbstractVar[int | None]

    def __check_init__(self):
        if self.oversample < 0:
            raise ValueError("`oversample` must be non-negative.")
        if self.target_rank is not None and self.target_rank < 1:
            raise ValueError("`target_rank` must be at least 1.")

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

    def _range_finder(self, operator: AbstractLinearOperator) -> Shaped[Array, "m k"]:
        """Returns orthonormal columns whose span approximately contains the dominant
        `rank`-dimensional part of the range of `operator`, with `rank` as returned by
        `_kept_rank`. If `operator` has rank at most `rank`, then their span contains
        its whole range (up to floating point error).

        This is the part that the randomised solvers have in common. It is Algorithm 4.1
        of Halko, Martinsson and Tropp (2011).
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
        # Oversample: this makes the solution more accurate, and allows for checking the
        # declared rank. The limit is not also the input size: a tall operator needs the
        # oversampling just as much.
        sketch_size = min(rank + self.oversample, operator.out_size())
        # JAX libraries usually require an explicit key. A fixed default is fine here
        # as, if the operator has rank at most `rank`, the solution does not depend on
        # the key, up to floating point error: there are never fewer probes than its
        # rank, so whichever they are, they explore its whole range (with probability
        # one). Oversampling keeps the floating point error small. A low-rank
        # approximation (with a `target_rank` below the rank) does depend on the key,
        # and a fixed default makes it reproducible.
        key = jr.key(0) if self.key is None else self.key
        probes = jr.normal(key, (operator.in_size(), sketch_size), dtype)
        q, _ = jnp.linalg.qr(flat_matmat(operator, probes))
        return q


# The documentation that the randomised solvers have in common. Each of them formats it
# with its own terms.

randomised_doc = """{summary}

This applies the operator to a few more random vectors than its declared rank (or a
smaller `target_rank`), projects the operator onto the space that the results span, and
decomposes only this small projection. For each random vector, this takes
{products}, instead of
materialising the operator.

If the rank of the operator is no larger than declared, then this returns the same
pseudoinverse solution as [`lineax.{solver}`][], up to floating point error.

A smaller `target_rank` instead gives the pseudoinverse solution for an approximation of
the operator of that rank, built from its {kept}.
This trades accuracy for fewer matrix-vector products: the approximation is accurate if
the {value}s that it leaves out are much smaller in magnitude than those that it
keeps, and a larger `oversample` makes it more accurate. Derivatives with respect to the
operator are computed as for the pseudoinverse solution of the approximation. These are
not exactly the derivatives of a truncated solve: even with a large `oversample`, their
relative error can be about the ratio of the largest {value} left out to the
smallest one kept (in magnitude).

With a smaller `target_rank`, [`lineax.slogdet`][] gives the log-pseudodeterminant of
the approximation: only its (at most `target_rank`) nonzero {value}s contribute.
This is not an approximation of the log-determinant of the operator. Likewise,
[`lineax.invert`][] gives the pseudoinverse of the approximation, without the tags of
the operator that need not hold for it.

{operators}
The rank is declared with a [`lineax.MaxRankTag`][]; see also [`lineax.max_rank`][]. As
a rule of thumb, this is faster than [`lineax.{solver}`][] if the declared rank (or a
smaller `target_rank`) plus `oversample` is less than about half of `{size}`, where
`{shape}` is the shape of the operator. For a large operator whose matrix-vector
products are cheap, or a large [`lineax.MatrixLinearOperator`][], it can be faster up to
about three quarters of `{size}`. If the operator is not declared to be low-rank, and
there is no smaller `target_rank`, then this covers the whole operator, and
[`lineax.{solver}`][] is usually faster.

This uses Algorithms 4.1 and {algorithm} of
[Halko, Martinsson and Tropp (2011)](https://arxiv.org/abs/0909.4061).
"""

randomised_init_doc = """**Arguments**:

- `rcond`: the relative cutoff for the pseudoinverse: {values}
    at most `rcond` times the largest are treated as zero. Defaults to a small multiple
    (currently 2) of `eps * {size}`, where `eps` is machine epsilon and `{shape}` is
    the shape of the operator. This is not small for large operators in single precision
    (about 0.02 for `N = 100000`), so consider passing a smaller value for those. On the
    other hand, pass a larger value if rounding errors in the matrix-vector products are
    larger than that, e.g. because they subtract large numbers that nearly cancel. A
    negative value is replaced with machine epsilon.
- `oversample`: how many more random vectors to use than the declared rank of the
    operator (or a smaller `target_rank`). (The total is never more than `N`.) These
    keep the rounding errors small, and make it possible to check the declared rank: an
    error is raised if the operator is found to have a larger rank than declared. This
    check only sees the sketch, so it can miss a wrong declaration, especially if
    `oversample` is only one or two. If `oversample` is zero then nothing is checked, so
    a wrong declaration may silently give a wrong solution. Even with a right one, the
    rounding errors can then be large for some keys. With a smaller `target_rank`, the
    declared rank is not checked, and these make the approximation more accurate.
- `key`: a PRNG key (e.g. from `jax.random.key`) used to generate the random vectors.
    Defaults to a fixed key, as the solution does not depend on it, up to floating point
    error. (With a smaller `target_rank`, the approximation does depend on it.)
- `target_rank`: if this is less than the declared rank of the operator (its
    [`lineax.max_rank`][]), then this solves with an approximation of the operator of
    this rank, as described above. Then the declared rank is not checked, as the
    operator is expected to have a larger rank. Nor is a declared lower bound on the
    rank that is more than `target_rank`, e.g. from [`lineax.full_rank_tag`][]. A
    larger `target_rank` has no effect. Defaults to `None`, for the declared rank.
"""
