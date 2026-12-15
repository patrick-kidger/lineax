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
from typing import Any, TypeAlias

import equinox as eqx
import equinox.internal as eqxi
import jax.lax as lax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree

from .._misc import resolve_rcond
from .._operator import (
    AbstractLinearOperator,
    is_hermitian,
    is_negative_semidefinite,
    is_positive_semidefinite,
    is_semidefinite,
    linearise,
    rank_range,
)
from .._solution import RESULTS
from .base import AbstractDirectLinearSolver
from .misc import (
    AbstractRandomisedSolver,
    flat_matmat,
    max_rank_message,
    min_rank_message,
    pack_structures,
    PackedStructures,
    randomised_range_finder,
    ravel_vector,
    unravel_solution,
)


# The static pair is the operator's rank range `(lo, hi)`, as certified in `init`.
# With a smaller `target_rank`, `hi` is that instead, and `lo` is 0 if it was larger.
# `compute` uses only the leading `hi` eigenpairs (when `hi` is less than the number of
# eigenpairs, `init` orders them by descending magnitude so that these are a leading
# slice), and when `lo == hi` every one of those is known to lie above the rcond cutoff,
# so it skips masking. The trailing eigenpairs are kept: when there are as many
# eigenpairs as the size of the operator (`v` is square), they span its null space. A
# sketch has fewer, so the null space cannot be recovered from it.
_HEVDState: TypeAlias = tuple[
    tuple[Array, Array], eqxi.Static[tuple[int, int]], PackedStructures
]


def _retained(state: _HEVDState) -> tuple[Array, Array]:
    (w, v), ranks, _ = state
    _, hi = ranks.value
    return w[:hi], v[:, :hi]


class AbstractHEVD(AbstractDirectLinearSolver[_HEVDState]):
    """Abstract base class for solvers that use the eigenvalue decomposition of a
    Hermitian operator. These differ only in how they compute it.
    """

    rcond: float | None = None

    @abc.abstractmethod
    def _eigh(self, operator: AbstractLinearOperator) -> tuple[Array, Array]:
        """Returns eigenvalues `w`, in ascending (signed) order, and eigenvectors `v`,
        such that `operator` is (approximately) `v @ diag(w) @ v^H`. There may be fewer
        of them than the size of the operator.
        """

    def _kept_rank(self, operator: AbstractLinearOperator) -> int:
        """Returns how many eigenpairs `compute` uses: the declared upper bound on the
        rank of `operator`.
        """
        _, hi = rank_range(operator)
        return hi

    def init(self, operator: AbstractLinearOperator, options: dict[str, Any]):
        del options
        if not is_hermitian(operator):
            raise ValueError(
                f"`{type(self).__name__}` may only be used for linear solves with "
                "Hermitian matrices."
            )
        # Ascending (signed) order. A sketch may hold fewer than `m` eigenpairs.
        w, v = self._eigh(operator)
        lo, hi = rank_range(operator)
        # Less than `hi` with a smaller `target_rank`. That truncates on purpose, so
        # the bounds above it are not checked, and a lower bound above it is not
        # passed on to `compute`.
        r = self._kept_rank(operator)
        if r < lo:
            lo = 0
        m = v.shape[0]
        if lo > 0 or r < w.shape[0]:
            # Check the declared bounds against the cutoff that `compute` masks at.
            # (`w` is nonempty, as `0 < lo` or `r < w.shape[0]`.)
            rcond = resolve_rcond(self.rcond, m, m, w.dtype) * jnp.max(jnp.abs(w))
            name = type(self).__name__
            if lo > 0:
                w = eqx.error_if(
                    w,
                    jnp.sum(jnp.abs(w) > rcond) < lo,
                    min_rank_message(name, lo, "eigenvalues"),
                )
            if r < w.shape[0]:
                # `compute` truncates to a leading slice, so order the eigenpairs by
                # descending magnitude, as cheaply as the tags allow.
                if r < hi:
                    # A smaller `target_rank` skips the check below, which would catch
                    # a mistagged PSD/NSD operator, so don't rely on the tags.
                    order = jnp.argsort(jnp.abs(w))[::-1]
                    w, v = w[order], v[:, order]
                elif is_positive_semidefinite(operator):
                    w, v = w[::-1], v[:, ::-1]
                elif is_negative_semidefinite(operator):
                    pass  # Already descending in magnitude.
                elif is_semidefinite(operator):
                    # The largest magnitudes are at one end or the other.
                    is_nsd = jnp.abs(w[0]) > jnp.abs(w[-1])
                    w = jnp.where(is_nsd, w, w[::-1])
                    v = jnp.where(is_nsd, v, v[:, ::-1])
                else:
                    order = jnp.argsort(jnp.abs(w))[::-1]
                    w, v = w[order], v[:, order]
                if r == hi:
                    # This also catches a mistagged PSD/NSD operator, whose large
                    # eigenvalues would sit on the truncated side.
                    w = eqx.error_if(
                        w,
                        jnp.max(jnp.abs(w[r:])) > rcond,
                        max_rank_message(name, r, "eigenvalue"),
                    )
        packed_structures = pack_structures(operator)
        return (w, v), eqxi.Static((lo, r)), packed_structures

    def compute(
        self,
        state: _HEVDState,
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        del options
        _, ranks, packed_structures = state
        w, v = _retained(state)
        vector = ravel_vector(vector, packed_structures)
        lo, hi = ranks.value
        if lo == hi:
            # Every retained eigenvalue was certified above the cutoff in `init`.
            rank = jnp.array(hi, dtype=int)
            w_inv = (jnp.array(1.0) / w).astype(v.dtype)
        else:
            m = v.shape[0]
            rcond = resolve_rcond(self.rcond, m, m, w.dtype)
            rcond = jnp.array(rcond, dtype=w.dtype)
            abs_w = jnp.abs(w)
            if w.size > 0:
                # Eigenvalues are signed and not magnitude-sorted; scale by max |w|.
                rcond = rcond * jnp.max(abs_w)
            # Not >=, or this fails with a matrix of all-zeros.
            mask = abs_w > rcond
            rank = mask.sum()
            safe_w = jnp.where(mask, w, 1)
            w_inv = jnp.where(mask, jnp.array(1.0) / safe_w, 0).astype(v.dtype)
        vHb = jnp.matmul(v.conj().T, vector, precision=lax.Precision.HIGHEST)
        solution = jnp.matmul(v, w_inv * vHb, precision=lax.Precision.HIGHEST)
        solution = unravel_solution(solution, packed_structures)
        return solution, RESULTS.successful, {"rank": rank}

    def transpose(self, state: _HEVDState, options: dict[str, Any]):
        del options
        (w, v), ranks, packed_structures = state
        # `A` is Hermitian, so `A^T = conj(A)` (with `w` real). The structure is
        # square symmetric, so the packed structures are unchanged.
        transpose_state = (w, v.conj()), ranks, packed_structures
        transpose_options = {}
        return transpose_state, transpose_options

    def conj(self, state: _HEVDState, options: dict[str, Any]):
        del options
        (w, v), ranks, packed_structures = state
        # `A` is Hermitian, so `conj(A) = conj(V) diag(w) conj(V)^H` (with `w` real).
        conj_state = (w, v.conj()), ranks, packed_structures
        conj_options = {}
        return conj_state, conj_options

    def slogdet(
        self, state: _HEVDState, options: dict[str, Any]
    ) -> tuple[Array, Array]:
        del options
        w, v = _retained(state)
        m = v.shape[0]
        rcond = resolve_rcond(self.rcond, m, m, w.dtype)
        abs_w = jnp.abs(w)
        if w.size > 0:
            threshold = jnp.array(rcond, dtype=w.dtype) * jnp.max(abs_w)
        else:
            threshold = jnp.array(rcond, dtype=w.dtype)
        mask = abs_w > threshold
        safe_w = jnp.where(mask, w, 1.0)
        # Eigenvalues are real, so `sign` is +/-1; take the eigenvectors' dtype so a
        # complex (Hermitian) operator yields a complex `sign`, matching
        # `numpy.linalg.slogdet` (and the complex `sign` returned by the other solvers).
        sign = jnp.prod(jnp.sign(safe_w)).astype(v.dtype)
        lad = jnp.sum(jnp.where(mask, jnp.log(abs_w), 0.0))
        return sign, lad

    def assume_full_rank(self):
        return False


class HEVD(AbstractHEVD):
    """Eigenvalue decomposition solver for Hermitian linear systems.

    The operator must be square and Hermitian (self-adjoint), but need not be
    definite or even nonsingular: in the singular case this solver returns
    the pseudoinverse solution. This is the optimised Hermitian analogue of
    [`lineax.SVD`][].

    If the operator is large and known to be low-rank then [`lineax.RandomisedHEVD`][]
    is usually faster, and uses only matrix-vector products.
    """

    def _eigh(self, operator: AbstractLinearOperator) -> tuple[Array, Array]:
        w, v = jnp.linalg.eigh(operator.as_matrix())
        return w, v


HEVD.__init__.__doc__ = """**Arguments**:

- `rcond`: the cutoff for handling zero entries on the diagonal. Defaults to machine
    precision times `N`, where `(N, N)` is the shape of the operator.
"""


class RandomisedHEVD(AbstractRandomisedSolver, AbstractHEVD):
    """Randomised eigenvalue decomposition solver for low-rank Hermitian linear systems.

    This applies the operator to a few more random vectors than its declared rank (or a
    smaller `target_rank`), projects the operator onto the space that the results span,
    and decomposes only this small projection. This takes two matrix-vector products for
    each random vector, instead of materialising the operator.

    If the rank of the operator is no larger than declared, then this returns the same
    pseudoinverse solution as [`lineax.HEVD`][], up to floating point error. A smaller
    `target_rank` instead gives the pseudoinverse solution for an approximation of the
    operator of that rank, built from its eigenvalues of largest magnitude. This trades
    accuracy for fewer matrix-vector products: the approximation is accurate if the
    eigenvalues that it leaves out are much smaller in magnitude than those that it
    keeps, and a larger `oversample` makes it more accurate.

    The operator must be square and Hermitian (self-adjoint), but need not be definite.
    Its rank is declared with a [`lineax.MaxRankTag`][]; see also [`lineax.max_rank`][].
    As a rule of thumb, this is faster than [`lineax.HEVD`][] if the declared rank (or a
    smaller `target_rank`) plus `oversample` is less than about half of `N`, where
    `(N, N)` is the shape of the operator. For a large operator whose matrix-vector
    products are cheap, or a large [`lineax.MatrixLinearOperator`][], it can be faster
    up to about three quarters of `N`. If the operator is not declared to be low-rank,
    and there is no smaller `target_rank`, then this covers the whole operator, and
    [`lineax.HEVD`][] is faster.

    This uses Algorithms 4.1 and 5.3 of
    [Halko, Martinsson and Tropp (2011)](https://arxiv.org/abs/0909.4061).
    """

    oversample: int = 10
    key: PRNGKeyArray | None = None
    target_rank: int | None = None

    def _eigh(self, operator: AbstractLinearOperator) -> tuple[Array, Array]:
        operator = linearise(operator)
        q = randomised_range_finder(
            operator,
            self._kept_rank(operator),
            self.oversample,
            self.key,
            type(self).__name__,
        )
        projected = jnp.matmul(
            q.conj().T, flat_matmat(operator, q), precision=lax.Precision.HIGHEST
        )
        w, v = jnp.linalg.eigh(projected)
        return w, jnp.matmul(q, v, precision=lax.Precision.HIGHEST)


RandomisedHEVD.__init__.__doc__ = """**Arguments**:

- `rcond`: the relative cutoff for the pseudoinverse: eigenvalues whose magnitude is at
    most `rcond` times the largest are treated as zero. Defaults to a small multiple
    (currently 2) of `eps * N`, where `eps` is machine epsilon and `(N, N)` is the shape
    of the operator. This is not small for large operators in single precision (about
    0.02 for `N = 100000`), so consider passing a smaller value for those. A negative
    value is replaced with machine epsilon.
- `oversample`: how many more random vectors to use than the declared rank of the
    operator (or a smaller `target_rank`). (The total is never more than the size of the
    operator.) These keep the rounding errors small, and make it possible to check the
    declared rank: an error is raised if the operator is found to have a larger rank
    than declared. This check only sees the sketch, so it can miss a wrong declaration,
    especially if `oversample` is only one or two. If `oversample` is zero then nothing
    is checked, so a wrong declaration may silently give a wrong solution. Even with a
    right one, the rounding errors can then be large for some keys. With a smaller
    `target_rank`, the declared rank is not checked, and these make the approximation
    more accurate.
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
