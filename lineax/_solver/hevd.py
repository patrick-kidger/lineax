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
from typing import Any, Literal, TypeAlias

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
from jaxtyping import Array, PRNGKeyArray, PyTree

from .._misc import resolve_rcond
from .._operator import (
    AbstractLinearOperator,
    in_dtype,
    is_hermitian,
    is_negative_semidefinite,
    is_positive_semidefinite,
    is_semidefinite,
    linearise,
    max_rank,
    rank_range,
)
from .._solution import RESULTS
from .base import AbstractDirectLinearSolver
from .misc import (
    flat_basis,
    full_column_rank_basis,
    pack_structures,
    PackedStructures,
    ravel_vector,
    unravel_solution,
)


# The static pair is the operator's rank range `(lo, hi)`, as certified in `init`.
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

    def init(self, operator: AbstractLinearOperator, options: dict[str, Any]):
        del options
        if not is_hermitian(operator):
            raise ValueError(
                f"`{type(self).__name__}` may only be used for linear solves with "
                "Hermitian matrices."
            )
        # `_eigh` returns eigenvalues in ascending (signed) order. A sketch may return
        # fewer than `m` of them.
        w, v = self._eigh(operator)
        lo, r = rank_range(operator)
        m = v.shape[0]
        if lo > 0 or r < w.shape[0]:
            # `compute` masks out `|w_i| <= rcond * max|w|`, so that is the cutoff that
            # any claim about the rank is checked against. (w is nonempty as 0 < lo or
            # r < w.shape[0].)
            rcond = resolve_rcond(self.rcond, m, m, w.dtype) * jnp.max(jnp.abs(w))
            if lo > 0:
                # The operator is declared to have rank at least `lo`, so at least `lo`
                # eigenvalues must survive the mask.
                w = eqx.error_if(
                    w,
                    jnp.sum(jnp.abs(w) > rcond) < lo,
                    f"lineax.{type(self).__name__}: the operator was declared (via a "
                    "`MinRankTag`/`RankTag`, or by composition rules) to have rank at "
                    f"least {lo}, but fewer than {lo} of its eigenvalues lie above "
                    "the rcond threshold in magnitude. Either the rank claim is "
                    "incorrect, or the operator is too ill-conditioned for its rank "
                    "to be resolved at this `rcond` (e.g. a composition of "
                    "individually well-conditioned factors). Remove/loosen the rank "
                    "tag, decrease `rcond`, or set `EQX_ON_ERROR=off` to skip this "
                    "check.",
                )
            if r < w.shape[0]:
                # The operator is declared to have rank at most `r`, so all but the `r`
                # largest-magnitude eigenvalues are mathematically zero, and `compute`
                # statically truncates to them to shrink its matmuls. The state itself
                # is not truncated, as that would discard the trailing eigenpairs
                # irrecoverably; if they are never used then JAX eliminates them as dead
                # code. So that the truncation is a static leading slice, reorder the
                # eigenpairs (once, here) by descending magnitude.
                if is_positive_semidefinite(operator):
                    # Eigenvalues are >= 0, so descending magnitude is just the reverse
                    # of eigh's ascending order (cheaper than a reordering gather).
                    w, v = w[::-1], v[:, ::-1]
                elif is_negative_semidefinite(operator):
                    # Eigenvalues are <= 0, so eigh's ascending order is already by
                    # descending magnitude.
                    pass
                elif is_semidefinite(operator):
                    # Definite, but the sign isn't known statically. The largest
                    # eigenvalues in absolute value are guaranteed to be at one of its
                    # two ends, so probing the sign is cheap.
                    is_nsd = jnp.abs(w[0]) > jnp.abs(w[-1])
                    w = jnp.where(is_nsd, w, w[::-1])
                    v = jnp.where(is_nsd, v, v[:, ::-1])
                else:
                    # Indefinite: the small-magnitude eigenvalues sit in the interior of
                    # the spectrum, so no reversal works. Reorder by descending
                    # magnitude (a gather, cheap compared to the decomposition).
                    order = jnp.argsort(jnp.abs(w))[::-1]
                    w, v = w[order], v[:, order]
                # `compute` masks out `|w_i| <= rcond * max|w|`, so dropping the
                # trailing eigenvalues is lossless iff they all sit below that floor.
                # Otherwise the `max_rank` claim is false (truncation would change the
                # solution), so error out. Checking the largest discarded magnitude also
                # catches a mistagged PSD/NSD operator whose true large eigenvalues sit
                # on the dropped side.
                w = eqx.error_if(
                    w,
                    jnp.max(jnp.abs(w[r:])) > rcond,
                    f"lineax.{type(self).__name__}: the operator was declared (via a "
                    "`MaxRankTag`/`RankTag`, or by composition rules) to have rank at "
                    f"most {r}, "
                    "but it has an eigenvalue above the rcond threshold beyond that "
                    "rank. Truncating to the declared rank would change the solution, "
                    "so the rank claim appears to be incorrect. Remove/loosen the rank "
                    "tag, increase `rcond` if you intend a low-rank approximation, or "
                    "set `EQX_ON_ERROR=off` to skip this check.",
                )
        # If the rank is known exactly (`lo == r`) then the `r` eigenvalues that
        # `compute` retains are all certified above the cutoff by the checks above, so
        # it need not mask them. (Note that this means an ill-conditioned operator
        # tagged as full rank raises an error, rather than being silently truncated as
        # an untagged one would be.)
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

    def basis(
        self,
        state: _HEVDState,
        options: dict[str, Any],
        space: Literal["row", "null"],
    ) -> AbstractLinearOperator:
        del options
        (w, v), ranks, packed_structures = state
        lo, hi = ranks.value
        n, k = v.shape
        if lo == n:
            return full_column_rank_basis(packed_structures, space)
        # As `SVD.basis`: the row space takes the first `hi` columns and the null space
        # everything from `lo` on, masking out those on the wrong side of the cutoff
        # when the rank is not exact. Leading slices are by descending magnitude only
        # when `init` has reordered the eigenpairs, which it does iff `hi < k`.
        # Otherwise every eigenvector is a candidate for the null space.
        if lo == hi:
            mask = None
        else:
            abs_w = jnp.abs(w)
            mask = abs_w > resolve_rcond(self.rcond, n, n, w.dtype) * jnp.max(abs_w)
        if space == "row":
            v = v[:, :hi]
            mask = None if mask is None else mask[:hi]
        elif space == "null":
            if k < n:
                raise ValueError(
                    f"lineax.{type(self).__name__}: the null space is not available "
                    "from a sketch, which only holds as many eigenvectors as it has "
                    "random probes; use `lineax.HEVD` instead."
                )
            if hi < k:
                v = v[:, lo:]
                mask = None if mask is None else mask[lo:]
            mask = None if mask is None else jnp.invert(mask)
        else:
            raise ValueError(f"`space` must be 'row' or 'null', got {space!r}.")
        return flat_basis(
            lambda c: jnp.matmul(v, c, precision=lax.Precision.HIGHEST),
            v.shape[1],
            v.dtype,
            packed_structures,
            mask,
        )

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


class RandomisedHEVD(AbstractHEVD):
    """Randomised eigenvalue decomposition solver for low-rank Hermitian linear systems.

    This applies the operator to a few more random vectors than its declared rank,
    projects the operator onto the space that the results span, and decomposes only this
    small projection. This takes two matrix-vector products for each random vector,
    instead of materialising the operator.

    If the rank of the operator is no larger than declared, then this returns the same
    pseudoinverse solution as [`lineax.HEVD`][], up to floating point error.

    The operator must be square and Hermitian (self-adjoint), but need not be definite.
    Its rank is declared with a [`lineax.MaxRankTag`][]; see also [`lineax.max_rank`][].
    If the operator is not declared to be low-rank then this covers the whole operator,
    and [`lineax.HEVD`][] is faster.

    This uses Algorithms 4.1 and 5.3 of
    [Halko, Martinsson and Tropp (2011)](https://arxiv.org/abs/0909.4061).
    """

    oversample: int = 10
    key: PRNGKeyArray | None = None

    def __check_init__(self):
        if self.oversample < 0:
            raise ValueError("`oversample` must be non-negative.")

    def _eigh(self, operator: AbstractLinearOperator) -> tuple[Array, Array]:
        dtype = in_dtype(operator)
        if any(x.dtype != dtype for x in jtu.tree_leaves(operator.in_structure())):
            # A real leaf would discard the imaginary part of a complex vector. And with
            # a float32 leaf next to a float64 one, rounding errors could exceed the
            # default `rcond`, which would give a wrong solution.
            raise ValueError(
                "`RandomisedHEVD` may only be used with operators for which every leaf "
                "of the input has the same dtype. Cast the leaves to a common dtype, "
                "or use `lineax.HEVD`."
            )
        n = operator.in_size()
        # Oversample: this makes the solution more accurate, and allows for checking the
        # declared rank in `init`.
        sketch_size = min(max_rank(operator) + self.oversample, n)
        # JAX libraries usually require an explicit key. A fixed default is fine here as
        # the solution does not depend on the key, up to floating point error: there are
        # never fewer probes than the declared rank, so whichever they are, they explore
        # the whole range of the operator (with probability one). Oversampling keeps the
        # floating point error small.
        key = jr.key(0) if self.key is None else self.key
        packed_structures = pack_structures(operator)
        operator = linearise(operator)

        def mv(x):
            x = unravel_solution(x, packed_structures)
            return ravel_vector(operator.mv(x), packed_structures)

        mm = jax.vmap(mv, in_axes=1, out_axes=1)
        probes = jr.normal(key, (n, sketch_size), dtype)
        q, _ = jnp.linalg.qr(mm(probes))
        projected = jnp.matmul(q.conj().T, mm(q), precision=lax.Precision.HIGHEST)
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
    operator. (The total is never more than the size of the operator.) These keep the
    rounding errors small, and make it possible to check the declared rank: an error is
    raised if the operator is found to have a larger rank than declared. This check only
    sees the sketch, so it can miss a wrong declaration, especially if `oversample` is
    only one or two. If `oversample` is zero then nothing is checked, so a wrong
    declaration may silently give a wrong solution. Even with a right one, the rounding
    errors can then be large for some keys.
- `key`: a PRNG key (e.g. from `jax.random.key`) used to generate the random vectors.
    Defaults to a fixed key, as the solution does not depend on it, up to floating point
    error.
"""
