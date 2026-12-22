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
import jax.lax as lax
import jax.numpy as jnp
import jax.scipy as jsp
from jaxtyping import Array, ArrayLike, PRNGKeyArray, PyTree, Real

from .._misc import resolve_rcond
from .._operator import AbstractLinearOperator, linearise, max_rank, rank_range
from .._solution import RESULTS
from .base import AbstractDirectLinearSolver
from .misc import (
    flat_basis,
    flat_matmat,
    full_column_rank_basis,
    max_rank_message,
    min_rank_message,
    pack_structures,
    PackedStructures,
    ravel_vector,
    transpose_packed_structures,
    unravel_solution,
)
from .randomised import AbstractSketchingSolver, randomised_init_doc


# The static pair is the operator's rank range `(lo, hi)`, as certified in `init`.
# With a smaller `target_rank`, `hi` is that instead, and `lo` is 0 if it was larger.
# `compute` uses only the leading `hi` singular components, and when `lo == hi` every
# one of those is known to lie above the rcond cutoff, so it skips masking. The trailing
# components are kept, so that e.g. a null space remains recoverable (but not from a
# sketch, which has too few).
_SVDState: TypeAlias = tuple[
    tuple[Array, Array, Array], eqxi.Static[tuple[int, int]], PackedStructures
]


def _retained(state: _SVDState) -> tuple[Array, Array, Array]:
    (u, s, vt), ranks, _ = state
    _, hi = ranks.value
    return u[:, :hi], s[:hi], vt[:hi, :]


class AbstractSVD(AbstractDirectLinearSolver[_SVDState]):
    """Abstract base class for solvers that use the singular value decomposition of an
    operator. These differ only in how they compute it.
    """

    rcond: Real[ArrayLike, ""] | None = None

    @abc.abstractmethod
    def _svd(self, operator: AbstractLinearOperator) -> tuple[Array, Array, Array]:
        """Returns `u`, `s` and `vt`, with the singular values `s` in descending order,
        such that `operator` is (approximately) `u @ diag(s) @ vt`. There may be fewer
        singular values than the smaller dimension of the operator.
        """

    @abc.abstractmethod
    def _kept_rank(self, operator: AbstractLinearOperator) -> int:
        """Returns how many singular components `compute` uses: at most the declared
        upper bound on the rank of `operator`.
        """

    def init(self, operator: AbstractLinearOperator, options: dict[str, Any]):
        del options
        u, s, vt = self._svd(operator)
        lo, hi = rank_range(operator)
        # Less than `hi` with a smaller `target_rank`. That truncates on purpose, so
        # the upper bound is not checked, and a lower bound above it is checked only up
        # to it: if the operator has rank at least `lo > r`, then the `r` values that a
        # sketch keeps all lie above the cutoff (almost surely).
        r = self._kept_rank(operator)
        lo = min(lo, r)
        check_hi = r == hi and hi < s.shape[0]
        if lo > 0 or check_hi:
            # Check the declared bounds against the cutoff that `compute` masks at.
            # (`s` is nonempty, as `0 < lo <= size` or `hi < size`.)
            m, n = u.shape[0], vt.shape[1]
            rcond = resolve_rcond(self.rcond, n, m, s.dtype) * s[0]
            name = type(self).__name__
            # `s` is descending, so `s[lo - 1]` certifies the leading `lo`, and `s[hi]`
            # the trailing ones that `compute` truncates.
            if lo > 0:
                s = eqx.error_if(
                    s, s[lo - 1] <= rcond, min_rank_message(name, lo, "singular values")
                )
            if check_hi:
                s = eqx.error_if(
                    s, s[hi] > rcond, max_rank_message(name, hi, "singular value")
                )
        packed_structures = pack_structures(operator)
        return (u, s, vt), eqxi.Static((lo, r)), packed_structures

    def compute(
        self,
        state: _SVDState,
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        del options
        _, ranks, packed_structures = state
        u, s, vt = _retained(state)
        vector = ravel_vector(vector, packed_structures)
        lo, hi = ranks.value
        if lo == hi:
            # Every retained singular value was certified above the cutoff in `init`.
            rank = jnp.array(hi, dtype=int)
            s_inv = (jnp.array(1.0) / s).astype(u.dtype)
        else:
            m, _ = u.shape
            _, n = vt.shape
            rcond = resolve_rcond(self.rcond, n, m, s.dtype)
            rcond = jnp.array(rcond, dtype=s.dtype)
            if s.size > 0:
                rcond = rcond * s[0]
            # Not >=, or this fails with a matrix of all-zeros.
            mask = s > rcond
            rank = mask.sum()
            safe_s = jnp.where(mask, s, 1)
            s_inv = jnp.where(mask, jnp.array(1.0) / safe_s, 0).astype(u.dtype)
        uTb = jnp.matmul(u.conj().T, vector, precision=lax.Precision.HIGHEST)
        solution = jnp.matmul(vt.conj().T, s_inv * uTb, precision=lax.Precision.HIGHEST)
        solution = unravel_solution(solution, packed_structures)
        return solution, RESULTS.successful, {"rank": rank}

    def transpose(self, state: _SVDState, options: dict[str, Any]):
        del options
        (u, s, vt), ranks, packed_structures = state
        transposed_packed_structures = transpose_packed_structures(packed_structures)
        transpose_state = (vt.T, s, u.T), ranks, transposed_packed_structures
        transpose_options = {}
        return transpose_state, transpose_options

    def conj(self, state: _SVDState, options: dict[str, Any]):
        del options
        (u, s, vt), ranks, packed_structures = state
        conj_state = (u.conj(), s, vt.conj()), ranks, packed_structures
        conj_options = {}
        return conj_state, conj_options

    def slogdet(self, state: _SVDState, options: dict[str, Any]) -> tuple[Array, Array]:
        del options
        u, s, vt = _retained(state)
        m, _ = u.shape
        _, n = vt.shape
        rcond = resolve_rcond(self.rcond, n, m, s.dtype)
        rcond_arr = jnp.array(rcond, dtype=s.dtype)
        if s.size > 0:
            threshold = rcond_arr * s[0]
        else:
            threshold = rcond_arr
        mask = s > threshold
        # Log-pseudodeterminant: sum of logs of non-zero singular values only.
        # Zero singular values (below threshold) contribute 0 via log(1) = 0.
        # For full-rank operators this equals the true logabsdet.
        safe_s = jnp.where(mask, s, 1.0)
        lad = jnp.sum(jnp.log(safe_s))
        # Sign is not recoverable from SVD alone:
        #   full-rank square: needs sign(det(U)) * sign(det(V^T)), O(n^3) extra work
        #   full-rank rectangular: future work via QR Householder vectors
        #   rank-deficient: needs an eigensolver for pseudodeterminant sign
        # In the operator's dtype (not the singular values', which are always real), as
        # for every other solver: the `slogdet` JVP combines `sign` with the complex
        # trace for complex operators.
        sign = jnp.full((), jnp.nan, dtype=u.dtype)
        return sign, lad

    def basis(
        self,
        state: _SVDState,
        options: dict[str, Any],
        space: Literal["row", "null"],
    ) -> AbstractLinearOperator:
        del options
        (u, s, vt), ranks, packed_structures = state
        lo, hi = ranks.value
        m, _ = u.shape
        k_max, n = vt.shape
        if lo == n:
            # Independent columns: the rows span the whole domain.
            return full_column_rank_basis(packed_structures, space)
        # The singular values are descending, so the row space is spanned by the
        # leading right singular vectors and the null space by the trailing ones. Where
        # the split falls is only known to lie in `[lo, hi]`. Taking too many columns
        # is recoverable, by masking out those on the wrong side of the rcond cutoff
        # (the same cutoff as `compute`); taking too few is not. So the row space
        # takes the first `hi` columns, and the null space everything from `lo` on.
        # When `lo == hi` the split is exact, and `init` has certified it.
        v = vt.conj().T
        if lo == hi:
            mask = None
        else:
            mask = s > resolve_rcond(self.rcond, n, m, s.dtype) * s[0]
        if space == "row":
            v = v[:, :hi]
            mask = None if mask is None else mask[:hi]
        elif space == "null":
            if k_max < n and not isinstance(self, SVD):
                raise ValueError(
                    f"lineax.{type(self).__name__}: the null space is not available "
                    "from a sketch, which only holds as many right singular vectors "
                    "as it has random probes; use `lineax.SVD` instead."
                )
            if k_max < n:
                raise ValueError(
                    "lineax.SVD: the null space of a wide operator is not available "
                    "from its economy SVD, which only holds as many right singular "
                    "vectors as the operator has rows; a full SVD "
                    "(`full_matrices=True`) is not yet supported. (This is also the "
                    "solver that `AutoLinearSolver(well_posed=False)` selects for a "
                    "non-Hermitian operator.) Use `lineax.QR` if the operator has "
                    "independent rows, or else `lineax.HEVD` on `A.H @ A`, whose null "
                    "space is the same."
                )
            v = v[:, lo:]
            mask = None if mask is None else jnp.invert(mask[lo:])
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


class SVD(AbstractSVD):
    """SVD solver for linear systems.

    This solver can handle any operator, even nonsquare or singular ones. In these
    cases it will return the pseudoinverse solution to the linear system.

    Equivalent to `scipy.linalg.lstsq`.

    If the operator is Hermitian (e.g. real-symmetric, or positive/negative
    semidefinite) then [`lineax.HEVD`][] is usually faster, as a Hermitian
    eigendecomposition is cheaper than a general SVD.

    If the operator is large and known to be low-rank then [`lineax.RandomisedSVD`][]
    is usually faster, and uses only matrix-vector products.
    """

    def _svd(self, operator: AbstractLinearOperator) -> tuple[Array, Array, Array]:
        return jsp.linalg.svd(operator.as_matrix(), full_matrices=False)

    def _kept_rank(self, operator: AbstractLinearOperator) -> int:
        return max_rank(operator)


SVD.__init__.__doc__ = """**Arguments**:

- `rcond`: the relative cutoff for the pseudoinverse: singular values that are at most
    `rcond` times the largest are treated as zero. Defaults to a small multiple
    (currently 2) of `eps * max(N, M)`, where `eps` is machine epsilon and `(N, M)` is
    the shape of the operator. (I.e. `N` is the output size and `M` is the input size.)
    This is not small for large operators in single precision (about 0.02 for
    `N = 100000`), so consider passing a smaller value for those. A negative value is
    replaced with machine epsilon.
"""


class RandomisedSVD(AbstractSketchingSolver[_SVDState], AbstractSVD):
    """Randomised SVD solver for low-rank linear systems.

    This sketches the operator (see [`lineax.AbstractSketchingSolver`][]), and computes
    the singular value decomposition of its projection. For each random vector, this
    takes one matrix-vector product with the operator and one with its adjoint.

    This solver can handle low-rank operators of any shape. If the operator is
    Hermitian then [`lineax.RandomisedHEVD`][] is usually faster.

    As a rule of thumb, this is faster than [`lineax.SVD`][] if the declared rank (or a
    smaller `target_rank`) plus `oversample` is less than about half of `min(N, M)`,
    where `(N, M)` is the shape of the operator. For a large operator whose
    matrix-vector products are cheap, or a large [`lineax.MatrixLinearOperator`][], it
    can be faster up to about three quarters of `min(N, M)`. If the operator is not
    declared to be low-rank, and there is no smaller `target_rank`, then this covers the
    whole operator, and [`lineax.SVD`][] is usually faster.

    This uses Algorithm 5.1 of
    [Halko, Martinsson and Tropp (2011)](https://arxiv.org/abs/0909.4061).
    """

    oversample: int = 10
    key: PRNGKeyArray | None = None
    target_rank: int | None = None

    def _svd(self, operator: AbstractLinearOperator) -> tuple[Array, Array, Array]:
        operator = linearise(operator)
        q, _ = jnp.linalg.qr(flat_matmat(operator, self._test_matrix(operator)))
        try:
            adjoint_q = flat_matmat(operator.H, q)
        except Exception as e:
            e.add_note(
                "lineax.RandomisedSVD: this was raised while computing matrix-vector "
                "products with the adjoint of the operator, which this solver "
                "requires. For an operator given by a function, "
                '`JacobianLinearOperator(..., jac="bwd")` may work. Otherwise, use a '
                "solver that does not require the adjoint, such as `lineax.SVD`."
            )
            raise
        # Not `svd(adjoint_q.conj().T)` as this can fail on the CPU if the operator uses
        # an FFT (https://github.com/jax-ml/jax/issues/42548)
        v, s, uh = jsp.linalg.svd(adjoint_q, full_matrices=False)
        u = jnp.matmul(q, uh.conj().T, precision=lax.Precision.HIGHEST)
        return u, s, v.conj().T


RandomisedSVD.__init__.__doc__ = randomised_init_doc.format(
    values="singular values that are",
    size="max(N, M)",
    shape="(N, M)",
)
