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
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, ArrayLike, PRNGKeyArray, PyTree, Real

from .._misc import resolve_rcond
from .._norm import quad_form, tree_dot, tree_dot_columns, two_norm
from .._operator import (
    AbstractLinearOperator,
    is_hermitian,
    is_negative_semidefinite,
    is_positive_semidefinite,
    is_semidefinite,
    linearise,
    matmat,
    max_rank,
    rank_range,
)
from .._solution import RESULTS
from .base import AbstractDirectLinearSolver
from .misc import (
    above_cutoff,
    check_real_or_complex,
    max_rank_message,
    min_rank_message,
    pack_structures,
    PackedStructures,
    ravel_columns,
    ravel_vector,
    unravel_solution,
)
from .randomised import AbstractSketchingSolver, orth, randomised_init_doc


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

    rcond: Real[ArrayLike, ""] | None = None

    @abc.abstractmethod
    def _eigh(self, operator: AbstractLinearOperator) -> tuple[Array, Array]:
        """Returns eigenvalues `w`, in ascending (signed) order, and eigenvectors `v`,
        such that `operator` is (approximately) `v @ diag(w) @ v^H`. There may be fewer
        of them than the size of the operator.
        """

    @abc.abstractmethod
    def _kept_rank(self, operator: AbstractLinearOperator) -> int:
        """Returns how many eigenpairs `compute` uses: at most the declared upper bound
        on the rank of `operator`.
        """

    def init(self, operator: AbstractLinearOperator, options: dict[str, Any]):
        check_real_or_complex(self, operator)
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
        # the upper bound is not checked, and a lower bound above it is checked only up
        # to it: if the operator has rank at least `lo > r`, then the `r` values that a
        # sketch keeps all lie above the cutoff (almost surely).
        r = self._kept_rank(operator)
        lo = min(lo, r)
        m = v.shape[0]
        if lo > 0 or r < w.shape[0]:
            # Check the declared bounds against the cutoff that `compute` masks at.
            # (`w` is nonempty, as `0 < lo` or `r < w.shape[0]`.)
            rcond = resolve_rcond(self.rcond, m, m, w.dtype) * jnp.max(jnp.abs(w))
            name = type(self).__name__
            if lo > 0:
                w = eqx.error_if(
                    w,
                    jnp.sum(jnp.abs(w) <= rcond) > w.shape[0] - lo,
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
                        max_rank_message(name, r, "eigenvalues"),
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
            mask = above_cutoff(abs_w, rcond)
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
        mask = above_cutoff(abs_w, threshold)
        safe_w = jnp.where(mask, w, 1.0)
        # Eigenvalues are real, so `sign` is +/-1; take the eigenvectors' dtype so a
        # complex (Hermitian) operator yields a complex `sign`, matching
        # `numpy.linalg.slogdet` (and the complex `sign` returned by the other solvers).
        sign = jnp.prod(jnp.sign(safe_w)).astype(v.dtype)
        lad = jnp.sum(jnp.where(mask, jnp.log(abs_w), 0.0))
        return sign, lad

    def slogdet_jvp(self, operator, t_operator, state, options):
        del operator, t_operator, state, options
        return None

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

    def _kept_rank(self, operator: AbstractLinearOperator) -> int:
        return max_rank(operator)


HEVD.__init__.__doc__ = """**Arguments**:

- `rcond`: the relative cutoff for the pseudoinverse: eigenvalues whose magnitude is at
    most `rcond` times the largest are treated as zero. Defaults to a small multiple
    (currently 2) of `eps * N`, where `eps` is machine epsilon and `(N, N)` is the shape
    of the operator. This is not small for large operators in single precision (about
    0.02 for `N = 100000`), so consider passing a smaller value for those. A negative
    value is replaced with machine epsilon.
"""


class RandomisedHEVD(AbstractSketchingSolver[_HEVDState], AbstractHEVD):
    """Randomised eigendecomposition solver for low-rank Hermitian linear systems.

    This sketches the operator (see [`lineax.AbstractSketchingSolver`][]), and computes
    the eigendecomposition of its projection. For each random vector, this takes two
    matrix-vector products with the operator, and two more per power iteration.

    The operator must be square and Hermitian (self-adjoint), but need not be definite.
    For any other low-rank operator, use [`lineax.RandomisedSVD`][]. If the operator is
    also semidefinite, [`lineax.NystromHEVD`][] takes one product per random vector
    instead of two, but is less accurate.

    As a rule of thumb, this is faster than [`lineax.HEVD`][] if the declared rank (or a
    smaller `target_rank`) plus `oversample` is less than about half of `N`, where
    `(N, N)` is the shape of the operator. For a large operator whose matrix-vector
    products are cheap, or a large [`lineax.MatrixLinearOperator`][], it can be faster
    up to about three quarters of `N`. If the operator is not declared to be low-rank,
    and there is no smaller `target_rank`, then this covers the whole operator, and
    [`lineax.HEVD`][] is usually faster.

    This uses Algorithm 5.3 of
    [Halko, Martinsson and Tropp (2011)](https://arxiv.org/abs/0909.4061).
    """

    target_rank: int | None = None
    oversample: int | None = None
    power_iterations: int = 0
    key: PRNGKeyArray | None = None
    probes: PyTree[Array] | None = None

    def _eigh(self, operator: AbstractLinearOperator) -> tuple[Array, Array]:
        operator = linearise(operator)
        q = orth(matmat(operator, self._test_matrix(operator)))
        w, v = jnp.linalg.eigh(quad_form(operator, q))
        return w, jnp.matmul(ravel_columns(q), v, precision=lax.Precision.HIGHEST)


RandomisedHEVD.__init__.__doc__ = randomised_init_doc.format(
    values="eigenvalues whose magnitude is",
    size="N",
    shape="(N, N)",
    power_cost="two more matrix-vector products with the operator",
    min_size="`N`",
)


class NystromHEVD(AbstractSketchingSolver[_HEVDState], AbstractHEVD):
    """Randomised Nyström eigendecomposition solver for low-rank semidefinite linear
    systems.

    This sketches the operator (see [`lineax.AbstractSketchingSolver`][]), and computes
    the eigendecomposition of its Nyström approximation. For each random vector, this
    takes one matrix-vector product with the operator, against two for
    [`lineax.RandomisedHEVD`][], and two more per power iteration.

    The operator must be positive or negative semidefinite. For any other low-rank
    Hermitian operator, use [`lineax.RandomisedHEVD`][]. An error is raised if the
    sketch shows that the operator does not have the sign that its tags declare.

    This is less accurate than [`lineax.RandomisedHEVD`][]: for numerical stability, it
    sketches the operator plus a small multiple of the identity, about `eps` times the
    Frobenius norm of the sketch. Subtracting that again leaves an error in each
    eigenvalue of a multiple of this shift, which is larger for a larger operator, and
    smaller with more random vectors. Relative to the smallest eigenvalue that it keeps
    (in magnitude), this can be large, especially in single precision.

    This uses Algorithm 2.1 of
    [Frangella, Tropp and Udell (2023)](https://arxiv.org/abs/2110.02820), but
    factorises the small matrix at its core with an eigendecomposition, as
    [Bucci, Nakatsukasa and Park (2025)](https://arxiv.org/abs/2511.15583) suggest
    for when its Cholesky factorisation fails. That can happen if there are more random
    vectors than the rank of the operator.
    """

    target_rank: int | None = None
    oversample: int | None = None
    power_iterations: int = 0
    key: PRNGKeyArray | None = None
    probes: PyTree[Array] | None = None

    def _eigh(self, operator: AbstractLinearOperator) -> tuple[Array, Array]:
        # Only called from `init`, which checks that the operator is Hermitian.
        if not is_semidefinite(operator):
            raise ValueError(
                "`NystromHEVD` may only be used for linear solves with positive or "
                "negative semidefinite operators. For other Hermitian operators, use "
                "`lineax.RandomisedHEVD`."
            )
        operator = linearise(operator)
        omega = self._test_matrix(operator)
        if self.power_iterations == 0:
            # Subspace iteration already returns orthonormal vectors.
            omega = orth(omega)
        y = matmat(operator, omega)
        num_vectors = jtu.tree_leaves(y)[0].shape[-1]
        if is_positive_semidefinite(operator) or num_vectors == 0:
            is_nsd = False
        elif is_negative_semidefinite(operator):
            is_nsd = True
        else:
            # Every diagonal entry of `omega^H A omega` has the sign of `A`, or is
            # zero, so take the sign of the largest one.
            diagonal = jax.vmap(tree_dot, in_axes=-1)(omega, y).real
            is_nsd = diagonal[jnp.argmax(jnp.abs(diagonal))] < 0
        # Sketch `-A` instead of a negative semidefinite `A`.
        y = jtu.tree_map(lambda x: jnp.where(is_nsd, -x, x), y)
        # Sketch `A + nu I` instead, and subtract `nu` again at the end.
        norm = two_norm(y)
        # `eps(norm(Y, 'fro'))` in the paper. A zero sketch still needs a shift.
        nu = jnp.where(norm > 0, jnp.spacing(norm), 1)
        y_nu = jtu.tree_map(lambda x, z: x + nu.astype(x.dtype) * z, y, omega)
        core = tree_dot_columns(omega, y_nu)
        lam, v = jnp.linalg.eigh(core)
        # As `omega` is orthonormal and the operator (now) positive semidefinite, every
        # eigenvalue of the exact `core` is at least `nu`. So any below it come from
        # errors, from rounding or in the matrix-vector products, and show how large
        # these are. Eigenvalues no further above `nu` than the smallest is below it
        # can't be told apart from such errors either, and dividing by them would
        # magnify the errors, so they are dropped too. (The `rcond` cutoff is left to
        # `compute`, for the eigenvalues of the approximation: those of `core` aren't
        # in the same ratios.)
        floor = nu
        if num_vectors > 0:
            # An eigenvalue far below zero is no rounding error, though: then the
            # operator does not have the sign that its tags declare, or its
            # matrix-vector products have large errors.
            n = operator.in_size()
            rcond = jnp.maximum(
                jnp.array(resolve_rcond(self.rcond, n, n, lam.dtype), dtype=lam.dtype),
                # At least `10 eps`: rounding errors alone take the smallest eigenvalue
                # up to about `2.5 eps` times the largest below zero (for small singular
                # operators), and a zero or negative `rcond` would take that for a
                # wrong sign.
                10 * jnp.finfo(lam.dtype).eps,
            )
            lam = eqx.error_if(
                lam,
                jnp.min(lam) < -rcond * jnp.max(jnp.abs(lam)),
                "lineax.NystromHEVD: the operator was declared (by its tags) to be "
                "positive or negative semidefinite, but its sketch has an eigenvalue "
                "of the wrong sign above the rcond threshold in magnitude. Either the "
                "tags are incorrect (for a Hermitian operator that is not "
                "semidefinite, use `lineax.RandomisedHEVD`), or the matrix-vector "
                "products have larger errors than this `rcond` allows, so increase "
                "it. Or set `EQX_ON_ERROR=off` to skip this check.",
            )
            floor = nu + jnp.maximum(nu - jnp.min(lam), 0)
        keep = lam > floor
        inv_sqrt = jnp.where(keep, 1 / jnp.sqrt(jnp.where(keep, lam, 1)), 0)
        # Then `B B^H = Y_nu core^+ Y_nu^H`, where `core^+` inverts the kept
        # eigenvalues and drops the others.
        b = jnp.matmul(
            ravel_columns(y_nu),
            v * inv_sqrt.astype(v.dtype)[None, :],
            precision=lax.Precision.HIGHEST,
        )
        u, s, _ = jnp.linalg.svd(b, full_matrices=False)
        # Descending, so reverse for ascending order. For a negative semidefinite
        # operator, the eigenvalues are the negatives, which are already ascending.
        w = jnp.maximum(s**2 - nu, 0)
        # Without this, the rounding errors of a zero sketch would be its eigenvalues,
        # and they could lie above the relative cutoff of `rcond`.
        w = jnp.where(norm > 0, w, 0)
        w = jnp.where(is_nsd, -w, w[::-1])
        u = jnp.where(is_nsd, u, u[:, ::-1])
        return w, u


NystromHEVD.__init__.__doc__ = randomised_init_doc.format(
    values="eigenvalues whose magnitude is",
    size="N",
    shape="(N, N)",
    power_cost="two more matrix-vector products with the operator",
    min_size="`N`",
)
