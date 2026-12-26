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
import math
from typing import Any, Literal, TypeAlias

import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jaxtyping import Array, ArrayLike, PyTree, Real

from .._misc import cyclic_reverse, resolve_rcond, unit_phase
from .._operator import AbstractLinearOperator, first_column, is_circulant, rank_range
from .._solution import RESULTS
from .base import AbstractDirectLinearSolver
from .misc import (
    check_rank_compat,
    flat_basis,
    min_rank_message,
    pack_structures,
    PackedStructures,
    ravel_vector,
    transpose_packed_structures,
    unravel_solution,
)


# `(eigenvalues, is_complex, full_rank)`. `full_rank` records that the operator is
# certified full rank, so that `compute` need not mask out (near-)zero eigenvalues.
_CirculantState: TypeAlias = tuple[
    tuple[Array, eqxi.Static[bool], eqxi.Static[bool]], PackedStructures
]


def _multiplicity(num_stored: int, n: int) -> Array:
    """The number of eigenvalues of an `n x n` real circulant operator that each of the
    `num_stored` entries of its `rfft` spectrum stands for.

    `rfft` stores the non-redundant half of a conjugate-symmetric spectrum. The DC term
    (index 0) and, when `n` is even, the Nyquist term (index `n // 2`) are real and
    unpaired; every other stored eigenvalue pairs with its conjugate.
    """
    mult = jnp.full((num_stored,), 2.0).at[0].set(1.0)
    if n % 2 == 0:
        mult = mult.at[num_stored - 1].set(1.0)
    return mult


class Circulant(AbstractDirectLinearSolver[_CirculantState]):
    """Circulant solver for linear systems.

    Requires that the operator be circulant. Then $Ax = b$ is solved by dividing by the
    eigenvalues of $A$, which are the FFT of its first column.

    This solver can handle singular operators (i.e. zero eigenvalues).
    """

    well_posed: bool = False
    rcond: Real[ArrayLike, ""] | None = None

    def init(
        self, operator: AbstractLinearOperator, options: dict[str, Any]
    ) -> _CirculantState:
        check_rank_compat(self, operator)
        del options
        if operator.in_size() != operator.out_size():
            raise ValueError(
                "`Circulant` may only be used for linear solves with square matrices"
            )
        if not is_circulant(operator):
            raise ValueError(
                "`Circulant` may only be used for linear solves with circulant matrices"
            )
        column = first_column(operator)
        is_complex = jnp.iscomplexobj(column)
        n = operator.in_size()
        if n == 0:
            # `jnp.fft` rejects empty arrays.
            eig_dtype = (
                column.dtype
                if is_complex
                else (jnp.complex128 if column.dtype == jnp.float64 else jnp.complex64)
            )
            eigenvalues = column.astype(eig_dtype)
        elif is_complex:
            eigenvalues = jnp.fft.fft(column)
        else:
            eigenvalues = jnp.fft.rfft(column)
        lo, _ = rank_range(operator)
        if not self.well_posed and lo > 0:
            # `compute` masks out eigenvalues `|λ_i| <= rcond * max|λ|`, so an operator
            # declared to have rank at least `lo` must have at least `lo` eigenvalues
            # surviving that mask (counting the conjugate pairs that `rfft` stores
            # once).
            rcond = resolve_rcond(self.rcond, n, n, eigenvalues.dtype)
            abs_eig = jnp.abs(eigenvalues)
            survives = abs_eig > rcond * jnp.max(abs_eig)
            if is_complex:
                rank = jnp.sum(survives)
            else:
                rank = jnp.sum(jnp.where(survives, _multiplicity(len(abs_eig), n), 0))
            eigenvalues = eqx.error_if(
                eigenvalues,
                rank < lo,
                min_rank_message("Circulant", lo, "eigenvalues"),
            )
        # If the operator is known to be full rank, every eigenvalue is certified above
        # the cutoff by the check above. (Note that this means an ill-conditioned
        # operator tagged as full rank raises an error, rather than being silently
        # masked as an untagged one would be.)
        full_rank = eqxi.Static(lo == n)
        return (eigenvalues, eqxi.Static(is_complex), full_rank), pack_structures(
            operator
        )

    def compute(
        self,
        state: _CirculantState,
        vector: PyTree[Array],
        options: dict[str, Any],
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        (eigenvalues, is_complex, full_rank), packed_structures = state
        del state, options
        vector = ravel_vector(vector, packed_structures)
        if is_complex.value:
            fft_fn = jnp.fft.fft
            ifft_fn = jnp.fft.ifft
        else:
            fft_fn = jnp.fft.rfft
            ifft_fn = ft.partial(jnp.fft.irfft, n=len(vector))
        vector_fft = fft_fn(vector)

        if not (self.well_posed or full_rank.value):
            size = len(vector)
            rcond = resolve_rcond(self.rcond, size, size, eigenvalues.dtype)
            abs_eig = jnp.abs(eigenvalues)
            eigenvalues = jnp.where(
                abs_eig > rcond * jnp.max(abs_eig), eigenvalues, jnp.inf
            )  # pyright: ignore

        solution = ifft_fn(vector_fft / eigenvalues)
        solution = unravel_solution(solution, packed_structures)
        return solution, RESULTS.successful, {}

    def transpose(self, state: _CirculantState, options: dict[str, Any]):
        del options
        (eigenvalues, is_complex, full_rank), packed_structures = state
        transposed_packed_structures = transpose_packed_structures(packed_structures)
        # Transposing reverses the column, `c[(-k) % n]`, and reversal negates the
        # frequency index: `λ_k -> λ_{-k}`. `rfft` keeps only half the spectrum, on
        # which that reindexing acts as conjugation.
        if is_complex.value:
            transpose_freq = cyclic_reverse(eigenvalues)
        else:
            transpose_freq = jnp.conjugate(eigenvalues)
        transpose_state = (
            (transpose_freq, is_complex, full_rank),
            transposed_packed_structures,
        )
        transpose_options = {}
        return transpose_state, transpose_options

    def conj(self, state: _CirculantState, options: dict[str, Any]):
        del options
        (eigenvalues, is_complex, full_rank), packed_structures = state
        # Conjugating the column conjugates the eigenvalues and, as in `transpose`,
        # negates the frequency index. A real column is its own conjugate.
        if is_complex.value:
            conj_eig = cyclic_reverse(jnp.conjugate(eigenvalues))
            conj_state = ((conj_eig, is_complex, full_rank), packed_structures)
        else:
            conj_state = state
        conj_options = {}
        return conj_state, conj_options

    def slogdet(
        self, state: _CirculantState, options: dict[str, Any]
    ) -> tuple[Array, Array]:
        del options
        (eigenvalues, is_complex, full_rank), packed_structures = state
        # A circulant matrix is diagonalised by the DFT, so its determinant is the
        # product of its eigenvalues (the FFT of the first column).
        leaves, treedef = packed_structures.value
        out_structure, _ = jtu.tree_unflatten(treedef, leaves)
        n = sum(math.prod(x.shape) for x in jtu.tree_leaves(out_structure))
        abs_eig = jnp.abs(eigenvalues)
        # Certified nonsingular, either by the solver or by a full-rank tag: no masking,
        # and an exactly-zero eigenvalue gives a zero sign.
        exact = self.assume_full_rank() or full_rank.value
        if exact:
            mask = jnp.ones(abs_eig.shape, dtype=bool)
        else:
            # Match `compute`: drop (near-)zero eigenvalues to return the
            # pseudodeterminant. Magnitudes are conjugate-symmetric, so each pair is
            # masked together and the completion below stays consistent.
            rcond = resolve_rcond(self.rcond, n, n, eigenvalues.dtype)
            threshold = jnp.array(rcond, dtype=abs_eig.dtype) * jnp.max(abs_eig)
            mask = abs_eig > threshold
        log_abs = jnp.where(mask, jnp.log(jnp.where(mask, abs_eig, 1.0)), 0.0)
        if is_complex.value:
            # `fft` stores all `n` eigenvalues, each with multiplicity one.
            if exact:
                sign = jnp.prod(unit_phase(eigenvalues))
            else:
                safe_abs = jnp.where(mask, abs_eig, 1.0).astype(eigenvalues.dtype)
                sign = jnp.prod(jnp.where(mask, eigenvalues / safe_abs, 1.0))
            lad = jnp.sum(log_abs)
        else:
            # Each paired eigenvalue contributes `|lambda|**2` (real, positive) to the
            # determinant (see `_multiplicity`), so paired terms count double in `lad`
            # and never affect sign unless an interior eigenvalue is zero (and
            # unmasked).
            m = eigenvalues.shape[0]
            lad = jnp.sum(_multiplicity(m, n) * log_abs)
            real_sign = jnp.sign(eigenvalues.real)
            sign = jnp.where(mask[0], real_sign[0], 1.0)
            if n % 2 == 0:
                sign = sign * jnp.where(mask[m - 1], real_sign[m - 1], 1.0)
            if exact:
                sign = jnp.where(jnp.any(abs_eig == 0), jnp.zeros_like(sign), sign)
        return sign, lad

    def slogdet_jvp(self, operator, t_operator, state, options):
        # This takes an FFT of the first column and its tangent, and no solves.
        del state
        return eqx.filter_jvp(
            lambda op: self.slogdet(self.init(op, options), options),
            (operator,),
            (t_operator,),
        )

    def basis(
        self,
        state: _CirculantState,
        options: dict[str, Any],
        space: Literal["row", "null"],
    ) -> AbstractLinearOperator | None:
        del options
        (eigenvalues, is_complex, full_rank), packed_structures = state
        if self.well_posed or full_rank.value:
            return None  # Never needed: the columns are independent.
        # The subspaces are spanned by the Fourier modes whose eigenvalues lie on the
        # right side of the same cutoff as `compute`.
        leaves, treedef = packed_structures.value
        _, in_structure = jtu.tree_unflatten(treedef, leaves)
        n = sum(math.prod(x.shape) for x in jtu.tree_leaves(in_structure))
        rcond = resolve_rcond(self.rcond, n, n, eigenvalues.dtype)
        abs_eig = jnp.abs(eigenvalues)
        mask = abs_eig > rcond * jnp.max(abs_eig)
        if space == "null":
            mask = jnp.invert(mask)
        if is_complex.value:
            dtype = eigenvalues.dtype

            def modes(c):
                return jnp.fft.ifft(c, norm="ortho")

        else:
            # For a real basis, use the Hartley modes `cos(2πjk/n) + sin(2πjk/n)`. Modes
            # `k` and `n - k` span the same plane as the corresponding conjugate pair of
            # Fourier modes, whose eigenvalues have equal magnitude, and so are masked
            # together. `rfft` only stores the first of each pair.
            dtype = jnp.finfo(eigenvalues.dtype).dtype
            k = np.arange(n)
            mask = mask[np.minimum(k, n - k)]

            def modes(c):
                c_hat = jnp.fft.fft(c, norm="ortho")
                return c_hat.real - c_hat.imag

        return flat_basis(modes, n, dtype, packed_structures, mask)

    def assume_full_rank(self):
        return self.well_posed


Circulant.__init__.__doc__ = """**Arguments**:

- `well_posed`: if `False`, then singular operators are accepted, and the pseudoinverse
    solution is returned. If `True` then passing a singular operator will cause an error
    to be raised instead.
- `rcond`: the relative cutoff for the pseudoinverse: eigenvalues whose magnitude is at
    most `rcond` times the largest are treated as zero. Defaults to a small multiple
    (currently 2) of `eps * N`, where `eps` is machine epsilon and `N` is the input (or
    output) size of the operator. This is not small for large operators in single
    precision (about 0.02 for `N = 100000`), so consider passing a smaller value for
    those. A negative value is replaced with machine epsilon. Only used if
    `well_posed=False`.
"""
