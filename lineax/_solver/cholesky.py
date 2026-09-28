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

from typing import Any, Literal, TypeAlias

import jax.flatten_util as jfu
import jax.numpy as jnp
import jax.scipy as jsp
from jaxtyping import Array, ArrayLike, Bool, PyTree

from .._operator import (
    AbstractLinearOperator,
    is_negative_semidefinite,
    is_positive_semidefinite,
    is_semidefinite,
)
from .._solution import RESULTS
from .base import AbstractDirectLinearSolver
from .misc import full_column_rank_basis, pack_structures, PackedStructures


# `(factor, is_nsd, packed_structures)`. `is_nsd` is a Python bool when it is known
# statically. It is not wrapped as a scalar array, as a scalar constant is inlined into
# a jaxpr as a literal, so that under higher-order autodiff it would reach a transpose
# rule as a Python bool after all -- and not as the array it was bound as.
_CholeskyState: TypeAlias = tuple[Array, Bool[ArrayLike, ""], PackedStructures]


class Cholesky(AbstractDirectLinearSolver[_CholeskyState]):
    """Cholesky solver for linear systems. This is generally the preferred solver for
    positive or negative definite systems.

    Equivalent to `scipy.linalg.solve(..., assume_a="pos")`.

    The operator must be square, nonsingular, and either positive or negative definite.
    For Hermitian operators that are indefinite or singular (where Cholesky does not
    apply), use [`lineax.HEVD`][] instead.
    """

    def init(self, operator: AbstractLinearOperator, options: dict[str, Any]):
        del options
        is_psd = is_positive_semidefinite(operator)
        is_nsd = is_negative_semidefinite(operator)
        if not is_semidefinite(operator):
            raise ValueError(
                "`Cholesky(..., normal=False)` may only be used for positive "
                "or negative definite linear operators"
            )
        matrix = operator.as_matrix()
        m, n = matrix.shape
        if m != n:
            raise ValueError(
                "`Cholesky(..., normal=False)` may only be used for linear solves "
                "with square matrices"
            )
        if is_psd or is_nsd:
            is_nsd_flag = is_nsd
        else:
            diag = jnp.diagonal(matrix)
            probe_index = jnp.argmax(jnp.abs(diag))
            # Hermitian operators have a real-valued diagonal (up to floating point
            # error), but `diag` may still carry a complex dtype.
            is_nsd_flag = diag[probe_index].real < 0
        matrix = jnp.where(is_nsd_flag, -matrix, matrix)
        factor, lower = jsp.linalg.cho_factor(matrix)
        # Fix upper triangular for simplicity.
        assert lower is False
        return factor, is_nsd_flag, pack_structures(operator)

    def compute(
        self, state: _CholeskyState, vector: PyTree[Array], options: dict[str, Any]
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        factor, is_nsd, _ = state
        del options
        # Cholesky => PSD => symmetric => (in_structure == out_structure) =>
        # we don't need to use packed structures.
        vector, unflatten = jfu.ravel_pytree(vector)
        solution = jsp.linalg.cho_solve((factor, False), vector)
        solution = jnp.where(is_nsd, -solution, solution)
        solution = unflatten(solution)
        return solution, RESULTS.successful, {}

    def transpose(
        self, state: _CholeskyState, options: dict[str, Any]
    ) -> tuple[_CholeskyState, dict[str, Any]]:
        # Matrix is self-adjoint
        factor, is_nsd, packed_structures = state
        return (factor.conj(), is_nsd, packed_structures), options

    def conj(
        self, state: _CholeskyState, options: dict[str, Any]
    ) -> tuple[_CholeskyState, dict[str, Any]]:
        # Matrix is self-adjoint
        factor, is_nsd, packed_structures = state
        return (factor.conj(), is_nsd, packed_structures), options

    def slogdet(
        self, state: _CholeskyState, options: dict[str, Any]
    ) -> tuple[Array, Array]:
        del options
        factor, is_nsd, _ = state
        n = factor.shape[0]
        # `is_nsd` is a runtime value -- under `semidefinite_tag`, `init` probes the
        # diagonal -- so the sign is computed with `where`, not Python control flow.
        # det(A) = (-1)^n det(-A), so only an odd dimension flips the sign.
        if n % 2 == 1:
            sign = jnp.where(is_nsd, -1.0, 1.0)
        else:
            sign = jnp.ones(())
        # `sign` is always real (+/-1), but takes the operator's dtype so a complex
        # (Hermitian) operator yields a complex `sign`, matching `numpy.linalg.slogdet`.
        sign = sign.astype(factor.dtype)
        lad = 2.0 * jnp.sum(jnp.log(jnp.abs(jnp.diag(factor))))
        return sign, lad

    def basis(
        self,
        state: _CholeskyState,
        options: dict[str, Any],
        space: Literal["row", "null"],
    ) -> AbstractLinearOperator:
        del options
        # Nonsingular: the rows span the whole domain.
        _, _, packed_structures = state
        return full_column_rank_basis(packed_structures, space)

    def assume_full_rank(self):
        return True


Cholesky.__init__.__doc__ = """**Arguments:**

Nothing.
"""
