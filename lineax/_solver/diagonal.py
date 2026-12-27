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

from typing import Any, TypeAlias

import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, ArrayLike, PyTree, Real

from .._misc import resolve_rcond, unit_phase
from .._operator import (
    AbstractLinearOperator,
    diagonal,
    has_unit_diagonal,
    is_diagonal,
    rank_range,
)
from .._solution import RESULTS
from .base import AbstractDirectLinearSolver
from .misc import (
    check_rank_compat,
    check_rank_count,
    pack_structures,
    PackedStructures,
    ravel_vector,
    transpose_packed_structures,
    unravel_solution,
)


# The static pair is the operator's rank range `(lo, hi)`, as certified in `init` unless
# the solver is `well_posed`. If it is full rank then `compute` need not mask out
# (near-)zero diagonal entries. Unlike for `SVD` and `HEVD`, knowing any other rank
# exactly does not avoid this, as the entries are not sorted.
_DiagonalState: TypeAlias = tuple[
    Array | None, eqxi.Static[tuple[int, int]], PackedStructures
]


class Diagonal(AbstractDirectLinearSolver[_DiagonalState]):
    """Diagonal solver for linear systems.

    Requires that the operator be diagonal. Then $Ax = b$, with $A = diag[a]$, is
    solved simply by doing an elementwise division $x = b / a$.

    This solver can handle singular operators (i.e. diagonal entries with value 0).
    """

    well_posed: bool = False
    rcond: Real[ArrayLike, ""] | None = None

    def init(
        self, operator: AbstractLinearOperator, options: dict[str, Any]
    ) -> _DiagonalState:
        check_rank_compat(self, operator)
        del options
        if operator.in_size() != operator.out_size():
            raise ValueError(
                "`Diagonal` may only be used for linear solves with square matrices"
            )
        if not is_diagonal(operator):
            raise ValueError(
                "`Diagonal` may only be used for linear solves with diagonal matrices"
            )
        packed_structures = pack_structures(operator)
        ranks = lo, hi = rank_range(operator)
        if has_unit_diagonal(operator):
            return None, eqxi.Static(ranks), packed_structures
        diag = diagonal(operator)
        (size,) = diag.shape
        if not self.well_posed and (lo > 0 or hi < size):
            # `compute` masks out entries `|d_i| <= rcond * max|d|`, so an operator
            # declared to have rank between `lo` and `hi` must have that many entries
            # surviving that mask.
            rcond = resolve_rcond(self.rcond, size, size, diag.dtype)
            abs_diag = jnp.abs(diag)
            count = jnp.sum(abs_diag > rcond * jnp.max(abs_diag))
            diag = check_rank_count(
                diag,
                count,
                ranks,
                size,
                "Diagonal",
                "diagonal entry",
                "diagonal entries",
            )
        # If the operator is known to be full rank, every entry is certified above the
        # cutoff by the check above. (Note that this means an ill-conditioned operator
        # tagged as full rank raises an error, rather than being silently masked as an
        # untagged one would be.)
        return diag, eqxi.Static(ranks), packed_structures

    def compute(
        self, state: _DiagonalState, vector: PyTree[Array], options: dict[str, Any]
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        diag, ranks, packed_structures = state
        del state, options
        unit_diagonal = diag is None
        vector = ravel_vector(vector, packed_structures)
        if unit_diagonal:
            solution = vector
        else:
            (size,) = diag.shape
            if not (self.well_posed or ranks.value[0] == size):
                if size > 0:
                    rcond = resolve_rcond(self.rcond, size, size, diag.dtype)
                    abs_diag = jnp.abs(diag)
                    diag = jnp.where(
                        abs_diag > rcond * jnp.max(abs_diag), diag, jnp.inf
                    )  # pyright: ignore
            solution = vector / diag
        solution = unravel_solution(solution, packed_structures)
        return solution, RESULTS.successful, {}

    def transpose(self, state: _DiagonalState, options: dict[str, Any]):
        del options
        diag, ranks, packed_structures = state
        transposed_packed_structures = transpose_packed_structures(packed_structures)
        transpose_state = diag, ranks, transposed_packed_structures
        transpose_options = {}
        return transpose_state, transpose_options

    def conj(self, state: _DiagonalState, options: dict[str, Any]):
        del options
        diag, ranks, packed_structures = state
        if diag is None:
            conj_diag = None
        else:
            conj_diag = diag.conj()
        conj_options = {}
        conj_state = conj_diag, ranks, packed_structures
        return conj_state, conj_options

    def slogdet(
        self, state: _DiagonalState, options: dict[str, Any]
    ) -> tuple[Array, Array]:
        del options
        diag, ranks, packed_structures = state
        if diag is None:
            # A unit diagonal has determinant one. `sign` takes the operator's dtype,
            # so a complex operator yields a complex `sign`, matching the other paths.
            leaves, treedef = packed_structures.value
            out_structure, _ = jtu.tree_unflatten(treedef, leaves)
            with jax.numpy_dtype_promotion("standard"):
                dtype = jnp.result_type(*jtu.tree_leaves(out_structure))
            return jnp.ones((), dtype), jnp.zeros((), jnp.finfo(dtype).dtype)
        (size,) = diag.shape
        if not (self.well_posed or ranks.value[0] == size):
            rcond = resolve_rcond(self.rcond, size, size, diag.dtype)
            abs_diag = jnp.abs(diag)
            mask = abs_diag > rcond * jnp.max(abs_diag)
            safe_diag = jnp.where(mask, diag, 1.0)
            sign = jnp.prod(unit_phase(safe_diag))
            lad = jnp.sum(jnp.where(mask, jnp.log(abs_diag), 0.0))
        else:
            sign = jnp.prod(unit_phase(diag))
            lad = jnp.sum(jnp.log(jnp.abs(diag)))
        return sign, lad

    def slogdet_jvp(self, operator, t_operator, state, options):
        # The default rule is a single solve and an elementwise product: cheaper than
        # differentiating `slogdet`. It also gives zero for any entries that are masked
        # out, for which the derivative of `slogdet` would be `nan`.
        del operator, t_operator, state, options
        return None

    def assume_full_rank(self):
        return self.well_posed


Diagonal.__init__.__doc__ = """**Arguments**:

- `well_posed`: if `False`, then singular operators are accepted, and the pseudoinverse
    solution is returned. If `True` then passing a singular operator will cause an error
    to be raised instead.
- `rcond`: the relative cutoff for the pseudoinverse: diagonal entries whose magnitude
    is at most `rcond` times the largest are treated as zero. Defaults to a small
    multiple (currently 2) of `eps * N`, where `eps` is machine epsilon and `N` is the
    input (or output) size of the operator. This is not small for large operators in
    single precision (about 0.02 for `N = 100000`), so consider passing a smaller value
    for those. A negative value is replaced with machine epsilon. Only used if
    `well_posed=False`.
"""
