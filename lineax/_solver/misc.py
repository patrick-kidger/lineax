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

import math
import typing
import warnings
from typing import Any, NewType, TYPE_CHECKING

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
from equinox import AbstractVar
from jaxtyping import Array, PRNGKeyArray, PyTree, Shaped

from .._misc import strip_weak_dtype, structure_equal
from .._operator import (
    AbstractLinearOperator,
    IdentityLinearOperator,
    in_dtype,
    linearise,
    rank_range,
)


def preconditioner_and_y0(
    operator: AbstractLinearOperator, vector: PyTree[Array], options: dict[str, Any]
):
    structure = operator.in_structure()
    try:
        preconditioner = linearise(options["preconditioner"])
    except KeyError:
        preconditioner = IdentityLinearOperator(structure)
    else:
        if not isinstance(preconditioner, AbstractLinearOperator):
            raise ValueError("The preconditioner must be a linear operator.")
        if not structure_equal(preconditioner.in_structure(), structure):
            raise ValueError(
                "The preconditioner must have `in_structure` that matches the "
                "operator's `in_strucure`."
            )
        if not structure_equal(preconditioner.out_structure(), structure):
            raise ValueError(
                "The preconditioner must have `out_structure` that matches the "
                "operator's `in_structure`."
            )
    try:
        y0 = options["y0"]
    except KeyError:
        y0 = jtu.tree_map(jnp.zeros_like, vector)
    else:
        if not structure_equal(y0, vector):
            raise ValueError(
                "`y0` must have the same structure, shape, and dtype as `vector`"
            )
    return preconditioner, y0


def without_y0(options: dict[str, Any]) -> dict[str, Any]:
    """`options` minus the initial guess `y0`, which belongs to a single solve."""
    return {key: value for key, value in options.items() if key != "y0"}


# This seems to introduce some spurious failure at docgen time.
if hasattr(typing, "GENERATING_DOCUMENTATION") and not TYPE_CHECKING:
    PackedStructures = lambda x: x
else:
    PackedStructures = NewType("PackedStructures", eqxi.Static)


def pack_structures(operator: AbstractLinearOperator) -> PackedStructures:
    structures = (
        strip_weak_dtype(operator.out_structure()),
        strip_weak_dtype(operator.in_structure()),
    )
    leaves, treedef = jtu.tree_flatten(structures)  # handle nonhashable pytrees
    return PackedStructures(eqxi.Static((leaves, treedef)))


def ravel_vector(
    pytree: PyTree[Array], packed_structures: PackedStructures
) -> Shaped[Array, " size"]:
    leaves, treedef = packed_structures.value
    out_structure, _ = jtu.tree_unflatten(treedef, leaves)
    # `is` in case `tree_equal` returns a Tracer.
    if not structure_equal(pytree, out_structure):
        raise ValueError("pytree does not match out_structure")
    # not using `ravel_pytree` as that doesn't come with guarantees about order
    leaves = jtu.tree_leaves(pytree)
    dtype = jnp.result_type(*leaves)
    return jnp.concatenate([x.astype(dtype).reshape(-1) for x in leaves])


def unravel_solution(
    solution: Shaped[Array, " size"], packed_structures: PackedStructures
) -> PyTree[Array]:
    leaves, treedef = packed_structures.value
    _, in_structure = jtu.tree_unflatten(treedef, leaves)
    leaves, treedef = jtu.tree_flatten(in_structure)
    sizes = np.cumsum([math.prod(x.shape) for x in leaves[:-1]])
    split = jnp.split(solution, sizes)
    assert len(split) == len(leaves)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ignore complex-to-real cast warning
        shaped = [x.reshape(y.shape).astype(y.dtype) for x, y in zip(split, leaves)]
    return jtu.tree_unflatten(treedef, shaped)


def transpose_packed_structures(
    packed_structures: PackedStructures,
) -> PackedStructures:
    leaves, treedef = packed_structures.value
    out_structure, in_structure = jtu.tree_unflatten(treedef, leaves)
    leaves, treedef = jtu.tree_flatten((in_structure, out_structure))
    return PackedStructures(eqxi.Static((leaves, treedef)))


def flat_matmat(
    operator: AbstractLinearOperator, matrix: Shaped[Array, "n k"]
) -> Shaped[Array, "m k"]:
    """Applies `operator` to every column of `matrix`, without materialising it."""
    packed_structures = pack_structures(operator)

    def mv(x):
        x = unravel_solution(x, packed_structures)
        return ravel_vector(operator.mv(x), packed_structures)

    return jax.vmap(mv, in_axes=1, out_axes=1)(matrix)


def min_rank_message(solver: str, lo: int, values: str) -> str:
    """The error raised when fewer than `lo` of the `values` (e.g. "singular values")
    lie above the rcond cutoff of `solver`.
    """
    return (
        f"lineax.{solver}: the operator was declared (by its rank tags, or by "
        f"composition rules) to have rank at least {lo}, but fewer than {lo} of its "
        f"{values} lie above the rcond threshold in magnitude. Either the rank claim "
        "is incorrect, or the operator is too ill-conditioned for its rank to be "
        "resolved at this `rcond` (e.g. a composition of individually well-conditioned "
        "factors). Remove/loosen the rank tag, decrease `rcond`, or set "
        "`EQX_ON_ERROR=off` to skip this check."
    )


def max_rank_message(solver: str, hi: int, value: str) -> str:
    """The error raised when a `value` (e.g. "singular value") beyond the first `hi`
    lies above the rcond cutoff of `solver`.
    """
    return (
        f"lineax.{solver}: the operator was declared (by its rank tags, or by "
        f"composition rules) to have rank at most {hi}, but it has a {value} above "
        "the rcond threshold beyond that rank. Truncating to the declared rank would "
        "change the solution, so the rank claim appears to be incorrect. "
        "Remove/loosen the rank tag, increase `rcond` if you intend a low-rank "
        "approximation, or set `EQX_ON_ERROR=off` to skip this check."
    )


class AbstractRandomisedSolver(eqx.Module):
    """Abstract base class for the randomised solvers, which decompose an operator using
    only its matrix-vector products with random vectors. List it before their other
    base classes, so that its `_kept_rank` is the one used.
    """

    oversample: AbstractVar[int]
    key: AbstractVar[PRNGKeyArray | None]
    target_rank: AbstractVar[int | None]

    def __check_init__(self):
        if self.oversample < 0:
            raise ValueError("`oversample` must be non-negative.")
        if self.target_rank is not None and self.target_rank < 0:
            raise ValueError("`target_rank` must be non-negative.")

    def _kept_rank(self, operator: AbstractLinearOperator) -> int:
        """Returns how many components of the decomposition `compute` uses: the
        declared upper bound on the rank of `operator`, or `target_rank` if that is
        smaller.
        """
        _, hi = rank_range(operator)
        if self.target_rank is None:
            return hi
        # Not more than the declared rank: that would only add random vectors, which
        # is what `oversample` is for.
        return min(self.target_rank, hi)


def randomised_range_finder(
    operator: AbstractLinearOperator,
    rank: int,
    oversample: int,
    key: PRNGKeyArray | None,
    solver_name: str,
) -> Shaped[Array, "m k"]:
    """Returns orthonormal columns whose span approximately contains the dominant
    `rank`-dimensional part of the range of `operator`. If `operator` has rank at most
    `rank`, then their span contains its whole range (up to floating point error).

    This is the part that the randomised solvers have in common. It is Algorithm 4.1 of
    Halko, Martinsson and Tropp (2011).
    """
    dtype = in_dtype(operator)
    structures = operator.in_structure(), operator.out_structure()
    if any(x.dtype != dtype for x in jtu.tree_leaves(structures)):
        # A real leaf would discard the imaginary part of a complex vector. And with a
        # float32 leaf next to a float64 one, rounding errors could exceed the default
        # `rcond`, which would give a wrong solution.
        raise ValueError(
            f"`{solver_name}` may only be used with operators for which every leaf of "
            "the input and output has the same dtype. Cast the leaves to a common "
            "dtype, and compute the matrix-vector products in that dtype."
        )
    # Oversample: this makes the solution more accurate, and allows for checking the
    # declared rank. The limit is not also the input size: a tall operator needs the
    # oversampling just as much.
    sketch_size = min(rank + oversample, operator.out_size())
    # JAX libraries usually require an explicit key. A fixed default is fine here as,
    # if the operator has rank at most `rank`, the solution does not depend on the key,
    # up to floating point error: there are never fewer probes than its rank, so
    # whichever they are, they explore its whole range (with probability one).
    # Oversampling keeps the floating point error small. A low-rank approximation (with
    # a `target_rank` below the rank) does depend on the key, and a fixed default makes
    # it reproducible.
    key = jr.key(0) if key is None else key
    probes = jr.normal(key, (operator.in_size(), sketch_size), dtype)
    q, _ = jnp.linalg.qr(flat_matmat(operator, probes))
    return q
