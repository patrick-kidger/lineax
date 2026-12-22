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
from collections.abc import Callable
from typing import Any, NewType, TYPE_CHECKING

import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jaxtyping import Array, Bool, PyTree, Shaped

from .._misc import strip_weak_dtype, structure_equal
from .._operator import (
    AbstractLinearOperator,
    FunctionLinearOperator,
    IdentityLinearOperator,
    linearise,
)
from .._tags import partial_isometry_tag, unitary_tag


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


def flat_basis(
    fn: Callable[[Shaped[Array, " k"]], Shaped[Array, " n"]],
    k: int,
    dtype: Any,
    packed_structures: PackedStructures,
    mask: Bool[Array, " k"] | None = None,
) -> AbstractLinearOperator:
    """Wraps `fn`, a linear map from `k` coefficients to the raveled domain with
    orthonormal columns, as a basis operator onto the (possibly PyTree-structured)
    domain.

    If passed, `mask` zeroes out the columns that turned out not to lie in the subspace.
    """

    def mv(c):
        if mask is not None:
            c = jnp.where(mask, c, 0)
        return unravel_solution(fn(c), packed_structures)

    tags = unitary_tag if mask is None else partial_isometry_tag
    return FunctionLinearOperator(mv, jax.ShapeDtypeStruct((k,), dtype), tags)
