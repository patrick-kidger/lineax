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
from typing import Any, Literal, NewType, TYPE_CHECKING

import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
from jaxtyping import Array, Bool, PRNGKeyArray, PyTree, Shaped

from .._misc import strip_weak_dtype, structure_equal
from .._operator import (
    AbstractLinearOperator,
    DiagonalLinearOperator,
    FunctionLinearOperator,
    IdentityLinearOperator,
    in_dtype,
    linearise,
    MatrixLinearOperator,
    max_rank,
    TaggedLinearOperator,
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


def randomised_range_finder(
    operator: AbstractLinearOperator,
    oversample: int,
    key: PRNGKeyArray | None,
    solver_name: str,
) -> Shaped[Array, "m k"]:
    """Returns orthonormal columns whose span contains the range of `operator` (up to
    floating point error), if its rank is no larger than declared.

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
    sketch_size = min(max_rank(operator) + oversample, operator.out_size())
    # JAX libraries usually require an explicit key. A fixed default is fine here as the
    # solution does not depend on the key, up to floating point error: there are never
    # fewer probes than the declared rank, so whichever they are, they explore the whole
    # range of the operator (with probability one). Oversampling keeps the floating
    # point error small.
    key = jr.key(0) if key is None else key
    probes = jr.normal(key, (operator.in_size(), sketch_size), dtype)
    q, _ = jnp.linalg.qr(flat_matmat(operator, probes))
    return q


def _domain_structure(
    packed_structures: PackedStructures,
) -> PyTree[jax.ShapeDtypeStruct]:
    leaves, treedef = packed_structures.value
    _, in_structure = jtu.tree_unflatten(treedef, leaves)
    return in_structure


def flat_basis(
    fn: Callable[[Shaped[Array, " k"]], Shaped[Array, " n"]],
    k: int,
    dtype: Any,
    packed_structures: PackedStructures,
    mask: Bool[Array, " k"] | None = None,
    orthonormal: bool = True,
) -> AbstractLinearOperator:
    """Wraps `fn`, a partial isometry from `k` coefficients to the raveled domain, as a
    basis operator onto the (possibly PyTree-structured) domain.

    If `orthonormal` then the `k` columns of `fn` are orthonormal, so (unless masked)
    the basis is tagged `unitary_tag`. Otherwise `fn` is only a partial isometry, e.g.
    an orthogonal projector onto the subspace.

    If passed, `mask` zeroes out the coefficients of columns that turned out not to lie
    in the subspace. It acts on the coefficient space, so it composes on the right.
    """
    basis = FunctionLinearOperator(
        lambda c: unravel_solution(fn(c), packed_structures),
        jax.ShapeDtypeStruct((k,), dtype),
        unitary_tag if orthonormal else partial_isometry_tag,
    )
    if mask is not None:
        basis = TaggedLinearOperator(
            basis @ DiagonalLinearOperator(mask.astype(dtype)), partial_isometry_tag
        )
    return basis


def full_column_rank_basis(
    packed_structures: PackedStructures, space: Literal["row", "null"]
) -> AbstractLinearOperator:
    """The basis of the domain of an operator with independent columns: the rows span
    the whole domain, and the null space is trivial.
    """
    in_structure = _domain_structure(packed_structures)
    if space == "row":
        return IdentityLinearOperator(in_structure)
    elif space == "null":
        leaves = jtu.tree_leaves(in_structure)
        n = sum(math.prod(x.shape) for x in leaves)
        dtype = jnp.result_type(*leaves)
        if len(leaves) == 1 and leaves[0].ndim == 1:
            # (Zero columns are trivially orthonormal.)
            return MatrixLinearOperator(jnp.zeros((n, 0), dtype), unitary_tag)
        return flat_basis(lambda c: jnp.zeros((n,), dtype), 0, dtype, packed_structures)
    else:
        raise ValueError(f"`space` must be 'row' or 'null', got {space!r}.")
