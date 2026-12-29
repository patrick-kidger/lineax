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
import jax.tree_util as jtu
import numpy as np
from jaxtyping import Array, PyTree, Shaped

from .._misc import resolve_rcond, strip_weak_dtype, structure_equal
from .._operator import (
    AbstractLinearOperator,
    IdentityLinearOperator,
    is_diagonal,
    linearise,
    maps_complex_to_real,
    maps_real_to_complex,
    max_rank,
    rank_range,
)
from .._operator.base import (
    has_matching_structures,
    split_input_help,
    split_output_help,
)


if TYPE_CHECKING:
    from .base import AbstractLinearSolver
    from .circulant import Circulant
    from .diagonal import Diagonal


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


def ravel_columns(matrix: PyTree[Array]) -> Shaped[Array, "size k"]:
    """Flattens a "matrix" of vectors (see `lineax._operator.matmat`): returns a
    `(size, k)` array whose columns are its `k` vectors, each flattened as by
    `ravel_vector`. All leaves must have the same dtype.
    """
    leaves = jtu.tree_leaves(matrix)
    # Not `-1` rows, which can't be inferred if there are no columns.
    return jnp.concatenate(
        [x.reshape(math.prod(x.shape[:-1]), x.shape[-1]) for x in leaves]
    )


def unravel_columns(
    matrix: Shaped[Array, "size k"], structure: PyTree[jax.ShapeDtypeStruct]
) -> PyTree[Array]:
    """The inverse of `ravel_columns`: splits each column of `matrix` into a vector with
    the structure `structure` (e.g. `operator.in_structure()`), and returns these `k`
    vectors as a "matrix" of vectors, with one trailing axis on every leaf.
    """
    leaves, treedef = jtu.tree_flatten(structure)
    sizes = [math.prod(x.shape) for x in leaves]
    split = jnp.split(matrix, np.cumsum(sizes)[:-1])
    num_columns = matrix.shape[-1]
    shaped = [x.reshape(*y.shape, num_columns) for x, y in zip(split, leaves)]
    return jtu.tree_unflatten(treedef, shaped)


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


def max_rank_message(solver: str, hi: int, values: str) -> str:
    """The error raised when any of the `values` (e.g. "singular values") beyond the
    first `hi` lie above the rcond cutoff of `solver`.
    """
    return (
        f"lineax.{solver}: the operator was declared (by its rank tags, or by "
        f"composition rules) to have rank at most {hi}, but some of its {values} "
        "beyond that rank lie above the rcond threshold in magnitude. Truncating to "
        "the declared rank would change the solution, so the rank claim appears to be "
        "incorrect. "
        "Remove/loosen the rank tag, increase `rcond` if you intend a low-rank "
        "approximation, or set `EQX_ON_ERROR=off` to skip this check."
    )


def above_cutoff(magnitudes: Array, cutoff: Array) -> Array:
    """The mask of the values (e.g. singular values) that a pseudoinverse should not
    treat as zero, given their `magnitudes`.

    This is `magnitudes > cutoff`, except that it is true if either is `nan`. A `nan`
    among the values usually makes the cutoff `nan` too, and `>` would then treat every
    value as zero, and so hide it.
    """
    # Not <, or this fails with a matrix of all-zeros.
    return jnp.invert(magnitudes <= cutoff)


def check_rank_range(
    solver: "Circulant | Diagonal",
    operator: AbstractLinearOperator,
    eigenvalues: Array,
) -> Array:
    """Returns `eigenvalues`, but raises if the number of them that `solver` treats as
    nonzero is not within the declared rank range of `operator`. These must be all of
    its eigenvalues, in any order. Does not raise for `nan`s, about which nothing is
    known.

    For solvers whose `compute` does not truncate to the declared rank. Otherwise, check
    the values that it leaves out instead.
    """
    (size,) = eigenvalues.shape
    lo, hi = rank_range(operator)
    if solver.assume_full_rank() or (lo == 0 and hi == size):
        return eigenvalues
    name = type(solver).__name__
    magnitudes = jnp.abs(eigenvalues)
    rcond = resolve_rcond(solver.rcond, size, size, magnitudes.dtype)
    cutoff = rcond * jnp.max(magnitudes)
    if lo > 0:
        eigenvalues = eqx.error_if(
            eigenvalues,
            jnp.sum(magnitudes <= cutoff) > size - lo,
            min_rank_message(name, lo, "eigenvalues"),
        )
    if hi < size:
        eigenvalues = eqx.error_if(
            eigenvalues,
            jnp.sum(magnitudes > cutoff) > hi,
            max_rank_message(name, hi, "eigenvalues"),
        )
    return eigenvalues


def check_rank_compat(solver: "AbstractLinearSolver", operator: AbstractLinearOperator):
    """Raises if `solver` assumes full rank but `operator` could not be full rank based
    on its tags or structure. Called in the `init` of each solver that cannot handle
    rank-deficient operators.
    """
    if solver.assume_full_rank():
        dim_bound = min(operator.in_size(), operator.out_size())
        if max_rank(operator) < dim_bound:
            raise ValueError(
                f"Operator is declared to have rank at most {max_rank(operator)}, "
                f"which is less than its full rank of {dim_bound}. This solver "
                f"({type(solver).__name__}) assumes the operator is full rank. Use a "
                "solver with `assume_full_rank() == False` (e.g. "
                "`AutoLinearSolver(well_posed=False)` or `lineax.SVD()`) to handle "
                "rank-deficient systems via the pseudoinverse."
            )


def check_real_or_complex(
    solver: "AbstractLinearSolver", operator: AbstractLinearOperator
):
    """Raises if `operator` has both real and complex inputs or outputs. Called in the
    `init` of each solver that uses the matrix of the operator: this treats every input
    as complex, which in general does not give the (least-squares or minimum norm)
    solution, even after discarding the imaginary parts of the real ones.
    """
    split_input = maps_complex_to_real(operator)
    split_output = maps_real_to_complex(operator)
    if not split_input and not split_output:
        return
    if is_diagonal(operator) and has_matching_structures(operator):
        # Every input is solved for on its own.
        return
    raise ValueError(
        f"`{type(solver).__name__}` may only be used with operators for which the "
        "inputs and outputs are either all real or all complex. Instead, use "
        "`lineax.LSMR`, or solve for the real and imaginary parts with the equivalent "
        "real operator."
        + (split_input_help if split_input else "")
        + (split_output_help if split_output else "")
    )
