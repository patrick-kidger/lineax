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

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox.internal import ω
from jaxtyping import Array, Scalar

from .._misc import cyclic_reverse, ravel_pytree, structure_equal
from .base import (
    AbstractLinearOperator,
    check_has_matrix,
    conj,
    diagonal,
    first_column,
    has_adjoint_pseudoinverse,
    has_matching_structures,
    has_real_dtype,
    has_unit_diagonal,
    is_circulant,
    is_diagonal,
    is_hermitian,
    is_lower_triangular,
    is_materialised,
    is_negative_semidefinite,
    is_partial_isometry,
    is_positive_semidefinite,
    is_symmetric,
    is_tridiagonal,
    is_upper_triangular,
    linearise,
    maps_complex_to_real,
    maps_real_to_complex,
    materialise,
    min_rank,
    rank_range,
    split_sum,
    tridiagonal,
)
from .core import _try_structured, try_structured_materialise
from .structured import IdentityLinearOperator


class AddLinearOperator(AbstractLinearOperator):
    """A linear operator formed by adding two other linear operators together.

    !!! Example

        ```python
        x = MatrixLinearOperator(...)
        y = MatrixLinearOperator(...)
        assert isinstance(x + y, AddLinearOperator)
        ```
    """

    operator1: AbstractLinearOperator
    operator2: AbstractLinearOperator

    def __check_init__(self):
        if not structure_equal(
            self.operator1.in_structure(), self.operator2.in_structure()
        ):
            raise ValueError("Incompatible linear operator structures")
        if not structure_equal(
            self.operator1.out_structure(), self.operator2.out_structure()
        ):
            raise ValueError("Incompatible linear operator structures")

    def mv(self, vector):
        maybe_structured_op = _try_structured(self)
        if maybe_structured_op is not self:
            return maybe_structured_op.mv(vector)
        mv1 = self.operator1.mv(vector)
        mv2 = self.operator2.mv(vector)
        return (mv1**ω + mv2**ω).ω

    def as_matrix(self):
        return self.operator1.as_matrix() + self.operator2.as_matrix()

    def transpose(self):
        return self.operator1.T + self.operator2.T

    def in_structure(self):
        return self.operator1.in_structure()

    def out_structure(self):
        return self.operator1.out_structure()


def _mv_flat(operator: AbstractLinearOperator, vector: Array) -> Array:
    _, unravel = eqx.filter_eval_shape(ravel_pytree, operator.in_structure())
    return ravel_pytree(operator.mv(unravel(vector)))[0]


def _mv_cost(operator: AbstractLinearOperator) -> int:
    """Orders operators by the cost of a matrix-vector product, once materialised."""
    for cost, check in enumerate((is_diagonal, is_tridiagonal, is_circulant)):
        if check(operator):
            return cost
    return 3


def _skip_identity(
    operator: "ComposedLinearOperator",
) -> AbstractLinearOperator | None:
    """If one operand is an identity, then returns the other. This may have a different
    structure to the composition, but has the same matrix.
    """
    op1, op2 = operator.operator1, operator.operator2
    # An identity from complex to real takes the real part.
    if maps_complex_to_real(op1) or maps_complex_to_real(op2):
        return None
    if isinstance(op1, IdentityLinearOperator):
        return op2
    if isinstance(op2, IdentityLinearOperator):
        return op1
    return None


class ComposedLinearOperator(AbstractLinearOperator):
    """A linear operator formed by composing (matrix-multiplying) two other linear
    operators together.

    !!! Example

        ```python
        x = MatrixLinearOperator(matrix1)
        y = MatrixLinearOperator(matrix2)
        composed = x @ y
        assert isinstance(composed, ComposedLinearOperator)
        assert jnp.allclose(composed.as_matrix(), matrix1 @ matrix2)
        ```
    """

    operator1: AbstractLinearOperator
    operator2: AbstractLinearOperator

    def __check_init__(self):
        if not structure_equal(
            self.operator1.in_structure(), self.operator2.out_structure()
        ):
            raise ValueError("Incompatible linear operator structures")

    def mv(self, vector):
        # If materialised then there is nothing to gain. It may also be the result of
        # `_try_structured`, in which case this would be an infinite recursion.
        if not is_materialised(self):
            maybe_structured_op = _try_structured(self)
            if maybe_structured_op is not self:
                return maybe_structured_op.mv(vector)
        return self.operator1.mv(self.operator2.mv(vector))

    def as_matrix(self):
        check_has_matrix(self)
        same_matrix = _skip_identity(self)
        if same_matrix is not None:
            return same_matrix.as_matrix()
        op1, op2 = self.operator1, self.operator2
        check_has_matrix(op2)
        if not maps_complex_to_real(op1):
            if is_materialised(op1) and _mv_cost(op2) < _mv_cost(op1):
                # `A @ B = (B^T @ A^T)^T`, so apply `B^T` to each row of `A`. (If `A` is
                # not materialised, then that would already take as many products.)
                mv_flat = ft.partial(_mv_flat, try_structured_materialise(op2).T)
                return jax.vmap(mv_flat)(op1.as_matrix())
            if is_diagonal(op1):
                # `op1.mv` may be expensive, e.g. if it is a Jacobian. (Not for other
                # structured operators, which are costlier to extract and apply.)
                op1 = try_structured_materialise(op1)
        mv_flat = ft.partial(_mv_flat, op1)
        return jax.vmap(mv_flat, in_axes=1, out_axes=1)(op2.as_matrix())

    def transpose(self):
        return self.operator2.T @ self.operator1.T

    def in_structure(self):
        return self.operator2.in_structure()

    def out_structure(self):
        return self.operator1.out_structure()


for transform in (linearise, diagonal):

    @transform.register(AddLinearOperator)  # pyright: ignore
    def _(operator, transform=transform):
        return transform(operator.operator1) + transform(operator.operator2)  # pyright: ignore


@materialise.register(AddLinearOperator)
def _(operator):
    maybe_structured_op = try_structured_materialise(operator)
    if maybe_structured_op is not operator:
        return maybe_structured_op
    return materialise(operator.operator1) + materialise(operator.operator2)


@tridiagonal.register(AddLinearOperator)
def _(operator):
    (diag1, lower1, upper1) = tridiagonal(operator.operator1)
    (diag2, lower2, upper2) = tridiagonal(operator.operator2)
    return (diag1 + diag2, lower1 + lower2, upper1 + upper2)


@first_column.register(AddLinearOperator)
def _(operator):
    return first_column(operator.operator1) + first_column(operator.operator2)


@linearise.register(ComposedLinearOperator)
def _(operator):
    return linearise(operator.operator1) @ linearise(operator.operator2)


@materialise.register(ComposedLinearOperator)
def _(operator):
    # A reshaping identity must remain in the composition to preserve its structures.
    if isinstance(operator.operator1, IdentityLinearOperator) and is_symmetric(
        operator.operator1
    ):
        return materialise(operator.operator2)
    if isinstance(operator.operator2, IdentityLinearOperator) and is_symmetric(
        operator.operator2
    ):
        return materialise(operator.operator1)
    maybe_structured_op = try_structured_materialise(operator)
    if maybe_structured_op is not operator:
        return maybe_structured_op
    return materialise(operator.operator1) @ materialise(operator.operator2)


@diagonal.register(ComposedLinearOperator)
def _(operator):
    same_matrix = _skip_identity(operator)
    if same_matrix is not None:
        return diagonal(same_matrix)
    op1, op2 = operator.operator1, operator.operator2
    if maps_complex_to_real(op1):
        # `op1` has no matrix, but the product may have one.
        if is_diagonal(op1):
            return _mv_flat(op1, diagonal(op2))
        return jnp.diag(operator.as_matrix())
    # If either operand is diagonal, or both face the same triangular direction, then
    # `(op1 @ op2)_ii` only ever picks up a single term, `op1_ii * op2_ii`.
    single_term = (
        is_diagonal(op1)
        or is_diagonal(op2)
        or (is_lower_triangular(op1) and is_lower_triangular(op2))
        or (is_upper_triangular(op1) and is_upper_triangular(op2))
    )
    if single_term:
        return diagonal(op1) * diagonal(op2)
    if is_circulant(op1) and is_circulant(op2):
        # `(C1 @ C2)_ii = dot(c1, cyclic_reverse(c2))` for every `i`, with no FFT.
        c1 = first_column(op1)
        c2 = first_column(op2)
        return jnp.full(operator.in_size(), jnp.dot(c1, cyclic_reverse(c2)))
    if is_tridiagonal(op1) or is_tridiagonal(op2):
        # If either operand is tridiagonal, then `(op1 @ op2)_ii` only picks up
        # contributions from the shared tridiagonal band of both operators.
        main1, lower1, upper1 = tridiagonal(op1)
        main2, lower2, upper2 = tridiagonal(op2)
        diag = main1 * main2
        diag = diag.at[1:].add(lower1 * upper2)
        diag = diag.at[:-1].add(upper1 * lower2)
        return diag
    if is_materialised(op1):
        # The entries of `op1` are already stored, so compute only the diagonal's
        # `n` row-column dots. `operator.as_matrix()` would instead apply `op1` to
        # every column of `op2.as_matrix()` -- for a matrix-backed `op1` that is a
        # full matmul, computing `n**2` entries to keep `n`.
        size = min(operator.in_size(), operator.out_size())
        rows, columns = op1.as_matrix()[:size], op2.as_matrix()[:, :size]
        return jnp.einsum("ij,ji->i", rows, columns)
    # For a non-materialised `op1`, `as_matrix` costs one `mv` per column whichever
    # way it is sliced, so `operator.as_matrix()` -- `op1.mv` applied to each column of
    # `op2.as_matrix()` -- is already optimal-order, and applies `op1` the fewest times
    # when the composition is rectangular.
    return jnp.diag(operator.as_matrix())


# Defined here as it uses `ComposedLinearOperator`.
def trace(operator: AbstractLinearOperator) -> Scalar:
    """Computes the trace of a linear operator.

    This is `jnp.sum(diagonal(operator))`. For a composition `A @ B` with an inner size
    smaller than its outer size, this uses `B @ A` instead, as that has the same trace.
    """
    # Not a singledispatch function: other than the above, any fast paths belong in
    # `diagonal`. We don't attempt special handling of constant diagonal operators here
    # and instead defer to XLA to recognise the broadcast followed by a reduction.
    if isinstance(operator, ComposedLinearOperator):
        op1, op2 = operator.operator1, operator.operator2
        if (
            op1.in_size() < op1.out_size()
            and structure_equal(op1.out_structure(), op2.in_structure())
            # The traces may differ if either of these takes the real part.
            and not (maps_complex_to_real(op1) or maps_complex_to_real(op2))
        ):
            operator = op2 @ op1
    return jnp.sum(diagonal(operator))


@is_materialised.register(AddLinearOperator)
def _(operator):
    return is_materialised(operator.operator1) and is_materialised(operator.operator2)


# The matrix of a composition is usually computed on demand, not stored.
@is_materialised.register(ComposedLinearOperator)
def _(operator):
    same_matrix = _skip_identity(operator)
    return same_matrix is not None and is_materialised(same_matrix)


@tridiagonal.register(ComposedLinearOperator)
def _(operator):
    same_matrix = _skip_identity(operator)
    if same_matrix is not None:
        return tridiagonal(same_matrix)
    op1, op2 = operator.operator1, operator.operator2
    # Otherwise `op1` has no matrix of its own, although the product may have one.
    op1_has_matrix = not maps_complex_to_real(op1)
    if op1_has_matrix and is_diagonal(op1) and is_tridiagonal(op2):
        d = diagonal(op1)
        main, lower, upper = tridiagonal(op2)
        # D @ T scales rows: row i multiplied by d[i]
        return d * main, d[1:] * lower, d[:-1] * upper
    if op1_has_matrix and is_diagonal(op2) and is_tridiagonal(op1):
        d = diagonal(op2)
        main, lower, upper = tridiagonal(op1)
        # T @ D scales columns: column j multiplied by d[j]
        return d * main, d[:-1] * lower, d[1:] * upper
    matrix = operator.as_matrix()
    assert matrix.ndim == 2
    main_diagonal = jnp.diagonal(matrix, offset=0)
    upper_diagonal = jnp.diagonal(matrix, offset=1)
    lower_diagonal = jnp.diagonal(matrix, offset=-1)
    return main_diagonal, lower_diagonal, upper_diagonal


@first_column.register(ComposedLinearOperator)
def _(operator):
    same_matrix = _skip_identity(operator)
    if same_matrix is not None:
        return first_column(same_matrix)
    op1, op2 = operator.operator1, operator.operator2
    # The first column of `A @ B` is `A @ (B e_0)`.
    return _mv_flat(op1, first_column(op2))


for check in (
    is_symmetric,
    is_hermitian,
    is_diagonal,
    is_lower_triangular,
    is_upper_triangular,
    is_positive_semidefinite,
    is_negative_semidefinite,
    is_tridiagonal,
    is_circulant,
):

    @check.register(AddLinearOperator)
    def _(operator, check=check):
        return check(operator.operator1) and check(operator.operator2)


# `has_unit_diagonal` is not registered (so `False` via the default): it is not
# preserved by addition.


@rank_range.register(AddLinearOperator)
def _(operator):
    lo1, hi1 = rank_range(operator.operator1)
    lo2, hi2 = rank_range(operator.operator2)
    hi = min(hi1 + hi2, operator.out_size(), operator.in_size())
    # Reverse triangle inequality for rank, `rank(A + B) >= |rank(A) - rank(B)|`,
    # using the lower bound of one operand against the upper bound of the other.
    exact_lo = max(0, lo1 - hi2, lo2 - hi1)
    # That bound is exact, but not robust to finite `rcond`: if one operand dominates
    # in magnitude then the other is swamped, and the numerical rank is only that of
    # the dominant operand. (E.g. `I + U @ V^T` with a huge rank-1 `U @ V^T` has exact
    # rank at least `n - 1`, but numerical rank 1.) Which operand dominates is not
    # known statically, so take a bound that holds in every case.
    lo = min(lo1, lo2, exact_lo)
    return lo, hi


# is_diagonal: preserved under composition. The operands of a 1x1 composition need not
# themselves be 1x1 (e.g. a row vector times a column vector), so check its size
# directly, as the default rule does.
@is_diagonal.register(ComposedLinearOperator)
def _(operator):
    if operator.in_size() == 1 and operator.out_size() == 1:
        return True
    return is_diagonal(operator.operator1) and is_diagonal(operator.operator2)


# These properties ARE preserved under composition.
@is_circulant.register(ComposedLinearOperator)
def _(operator):
    return is_circulant(operator.operator1) and is_circulant(operator.operator2)


# Also preserved under composition, and a diagonal composition (e.g. 1x1) is triangular
# whatever its operands.
for check in (is_lower_triangular, is_upper_triangular):

    @check.register(ComposedLinearOperator)
    def _(operator, check=check):
        return is_diagonal(operator) or (
            check(operator.operator1) and check(operator.operator2)
        )


# is_symmetric: A@B is symmetric only if A and B commute. Diagonal matrices commute.
# The structure check is on the composition itself, not on its operands: composing two
# operators that each map between differently-laid-out (but equal-sized) structures can
# still land back where it started, and the result is then genuinely symmetric.
@is_symmetric.register(ComposedLinearOperator)
def _(operator):
    if not has_matching_structures(operator):
        return False
    return is_diagonal(operator.operator1) and is_diagonal(operator.operator2)


# is_hermitian: as above, diagonal matrices commute. A product of diagonals is itself
# diagonal, which is Hermitian only when its (complex) entries are real-valued. The
# structure check is on the composition itself, for the same reason as `is_symmetric`.
@is_hermitian.register(ComposedLinearOperator)
def _(operator):
    if not has_matching_structures(operator):
        return False
    return (
        is_diagonal(operator.operator1)
        and is_diagonal(operator.operator2)
        and has_real_dtype(operator)
    )


# is_tridiagonal: tridiagonal @ tridiagonal = pentadiagonal, but
# tridiagonal @ diagonal = tridiagonal and diagonal @ tridiagonal = tridiagonal
@is_tridiagonal.register(ComposedLinearOperator)
def _(operator):
    if is_diagonal(operator):
        return True
    if is_diagonal(operator.operator1):
        return is_tridiagonal(operator.operator2)
    if is_diagonal(operator.operator2):
        return is_tridiagonal(operator.operator1)
    return False


# PSD/NSD are not preserved under composition in general, so are not registered
# (and are `False` via the defaults).


@has_unit_diagonal.register(ComposedLinearOperator)
def _(operator):
    # Diagonal operators count as triangular.
    triangular = is_lower_triangular(operator) or is_upper_triangular(operator)
    return (
        triangular
        and has_unit_diagonal(operator.operator1)
        and has_unit_diagonal(operator.operator2)
    )


@rank_range.register(ComposedLinearOperator)
def _(operator):
    lo1, hi1 = rank_range(operator.operator1)
    lo2, hi2 = rank_range(operator.operator2)
    # Sylvester's rank inequality: `rank(AB) >= rank(A) + rank(B) - k`, where `k` is
    # the inner dimension.
    inner_dim = operator.operator1.in_size()
    lo, hi = max(0, lo1 + lo2 - inner_dim), min(hi1, hi2)
    if maps_real_to_complex(operator.operator2) and maps_complex_to_real(
        operator.operator1
    ):
        # Each complex dimension in between can hold two real ones. For example, if `P`
        # is a real FFT then `P.H @ P` has full rank, although `P` is wide.
        hi = min(2 * hi, operator.in_size(), operator.out_size())
    if maps_complex_to_real(operator.operator2) and maps_real_to_complex(
        operator.operator1
    ):
        # Taking the real part in between loses information.
        lo = 0
    return lo, hi


# A product of partial isometries need not be one (two orthogonal projectors onto
# non-orthogonal lines compose to a contraction), but it is when either the first
# factor is injective or the second is surjective. A full-column-rank partial isometry
# `A` is an isometry, `A^H A = I`, so `(AB)^H (AB) = B^H B` is an orthogonal projector;
# and a full-row-rank `B` has `B B^H = I`, so `(AB)(AB)^H = A A^H` is.
@is_partial_isometry.register(ComposedLinearOperator)
def _(operator):
    op1, op2 = operator.operator1, operator.operator2
    if not (has_adjoint_pseudoinverse(op1) and has_adjoint_pseudoinverse(op2)):
        return False
    return min_rank(op1) == op1.in_size() or min_rank(op2) == op2.out_size()


# Sums of partial isometries are not partial isometries in general (e.g. `I + I`), so
# `AddLinearOperator` falls through to the default `False`.


@split_sum.register(AddLinearOperator)
def _(operator):
    return operator.operator1, operator.operator2


# `ComposedLinearOperator` is deliberately not registered: splitting `A @ (B + C)` into
# `A @ B + A @ C` would apply `A` twice.


@conj.register(AddLinearOperator)
def _(operator):
    return conj(operator.operator1) + conj(operator.operator2)


@conj.register(ComposedLinearOperator)
def _(operator):
    return conj(operator.operator1) @ conj(operator.operator2)
