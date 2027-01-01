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

import enum
import math
from collections.abc import Iterable

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from equinox.internal import ω
from jaxtyping import (
    PyTree,
    ScalarLike,
)

from .._tags import (
    circulant_tag,
    diagonal_tag,
    hermitian_tag,
    lower_triangular_tag,
    negative_semidefinite_tag,
    partial_isometry_tag,
    positive_semidefinite_tag,
    semidefinite_tag,
    symmetric_tag,
    transpose_tags,
    tridiagonal_tag,
    unit_diagonal_tag,
    upper_triangular_tag,
)
from .base import (
    AbstractLinearOperator,
    AbstractTaggedLinearOperator,
    as_frozenset,
    conj,
    diagonal,
    diagonal_via_mv,
    first_column,
    has_matching_structures,
    has_real_dtype,
    has_unit_diagonal,
    in_dtype,
    is_circulant,
    is_diagonal,
    is_hermitian,
    is_lower_triangular,
    is_materialised,
    is_negative_semidefinite,
    is_partial_isometry,
    is_positive_semidefinite,
    is_semidefinite,
    is_symmetric,
    is_tridiagonal,
    is_upper_triangular,
    linearise,
    maps_real_to_complex,
    materialise,
    rank_range,
    resolve_rank_range,
    split_sum,
    tridiagonal,
    tridiagonal_via_coloring,
)
from .core import try_structured_linearise, try_structured_materialise
from .structured import IdentityLinearOperator


class TaggedLinearOperator(AbstractTaggedLinearOperator):
    """Wraps another linear operator and specifies that it has certain tags, e.g.
    representing symmetry.

    !!! Example

        ```python
        # Some other operator.
        operator = lx.MatrixLinearOperator(some_jax_array)

        # Now symmetric! But the type system doesn't know this.
        sym_operator = operator + operator.T
        assert lx.is_symmetric(sym_operator) == False

        # We can declare that our operator has a particular property.
        sym_operator = lx.TaggedLinearOperator(sym_operator, lx.symmetric_tag)
        assert lx.is_symmetric(sym_operator) == True
        ```
    """

    operator: AbstractLinearOperator
    tags: frozenset[object] = eqx.field(static=True)

    def __init__(
        self, operator: AbstractLinearOperator, tags: object | Iterable[object]
    ):
        """**Arguments:**

        - `operator`: some other linear operator to wrap.
        - `tags`: any tags indicating whether this operator has any particular
            properties, like symmetry or positive-definite-ness. Note that these
            properties are unchecked and you may get incorrect values elsewhere if these
            tags are wrong.
        """
        self.operator = operator
        self.tags = as_frozenset(tags)

    def mv(self, vector):
        return self.operator.mv(vector)

    def as_matrix(self):
        return self.operator.as_matrix()

    def transpose(self):
        return TaggedLinearOperator(self.operator.T, transpose_tags(self.tags))

    def in_structure(self):
        return self.operator.in_structure()

    def out_structure(self):
        return self.operator.out_structure()


#
# All operators below here are private to lineax.
#


def _is_none(x):
    return x is None


class TangentLinearOperator(AbstractLinearOperator):
    """Internal to lineax. Used to represent the tangent (jvp) computation with
    respect to the linear operator in a linear solve.
    """

    primal: AbstractLinearOperator
    tangent: AbstractLinearOperator

    def __check_init__(self):
        assert type(self.primal) is type(self.tangent)  # noqa: E721

    def mv(self, vector):
        mv = lambda operator: operator.mv(vector)
        out, t_out = eqx.filter_jvp(mv, (self.primal,), (self.tangent,))
        return jtu.tree_map(eqxi.materialise_zeros, out, t_out, is_leaf=_is_none)

    def as_matrix(self):
        as_matrix = lambda operator: operator.as_matrix()
        out, t_out = eqx.filter_jvp(as_matrix, (self.primal,), (self.tangent,))
        return jtu.tree_map(eqxi.materialise_zeros, out, t_out, is_leaf=_is_none)

    def transpose(self):
        transpose = lambda operator: operator.transpose()
        primal_out, tangent_out = eqx.filter_jvp(
            transpose, (self.primal,), (self.tangent,)
        )
        return TangentLinearOperator(primal_out, tangent_out)

    def in_structure(self):
        return self.primal.in_structure()

    def out_structure(self):
        return self.primal.out_structure()


def _scaled_out_structure(operator: "MulLinearOperator | DivLinearOperator"):
    out_structure = operator.operator.out_structure()
    if _scalar_is_real(operator.scalar):
        return out_structure

    def to_complex(struct):
        if jnp.issubdtype(struct.dtype, jnp.complexfloating):
            return struct
        with jax.numpy_dtype_promotion("standard"):
            dtype = jnp.result_type(struct.dtype, operator.scalar)
        return jax.ShapeDtypeStruct(struct.shape, dtype)

    return jtu.tree_map(to_complex, out_structure)


def _transpose_scaled(operator: "MulLinearOperator | DivLinearOperator", scale):
    # `scale` multiplies or divides an operator by the scalar.
    inner = operator.operator
    if _scalar_is_real(operator.scalar) or not (
        maps_real_to_complex(operator) or maps_real_to_complex(inner)
    ):
        return scale(inner.T)
    # The transpose takes the real part. This does not commute with multiplying by a
    # complex scalar, which must come first.
    out_structure = operator.out_structure()
    take_real = IdentityLinearOperator(out_structure, inner.out_structure())
    return inner.T @ (take_real @ scale(IdentityLinearOperator(out_structure)))


class MulLinearOperator(AbstractLinearOperator):
    """A linear operator formed by multiplying a linear operator by a scalar.

    !!! Example

        ```python
        x = MatrixLinearOperator(...)
        y = 0.5
        assert isinstance(x * y, MulLinearOperator)
        ```
    """

    operator: AbstractLinearOperator
    scalar: ScalarLike

    def mv(self, vector):
        return (self.operator.mv(vector) ** ω * self.scalar).ω

    def as_matrix(self):
        return self.operator.as_matrix() * self.scalar

    def transpose(self):
        return _transpose_scaled(self, lambda x: x * self.scalar)

    def in_structure(self):
        return self.operator.in_structure()

    def out_structure(self):
        return _scaled_out_structure(self)


# Not just `MulLinearOperator(..., -1)` for compatibility with
# `jax_numpy_dtype_promotion=strict`.
class NegLinearOperator(AbstractLinearOperator):
    """A linear operator formed by computing the negative of a linear operator.

    !!! Example

        ```python
        x = MatrixLinearOperator(...)
        assert isinstance(-x, NegLinearOperator)
        ```
    """

    operator: AbstractLinearOperator

    def mv(self, vector):
        return (-(self.operator.mv(vector) ** ω)).ω

    def as_matrix(self):
        return -self.operator.as_matrix()

    def transpose(self):
        return -self.operator.T

    def in_structure(self):
        return self.operator.in_structure()

    def out_structure(self):
        return self.operator.out_structure()


class DivLinearOperator(AbstractLinearOperator):
    """A linear operator formed by dividing a linear operator by a scalar.

    !!! Example

        ```python
        x = MatrixLinearOperator(...)
        y = 0.5
        assert isinstance(x / y, DivLinearOperator)
        ```
    """

    operator: AbstractLinearOperator
    scalar: ScalarLike

    def mv(self, vector):
        with jax.numpy_dtype_promotion("standard"):
            return (self.operator.mv(vector) ** ω / self.scalar).ω

    def as_matrix(self):
        return self.operator.as_matrix() / self.scalar

    def transpose(self):
        return _transpose_scaled(self, lambda x: x / self.scalar)

    def in_structure(self):
        return self.operator.in_structure()

    def out_structure(self):
        return _scaled_out_structure(self)


for transform, try_structured in (
    (linearise, try_structured_linearise),
    (materialise, try_structured_materialise),
):

    @transform.register(TaggedLinearOperator)
    def _(operator, transform=transform, try_structured=try_structured):
        # `operator.operator` may not know of its structure.
        maybe_structured_op = try_structured(operator)
        if maybe_structured_op is not operator:
            return maybe_structured_op
        return TaggedLinearOperator(transform(operator.operator), operator.tags)


@diagonal.register(TaggedLinearOperator)
def _(operator):
    if has_unit_diagonal(operator):
        size = min(operator.in_size(), operator.out_size())
        return jnp.ones(size, dtype=in_dtype(operator))
    if is_diagonal(operator) and not is_materialised(operator.operator):
        return diagonal_via_mv(operator)
    return diagonal(operator.operator)


@tridiagonal.register(TaggedLinearOperator)
def _(operator):
    if is_tridiagonal(operator) and not is_materialised(operator.operator):
        return tridiagonal_via_coloring(operator)
    return tridiagonal(operator.operator)


@first_column.register(TaggedLinearOperator)
def _(operator):
    return first_column(operator.operator)


@is_materialised.register(TaggedLinearOperator)
@is_materialised.register(MulLinearOperator)
@is_materialised.register(NegLinearOperator)
@is_materialised.register(DivLinearOperator)
def _(operator):
    return is_materialised(operator.operator)


@is_materialised.register(TangentLinearOperator)
def _(operator):
    # `as_matrix` is the jvp of the primal's `as_matrix`, so it costs what the
    # primal's costs.
    return is_materialised(operator.primal)


for transform in (linearise, materialise, diagonal):

    @transform.register(MulLinearOperator)
    def _(operator, transform=transform):
        return transform(operator.operator) * operator.scalar

    @transform.register(NegLinearOperator)  # pyright: ignore
    def _(operator, transform=transform):
        return -transform(operator.operator)

    @transform.register(DivLinearOperator)
    def _(operator, transform=transform):
        return transform(operator.operator) / operator.scalar


@linearise.register(TangentLinearOperator)
def _(operator):
    primal_out, tangent_out = eqx.filter_jvp(
        linearise, (operator.primal,), (operator.tangent,)
    )
    return TangentLinearOperator(primal_out, tangent_out)


def linearise_jvp(
    operator: AbstractLinearOperator, t_operator: PyTree
) -> tuple[AbstractLinearOperator, TangentLinearOperator | None]:
    """Linearises an operator and its tangent together, for use at the start of a JVP
    rule. The tangent is returned as `None` if it is symbolically zero.

    The operator should be replaced too, even if its tangent is zero. This shares work
    with the tangent and with higher derivatives. It also means that a structured
    operator can be transposed, even if its original function cannot be.
    """
    if all(t is None for t in jtu.tree_leaves(t_operator, is_leaf=_is_none)):
        return linearise(operator), None
    operator, t_operator = eqx.filter_jvp(linearise, (operator,), (t_operator,))
    return operator, TangentLinearOperator(operator, t_operator)


@materialise.register(TangentLinearOperator)
def _(operator):
    primal_out, tangent_out = eqx.filter_jvp(
        materialise, (operator.primal,), (operator.tangent,)
    )
    return TangentLinearOperator(primal_out, tangent_out)


# As with `TangentLinearOperator.as_matrix`, extraction applies to the *tangent*:
# differentiating the primal's own registration hands us the tangent's entries at the
# fast path's cost, whatever that fast path is -- stored entries, probing via
# `diagonal_via_mv`/`tridiagonal_via_coloring` (probing is linear, so its jvp is the
# same probe of the tangent), or a constant (whose jvp is structurally zero).
for extract in (diagonal, tridiagonal, first_column):

    @extract.register(TangentLinearOperator)  # pyright: ignore
    def _(operator, extract=extract):
        out, t_out = eqx.filter_jvp(extract, (operator.primal,), (operator.tangent,))
        return jtu.tree_map(eqxi.materialise_zeros, out, t_out, is_leaf=_is_none)


@tridiagonal.register(MulLinearOperator)
def _(operator):
    (diag, lower, upper) = tridiagonal(operator.operator)
    return (diag * operator.scalar, lower * operator.scalar, upper * operator.scalar)


@tridiagonal.register(NegLinearOperator)
def _(operator):
    (diag, lower, upper) = tridiagonal(operator.operator)
    return (-diag, -lower, -upper)


@tridiagonal.register(DivLinearOperator)
def _(operator):
    (diag, lower, upper) = tridiagonal(operator.operator)
    return (diag / operator.scalar, lower / operator.scalar, upper / operator.scalar)


# Structure that constrains the *family* of operators constrains its tangents too: the
# tangent of a curve of, say, tridiagonal operators is tridiagonal. Definiteness and a
# unit diagonal do not transfer: the tangent of a unit-diagonal family has a *zero*
# diagonal, and the tangent of a positive semidefinite family need not be semidefinite
# of either sign. Nor does being a partial isometry: the tangent of a curve of
# orthogonal matrices `Q(t)` is `Q Ω` for skew `Ω`, whose singular values are those
# of `Ω`.
for check in (
    is_symmetric,
    is_hermitian,
    is_diagonal,
    is_lower_triangular,
    is_upper_triangular,
    is_tridiagonal,
    is_circulant,
):

    @check.register(TangentLinearOperator)  # pyright: ignore
    def _(operator, check=check):
        return check(operator.primal)


@rank_range.register(TangentLinearOperator)
def _(operator):
    # A rank bound doubles rather than transfers: writing the family as
    # `A(t) = U(t) V(t)^T` with rank <= k, the tangent is `dU V^T + U dV^T`, of rank
    # up to `2k` -- equivalently, a limit of differences of two rank-<=k matrices.
    # A lower bound does not transfer at all: the tangent may be zero.
    dim_bound = min(operator.out_size(), operator.in_size())
    _, hi = rank_range(operator.primal)
    return 0, min(dim_bound, 2 * hi)


# A tangent has no particular unit diagonal, (semi)definiteness or partial isometry, so
# those checks are not registered for `TangentLinearOperator` (and are `False` via the
# defaults; it has no `tags` for `is_partial_isometry` to read).


# Scaling/negating preserves these structural properties
for check in (
    is_diagonal,
    is_lower_triangular,
    is_upper_triangular,
    is_tridiagonal,
    is_circulant,
):

    @check.register(MulLinearOperator)
    @check.register(NegLinearOperator)
    @check.register(DivLinearOperator)
    def _(operator, check=check):
        return check(operator.operator)


@is_symmetric.register(NegLinearOperator)
def _(operator):
    return is_symmetric(operator.operator)


# A real operator multiplied by a complex scalar maps real to complex, so its input and
# output structures differ.
@is_symmetric.register(DivLinearOperator)
def _(operator):
    return has_matching_structures(operator) and is_symmetric(operator.operator)


@is_symmetric.register(MulLinearOperator)
def _(operator):
    if _scalar_sign(operator.scalar) is _ScalarSign.zero:
        return has_matching_structures(operator)
    return has_matching_structures(operator) and is_symmetric(operator.operator)


def _scalar_is_real(scalar) -> bool:
    """Whether a scalar is statically known to be real-valued.

    A real dtype guarantees a real value, so this is known even for JAX tracers (whose
    runtime value is unknown at trace time): only the dtype matters, not the value.
    Returns `False` only for genuinely complex-typed scalars.
    """
    return not jnp.issubdtype(jnp.result_type(scalar), jnp.complexfloating)


# Hermitian-ness preserved by negation and scaling by any real scalar
@is_hermitian.register(NegLinearOperator)
def _(operator):
    return is_hermitian(operator.operator)


@is_hermitian.register(MulLinearOperator)
def _(operator):
    if _scalar_sign(operator.scalar) is _ScalarSign.zero:
        return has_matching_structures(operator)
    return _scalar_is_real(operator.scalar) and is_hermitian(operator.operator)


@is_hermitian.register(DivLinearOperator)
def _(operator):
    return _scalar_is_real(operator.scalar) and is_hermitian(operator.operator)


# Semidefiniteness is preserved by negation and by scaling by any real scalar,
# including one whose sign is not known statically.
@is_semidefinite.register(NegLinearOperator)
def _(operator):
    return is_semidefinite(operator.operator)


@is_semidefinite.register(MulLinearOperator)
def _(operator):
    if _scalar_sign(operator.scalar) is _ScalarSign.zero:
        return has_matching_structures(operator)
    return _scalar_is_real(operator.scalar) and is_semidefinite(operator.operator)


@is_semidefinite.register(DivLinearOperator)
def _(operator):
    return _scalar_is_real(operator.scalar) and is_semidefinite(operator.operator)


# has_unit_diagonal is NOT preserved by negation, so is not registered for
# `NegLinearOperator` (and is `False` via the default).


# has_unit_diagonal is preserved by scaling/dividing only when scalar == 1
@has_unit_diagonal.register(MulLinearOperator)
@has_unit_diagonal.register(DivLinearOperator)
def _(operator):
    scalar = operator.scalar
    if not isinstance(scalar, (int, float, complex, np.ndarray, np.generic)):
        return False
    return bool(scalar == 1.0) and has_unit_diagonal(operator.operator)


def _scalar_abs(scalar) -> float | None:
    """Returns the absolute value of a scalar, or `None` for JAX tracers."""
    if isinstance(scalar, (int, float, complex, np.ndarray, np.number, np.bool_)):
        return float(np.abs(scalar))
    return None


# Being a partial isometry is preserved by negation, and by scaling by a unit-modulus
# scalar (real or complex). Multiplying by zero gives the zero operator, which is
# vacuously a partial isometry (it has no nonzero singular values).
@is_partial_isometry.register(NegLinearOperator)
def _(operator):
    return is_partial_isometry(operator.operator)


@is_partial_isometry.register(MulLinearOperator)
def _(operator):
    scalar_abs = _scalar_abs(operator.scalar)
    if scalar_abs == 0:
        return True
    return scalar_abs == 1 and is_partial_isometry(operator.operator)


@is_partial_isometry.register(DivLinearOperator)
def _(operator):
    scalar_abs = _scalar_abs(operator.scalar)
    return scalar_abs == 1 and is_partial_isometry(operator.operator)


class _ScalarSign(enum.Enum):
    positive = enum.auto()
    negative = enum.auto()
    zero = enum.auto()
    unknown = enum.auto()


def _scalar_sign(scalar) -> _ScalarSign:
    """Returns the sign of a finite real scalar, or unknown otherwise."""
    if isinstance(scalar, (int, float, np.ndarray, np.generic)):
        if np.iscomplexobj(scalar):
            return _ScalarSign.unknown
        scalar = float(scalar)
        if not math.isfinite(scalar):
            return _ScalarSign.unknown
        if scalar > 0:
            return _ScalarSign.positive
        elif scalar < 0:
            return _ScalarSign.negative
        else:
            return _ScalarSign.zero
    else:
        return _ScalarSign.unknown


# PSD/NSD for MulLinearOperator: depends on sign of scalar.
# Zero scalar gives the zero operator, which is both PSD and NSD iff its input and
# output structures match.
@is_positive_semidefinite.register(MulLinearOperator)
def _(operator):
    sign = _scalar_sign(operator.scalar)
    if sign is _ScalarSign.positive:
        return is_positive_semidefinite(operator.operator)
    elif sign is _ScalarSign.negative:
        return is_negative_semidefinite(operator.operator)
    elif sign is _ScalarSign.zero:
        return has_matching_structures(operator)
    return False


@is_negative_semidefinite.register(MulLinearOperator)
def _(operator):
    sign = _scalar_sign(operator.scalar)
    if sign is _ScalarSign.positive:
        return is_negative_semidefinite(operator.operator)
    elif sign is _ScalarSign.negative:
        return is_positive_semidefinite(operator.operator)
    elif sign is _ScalarSign.zero:
        return has_matching_structures(operator)
    return False


# PSD/NSD for DivLinearOperator: depends on sign of scalar
# Zero scalar is division by zero - return False (conservative)
@is_positive_semidefinite.register(DivLinearOperator)
def _(operator):
    sign = _scalar_sign(operator.scalar)
    if sign is _ScalarSign.positive:
        return is_positive_semidefinite(operator.operator)
    elif sign is _ScalarSign.negative:
        return is_negative_semidefinite(operator.operator)
    return False


@is_negative_semidefinite.register(DivLinearOperator)
def _(operator):
    sign = _scalar_sign(operator.scalar)
    if sign is _ScalarSign.positive:
        return is_negative_semidefinite(operator.operator)
    elif sign is _ScalarSign.negative:
        return is_positive_semidefinite(operator.operator)
    return False


# PSD/NSD for NegLinearOperator: negation swaps PSD <-> NSD
@is_positive_semidefinite.register(NegLinearOperator)
def _(operator):
    return is_negative_semidefinite(operator.operator)


@is_negative_semidefinite.register(NegLinearOperator)
def _(operator):
    return is_positive_semidefinite(operator.operator)


# Multiplying an operator by a scalar preserves its rank unless the scalar is zero. A
# statically zero scalar gives the zero operator; a traced scalar might be zero at
# runtime, so only its upper bound transfers.
@rank_range.register(MulLinearOperator)
def _(operator):
    sign = _scalar_sign(operator.scalar)
    if sign is _ScalarSign.zero:
        return 0, 0
    lo, hi = rank_range(operator.operator)
    if sign is _ScalarSign.unknown:
        return 0, hi
    return lo, hi


# Dividing by a scalar preserves rank (a zero scalar would not give a linear operator
# at all), as does negation.
@rank_range.register(DivLinearOperator)
@rank_range.register(NegLinearOperator)
def _(operator):
    return rank_range(operator.operator)


# Scaling distributes over a sum: `s (A + B) = s A + s B`.
@split_sum.register(MulLinearOperator)
def _(operator):
    summands = split_sum(operator.operator)
    if summands is None:
        return None
    return tuple(op * operator.scalar for op in summands)


@split_sum.register(DivLinearOperator)
def _(operator):
    summands = split_sum(operator.operator)
    if summands is None:
        return None
    return tuple(op / operator.scalar for op in summands)


@split_sum.register(NegLinearOperator)
def _(operator):
    summands = split_sum(operator.operator)
    if summands is None:
        return None
    return tuple(-op for op in summands)


for check, tag in (
    (is_diagonal, diagonal_tag),
    (has_unit_diagonal, unit_diagonal_tag),
    (is_positive_semidefinite, positive_semidefinite_tag),
    (is_negative_semidefinite, negative_semidefinite_tag),
    (is_circulant, circulant_tag),
    (is_partial_isometry, partial_isometry_tag),
):

    @check.register(TaggedLinearOperator)
    def _(operator, check=check, tag=tag):
        return (tag in operator.tags) or check(operator.operator)


# As for the defaults, a diagonal operator is also triangular and tridiagonal -- here
# including when only this wrapper's own tags make it diagonal.
for check, tag in (
    (is_lower_triangular, lower_triangular_tag),
    (is_upper_triangular, upper_triangular_tag),
    (is_tridiagonal, tridiagonal_tag),
):

    @check.register(TaggedLinearOperator)
    def _(operator, check=check, tag=tag):
        return (
            (tag in operator.tags) or check(operator.operator) or is_diagonal(operator)
        )


# `is_semidefinite` is special-cased rather than handled by the loop above: PSD/NSD
# (whether on this wrapper's own tags or the wrapped operator's) imply it too, not
# just `semidefinite_tag` itself.
@is_semidefinite.register(TaggedLinearOperator)
def _(operator):
    tags = operator.tags
    if (
        semidefinite_tag in tags
        or positive_semidefinite_tag in tags
        or negative_semidefinite_tag in tags
    ):
        return True
    return is_semidefinite(operator.operator)


# `is_hermitian` is special-cased rather than handled by the loop above: a tag other
# than `hermitian_tag` can still imply Hermitian-ness. PSD/NSD operators are Hermitian
# (real or complex), and real symmetric/diagonal operators are Hermitian too. This
# mirrors the cross-implications encoded for the core operators.
@is_hermitian.register(TaggedLinearOperator)
def _(operator):
    tags = operator.tags
    if is_hermitian(operator.operator):
        return True
    if (
        hermitian_tag in tags
        or positive_semidefinite_tag in tags
        or negative_semidefinite_tag in tags
        or semidefinite_tag in tags
    ):
        return True
    if symmetric_tag in tags:
        return has_real_dtype(operator)
    if diagonal_tag in tags and has_matching_structures(operator):
        return has_real_dtype(operator)
    return False


# `is_symmetric` is special-cased for the same reason, mirroring the rule for the core
# operators: a diagonal tag implies symmetry only with matching input and output
# structures, and semidefinite/Hermitian tags imply it only for real dtypes.
@is_symmetric.register(TaggedLinearOperator)
def _(operator):
    tags = operator.tags
    if is_symmetric(operator.operator) or symmetric_tag in tags:
        return True
    if diagonal_tag in tags and has_matching_structures(operator):
        return True
    if (
        hermitian_tag in tags
        or positive_semidefinite_tag in tags
        or negative_semidefinite_tag in tags
        or semidefinite_tag in tags
    ):
        return has_real_dtype(operator)
    return False


@rank_range.register(TaggedLinearOperator)
def _(operator):
    return resolve_rank_range(operator, *rank_range(operator.operator))


# The tags describe the sum, not its summands (a positive semidefinite sum may have
# indefinite summands), so they are dropped. If the wrapped operator is not a sum then
# this is `None`, and the tagged operator is left whole, tags included.
@split_sum.register(TaggedLinearOperator)
def _(operator):
    return split_sum(operator.operator)


# conj


@conj.register(TaggedLinearOperator)
def _(operator):
    return TaggedLinearOperator(conj(operator.operator), operator.tags)


@conj.register(TangentLinearOperator)
def _(operator):
    c = lambda operator: conj(operator)
    primal_out, tangent_out = eqx.filter_jvp(c, (operator.primal,), (operator.tangent,))
    return TangentLinearOperator(primal_out, tangent_out)


def _scalar_conj(scalar):
    # Preserve Python scalar types so that weak-typed Python ints/floats
    # don't get promoted to numpy generics (which equinox treats as arrays
    # and thus become strong-typed JAX tracers under strict dtype promotion).
    if isinstance(scalar, (int, float)):
        return scalar
    if isinstance(scalar, complex):
        return scalar.conjugate()
    if isinstance(scalar, (np.ndarray, np.number, np.bool_)):
        return np.conj(scalar)
    return jnp.conj(scalar)


@conj.register(MulLinearOperator)
def _(operator):
    return conj(operator.operator) * _scalar_conj(operator.scalar)


@conj.register(NegLinearOperator)
def _(operator):
    return -conj(operator.operator)


@conj.register(DivLinearOperator)
def _(operator):
    return conj(operator.operator) / _scalar_conj(operator.scalar)
