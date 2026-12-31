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
import functools as ft
import math
from collections.abc import Callable, Iterable
from typing import NoReturn, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from jaxtyping import (
    Array,
    Inexact,
    PyTree,  # pyright: ignore
    Scalar,
    Shaped,
)

from .._misc import (
    default_floating_dtype,
    ravel_pytree,
    strip_weak_dtype,
    structure_equal,
)
from .._tags import (
    circulant_tag,
    diagonal_tag,
    hermitian_tag,
    lower_triangular_tag,
    negative_semidefinite_tag,
    partial_isometry_tag,
    positive_semidefinite_tag,
    RankRangeTag,
    semidefinite_tag,
    symmetric_tag,
    tridiagonal_tag,
    unit_diagonal_tag,
    upper_triangular_tag,
)


def as_frozenset(x: object | Iterable[object]) -> frozenset[object]:
    """Converts a tag, or an iterable of tags, to a `frozenset` of tags. A `frozenset`
    inside the iterable is a bundle of tags (e.g. `lineax.unitary_tag`), and is
    flattened into its members, one level deep.
    """
    try:
        iter_x = iter(x)  # pyright: ignore
    except TypeError:
        return frozenset([x])
    tags = []
    for tag in iter_x:
        if isinstance(tag, frozenset):
            tags.extend(tag)
        else:
            tags.append(tag)
    return frozenset(tags)


# Needed as static fields must be hashable and eq-able, and custom pytrees might have
# e.g. define custom __eq__ methods.
_T = TypeVar("_T")
FlatPyTree = tuple[list[_T], jtu.PyTreeDef]


def _inexact_structure_impl2(x):
    if jnp.issubdtype(x.dtype, jnp.inexact):
        return x
    else:
        return x.astype(default_floating_dtype())


def _inexact_structure_impl(x):
    return jtu.tree_map(_inexact_structure_impl2, x)


def inexact_structure(x: PyTree[jax.ShapeDtypeStruct]) -> PyTree[jax.ShapeDtypeStruct]:
    return strip_weak_dtype(jax.eval_shape(_inexact_structure_impl, x))


class AbstractLinearOperator(eqx.Module):
    """Abstract base class for all linear operators.

    Linear operators can act between PyTrees. Each `AbstractLinearOperator` is thought
    of as a linear function `X -> Y`, where each element of `X` is as PyTree of
    floating-point JAX arrays, and each element of `Y` is a PyTree of floating-point
    JAX arrays.

    Abstract linear operators support some operations:
    ```python
    op1 + op2  # addition of two operators
    op1 @ op2  # composition of two operators.
    op1 * 3.2  # multiplication by a scalar
    op1 / 3.2  # division by a scalar
    ```
    """

    def __check_init__(self):
        if is_symmetric(self) or is_hermitian(self):
            # In particular, this checks that dtypes match.
            if not has_matching_structures(self):
                raise ValueError(
                    "Symmetric/Hermitian matrices must have matching input and output "
                    f"structures. Got input structure {self.in_structure()} and output "
                    f"structure {self.out_structure()}."
                )
        # Diagonal, tridiagonal, circulant and triangular matrices are square.
        # (A diagonal operator may still map between different structures, as a
        # reshaping `IdentityLinearOperator` does.)
        for check, name in (
            (is_diagonal, "diagonal"),
            (is_tridiagonal, "tridiagonal"),
            (is_circulant, "circulant"),
            (
                lambda op: is_lower_triangular(op) or is_upper_triangular(op),
                "triangular",
            ),
        ):
            if check(self) and self.in_size() != self.out_size():
                raise ValueError(
                    f"A {name} operator must be square. Got input size "
                    f"{self.in_size()} and output size {self.out_size()}."
                )

    @abc.abstractmethod
    def mv(
        self, vector: PyTree[Inexact[Array, " _b"]]
    ) -> PyTree[Inexact[Array, " _a"]]:
        """Computes a matrix-vector product between this operator and a `vector`.

        **Arguments:**

        - `vector`: Should be some PyTree of floating-point arrays, whose structure
            should match `self.in_structure()`.

        **Returns:**

        A PyTree of floating-point arrays, with structure that matches
        `self.out_structure()`.
        """

    @abc.abstractmethod
    def as_matrix(self) -> Inexact[Array, "a b"]:
        """Materialises this linear operator as a matrix.

        Note that this can be a computationally (time and/or memory) expensive
        operation, as many linear operators are defined implicitly, e.g. in terms of
        their action on a vector.

        **Arguments:** None.

        **Returns:**

        A 2-dimensional floating-point JAX array.
        """

    @abc.abstractmethod
    def transpose(self) -> "AbstractLinearOperator":
        """Transposes this linear operator.

        [`lineax.AbstractLinearOperator.T`][] gives the same operator, except that it
        may return a cheaper equivalent for a symmetric or Hermitian operator.

        **Arguments:** None.

        **Returns:**

        Another [`lineax.AbstractLinearOperator`][].
        """

    @abc.abstractmethod
    def in_structure(self) -> PyTree[jax.ShapeDtypeStruct]:
        """Returns the expected input structure of this linear operator.

        **Arguments:** None.

        **Returns:**

        A PyTree of `jax.ShapeDtypeStruct`.
        """

    @abc.abstractmethod
    def out_structure(self) -> PyTree[jax.ShapeDtypeStruct]:
        """Returns the expected output structure of this linear operator.

        **Arguments:** None.

        **Returns:**

        A PyTree of `jax.ShapeDtypeStruct`.
        """

    def in_size(self) -> int:
        """Returns the total number of scalars in the input of this linear operator.

        That is, the dimensionality of its input space.

        **Arguments:** None.

        **Returns:** An integer.
        """
        leaves = jtu.tree_leaves(self.in_structure())
        return sum(math.prod(leaf.shape) for leaf in leaves)  # pyright: ignore

    def out_size(self) -> int:
        """Returns the total number of scalars in the output of this linear operator.

        That is, the dimensionality of its output space.

        **Arguments:** None.

        **Returns:** An integer.
        """
        leaves = jtu.tree_leaves(self.out_structure())
        return sum(math.prod(leaf.shape) for leaf in leaves)  # pyright: ignore

    @property
    def T(self) -> "AbstractLinearOperator":
        """The transpose `Aᵀ` of this operator.

        Equivalent to [`lineax.AbstractLinearOperator.transpose`][], except that for a
        symmetric operator it returns `self` unchanged, and for a Hermitian operator it
        returns `lineax.conj(operator)`, which is often cheaper.
        """
        if is_symmetric(self):
            return self
        if is_hermitian(self):
            return conj(self)
        return self.transpose()

    @property
    def H(self) -> "AbstractLinearOperator":
        """The conjugate transpose (Hermitian adjoint) `Aᴴ` of this operator.

        Equivalent to `lineax.conj(operator).transpose()`, except that for a Hermitian
        operator it returns `self` unchanged.
        """
        if is_hermitian(self):
            return self
        return conj(self).T

    def __add__(self, other) -> "AbstractLinearOperator":
        # Local imports to avoid a circular dependency: `binary`/`wrapper` import
        # `base`, so the operators built here are imported lazily at call time.
        from .binary import AddLinearOperator

        if not isinstance(other, AbstractLinearOperator):
            raise ValueError("Can only add AbstractLinearOperators together.")
        return AddLinearOperator(self, other)

    def __sub__(self, other) -> "AbstractLinearOperator":
        from .binary import AddLinearOperator

        if not isinstance(other, AbstractLinearOperator):
            raise ValueError("Can only add AbstractLinearOperators together.")
        return AddLinearOperator(self, -other)

    def __mul__(self, other) -> "AbstractLinearOperator":
        from .wrapper import MulLinearOperator

        if np.ndim(other) != 0:
            raise ValueError("Can only multiply AbstractLinearOperators by scalars.")
        return MulLinearOperator(self, other)

    def __rmul__(self, other) -> "AbstractLinearOperator":
        return self * other

    def __matmul__(self, other) -> "AbstractLinearOperator":
        from .binary import ComposedLinearOperator

        if not isinstance(other, AbstractLinearOperator):
            raise ValueError("Can only compose AbstractLinearOperators together.")
        # A positive semidefinite partial isometry is an orthogonal projector, so it is
        # idempotent; a negative semidefinite one is a negated projector, and
        # `(-P) @ (-P) = P`. Only `A @ A` for the very same object is recognised:
        # comparing distinct operators' arrays would cost as much as the product.
        if other is self and is_partial_isometry(self):
            if is_positive_semidefinite(self):
                return self
            if is_negative_semidefinite(self):
                return -self
        return ComposedLinearOperator(self, other)

    def __truediv__(self, other) -> "AbstractLinearOperator":
        from .wrapper import DivLinearOperator

        if np.ndim(other) != 0:
            raise ValueError("Can only divide AbstractLinearOperators by scalars.")
        return DivLinearOperator(self, other)

    def __neg__(self) -> "AbstractLinearOperator":
        from .wrapper import NegLinearOperator

        return NegLinearOperator(self)


#
# Operations on `AbstractLinearOperator`s.
# These are done through `singledispatch` rather than as methods.
#
# If an end user ever wanted to add something analogous to
# `diagonal: AbstractLinearOperator -> Array`
# then of course they don't get to edit our base class and add overloads to all
# subclasses.
# They'd have to use `singledispatch` to get the desired behaviour. (Or maybe just
# hardcode compatibility with only some `AbstractLinearOperator` subclasses, eurgh.)
# So for consistency we do the same thing here, rather than adding privileged behaviour
# for just the operations we happen to support.
#
# (Something something Julia something something orphan problem etc.)
#


class AbstractTaggedLinearOperator(AbstractLinearOperator):
    """Abstract base class for linear operators that carry a set of tags, declaring
    properties such as symmetry or positive semidefiniteness.

    Subclass this rather than [`lineax.AbstractLinearOperator`][] when writing a custom
    operator that should take tags. The default implementations of the property checks
    (e.g. [`lineax.is_symmetric`][]) and of [`lineax.rank_range`][] then read
    `self.tags`, just as they do for [`lineax.MatrixLinearOperator`][] or
    [`lineax.FunctionLinearOperator`][]. An operator that is not an
    `AbstractTaggedLinearOperator` will be treated by the default implementations as
    having no tags, even if it has a `tags` attribute.

    !!! Example

        ```python
        class MyOperator(lx.AbstractTaggedLinearOperator):
            matrix: jax.Array
            tags: frozenset[object] = eqx.field(static=True)

            def __init__(self, matrix, tags=()):
                self.matrix = matrix
                self.tags = frozenset(tags)

            ...  # `mv`, `as_matrix`, `transpose`, `in_structure`, `out_structure`
        ```

    Tags are unchecked: you may get incorrect results elsewhere if they are wrong.
    """

    tags: eqx.AbstractVar[frozenset[object]]


def _tags(operator: AbstractLinearOperator) -> frozenset[object]:
    """The tags the default implementations see on an operator: its `tags` if it is
    an `AbstractTaggedLinearOperator`, and none otherwise.
    """
    if isinstance(operator, AbstractTaggedLinearOperator):
        return operator.tags
    return frozenset()


def _default_not_implemented(name: str, operator: AbstractLinearOperator) -> NoReturn:
    msg = f"`lineax.{name}` has not been implemented for {type(operator)}"
    if type(operator).__module__.startswith("lineax"):
        assert False, msg + ". Please file a bug against Lineax."
    else:
        raise NotImplementedError(msg)


@ft.singledispatch
def linearise(operator: AbstractLinearOperator) -> AbstractLinearOperator:
    """Linearises a linear operator. This returns another linear operator.

    Mathematically speaking this is just the identity function. And indeed most linear
    operators will be returned unchanged.

    For specifically [`lineax.JacobianLinearOperator`][], then this will cache the
    primal pass, so that it does not need to be recomputed each time. That is, it uses
    some memory to improve speed. (This is the precisely same distinction as `jax.jvp`
    versus `jax.linearize`.)

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Another linear operator. Mathematically it performs matrix-vector products
    (`operator.mv`) that produce the same results as the input `operator`.
    """
    _default_not_implemented("linearise", operator)


@ft.singledispatch
def materialise(operator: AbstractLinearOperator) -> AbstractLinearOperator:
    """Materialises a linear operator. This returns another linear operator.

    Mathematically speaking this is just the identity function. And indeed most linear
    operators will be returned unchanged.

    For specifically [`lineax.JacobianLinearOperator`][] and
    [`lineax.FunctionLinearOperator`][] then the linear operator is materialised in
    memory. That is, it becomes defined as a matrix (or pytree of arrays), rather
    than being defined only through its matrix-vector product
    ([`lineax.AbstractLinearOperator.mv`][]).

    Materialisation sometimes improves compile time or run time. It usually increases
    memory usage.

    For example:
    ```python
    large_function = ...
    operator = lx.FunctionLinearOperator(large_function, ...)

    # Option 1
    out1 = operator.mv(vector1)  # Traces and compiles `large_function`
    out2 = operator.mv(vector2)  # Traces and compiles `large_function` again!
    out3 = operator.mv(vector3)  # Traces and compiles `large_function` a third time!
    # All that compilation might lead to long compile times.
    # If `large_function` takes a long time to run, then this might also lead to long
    # run times.

    # Option 2
    operator = lx.materialise(operator)  # Traces and compiles `large_function` and
                                           # stores the result as a matrix.
    out1 = operator.mv(vector1)  # Each of these just computes a matrix-vector product
    out2 = operator.mv(vector2)  # against the stored matrix.
    out3 = operator.mv(vector3)  #
    # Now, `large_function` is only compiled once, and only ran once.
    # However, storing the matrix might take a lot of memory, and the initial
    # computation may-or-may-not take a long time to run.
    ```
    Generally speaking it is worth first setting up your problem without
    `lx.materialise`, and using it as an optional optimisation if you find that it
    helps your particular problem.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Another linear operator. Mathematically it performs matrix-vector products
    (`operator.mv`) that produce the same results as the input `operator`.
    """
    _default_not_implemented("materialise", operator)


@ft.singledispatch
def is_materialised(operator: AbstractLinearOperator) -> bool:
    """Returns whether the operator's entries are already stored in memory, so that
    [`lineax.AbstractLinearOperator.as_matrix`][] is essentially free.

    For an operator defined only through its matrix-vector product (e.g.
    [`lineax.FunctionLinearOperator`][]), `as_matrix` instead costs one `mv` per
    column. Fast paths consult this to decide between materialising an operator and
    probing it.

    This is a conservative performance hint, not a correctness property: operator
    types without a registered rule report `False`.
    """
    return False


def in_dtype(operator: AbstractLinearOperator) -> jnp.dtype:
    """The dtype of `operator`'s entries, as promoted across its input structure."""
    leaves = jtu.tree_leaves(operator.in_structure())
    with jax.numpy_dtype_promotion("standard"):
        if len(leaves) == 0:
            return jnp.dtype(default_floating_dtype())
        else:
            return jnp.result_type(*leaves)


def matmat(operator: AbstractLinearOperator, matrix: PyTree[Array]) -> PyTree[Array]:
    """Applies `operator` to every column of `matrix`.

    A "matrix" of vectors is a pytree with the structure of a vector (here
    `operator.in_structure()`), plus one trailing axis on every leaf, of the same size
    `k` on all leaves. The output is a matrix of vectors in the same sense, with the
    structure of `operator.out_structure()`.
    """
    return jax.vmap(operator.mv, in_axes=-1, out_axes=-1)(matrix)


def _any_dtype(structure: PyTree[jax.ShapeDtypeStruct], kind) -> bool:
    return any(jnp.issubdtype(s.dtype, kind) for s in jtu.tree_leaves(structure))


def maps_complex_to_real(operator: AbstractLinearOperator) -> bool:
    """Whether any part of the input is complex and any part of the output is real.

    Such an operator takes the real part of a product with a complex matrix.
    """
    return _any_dtype(operator.in_structure(), jnp.complexfloating) and _any_dtype(
        operator.out_structure(), jnp.floating
    )


def maps_real_to_complex(operator: AbstractLinearOperator) -> bool:
    """Whether any part of the input is real and any part of the output is complex."""
    return _any_dtype(operator.in_structure(), jnp.floating) and _any_dtype(
        operator.out_structure(), jnp.complexfloating
    )


# We raise an error rather than support operators from complex to real, as decided in
# https://github.com/patrick-kidger/lineax/pull/114. See also
# https://github.com/patrick-kidger/optimistix/issues/76.
split_input_help = """
For example, if all of the inputs are complex, and all of the outputs are real:
```
real = jax.eval_shape(lambda x: jax.tree.map(jnp.real, x), operator.in_structure())
real_operator = lx.FunctionLinearOperator(
    lambda x: operator.mv(jax.tree.map(jax.lax.complex, *x)), (real, real)
)
real, imag = lx.linear_solve(real_operator, vector, lx.QR()).value
solution = jax.tree.map(jax.lax.complex, real, imag)
```"""
split_output_help = """
For example, if all of the inputs are real, and all of the outputs are complex:
```
split = lambda x: (jax.tree.map(jnp.real, x), jax.tree.map(jnp.imag, x))
real_operator = lx.FunctionLinearOperator(
    lambda x: split(operator.mv(x)), operator.in_structure()
)
solution = lx.linear_solve(real_operator, split(vector), lx.QR()).value
```
Note that a solution might only exist in the least-squares sense."""


def check_has_matrix(operator: AbstractLinearOperator) -> None:
    """Raises an error if `operator` maps complex to real. This is only linear over the
    real numbers, so it is not a product with a complex matrix.
    """
    if not maps_complex_to_real(operator):
        return
    if is_diagonal(operator) and has_matching_structures(operator):
        # Each real output only depends on a real input.
        return
    raise ValueError(
        "An operator with complex inputs and real outputs cannot be represented as a "
        "matrix, as it is only linear over the real numbers. Instead, use the "
        "equivalent operator that acts on the real and imaginary parts of the input."
        + split_input_help
    )


def diagonal_via_mv(operator: AbstractLinearOperator) -> Shaped[Array, " size"]:
    """Extracts the diagonal via a single `operator.mv` against a vector of ones.

    Valid whenever `is_diagonal(operator)`.
    """
    check_has_matrix(operator)
    # Built in the trace, not under `ensure_compile_time_eval`: a concrete array above
    # `jax_embedded_constants_max_bytes` becomes a runtime argument, and XLA can then
    # no longer see that it is all ones (to fold e.g. `linear_solve`'s finiteness
    # check on it). As a traced broadcast it is free.
    basis = jtu.tree_map(lambda s: jnp.ones(s.shape, s.dtype), operator.in_structure())
    diag_as_pytree = operator.mv(basis)
    diag, _ = ravel_pytree(diag_as_pytree)
    return diag


def tridiagonal_via_coloring(operator: AbstractLinearOperator):
    """Extracts the tridiagonal bands via three `vmap`-ed `operator.mv` calls,
    according to a 3-colouring of the input.

    Valid whenever `is_tridiagonal(operator)`.
    """
    check_has_matrix(operator)
    with jax.ensure_compile_time_eval():
        flat, unravel = strip_weak_dtype(
            eqx.filter_eval_shape(ravel_pytree, operator.in_structure())
        )

        basis = jnp.zeros((3, flat.size), dtype=flat.dtype)
        for i in range(3):
            basis = basis.at[i, i::3].set(1.0)

        basis = jax.vmap(unravel)(basis)

        coloring = jnp.arange(flat.size) % 3

    compressed_as_pytree = jax.vmap(operator.mv)(basis)
    compressed_flat = jax.vmap(lambda x: ravel_pytree(x)[0])(compressed_as_pytree)

    # unique_indices propagates through linear_transpose to set unique_indices=True
    # on the scatter, allowing assignment rather than accumulation.
    rows = jnp.arange(flat.size)
    diag = compressed_flat.at[coloring, rows].get(
        wrap_negative_indices=False, unique_indices=True
    )
    lower_diag = compressed_flat.at[coloring[:-1], rows[1:]].get(
        wrap_negative_indices=False, unique_indices=True
    )
    upper_diag = compressed_flat.at[coloring[1:], rows[:-1]].get(
        wrap_negative_indices=False, unique_indices=True
    )
    return diag, lower_diag, upper_diag


@ft.singledispatch
def diagonal(operator: AbstractLinearOperator) -> Shaped[Array, " size"]:
    """Extracts the diagonal from a linear operator, and returns a vector.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    A rank-1 JAX array. (That is, it has shape `(a,)` for some integer `a`.)

    For most operators this is just `jnp.diag(operator.as_matrix())`. Some operators
    (e.g. [`lineax.DiagonalLinearOperator`][]) can have more efficient
    implementations. If you don't know what kind of operator you might have, then this
    function ensures that you always get the most efficient implementation.
    """
    if has_unit_diagonal(operator):
        size = min(operator.in_size(), operator.out_size())
        return jnp.ones(size, dtype=in_dtype(operator))
    if is_diagonal(operator):
        return diagonal_via_mv(operator)
    return jnp.diag(operator.as_matrix())


def trace(operator: AbstractLinearOperator) -> Scalar:
    """Computes the trace of a linear operator.

    Shorthand for `jnp.sum(diagonal(operator))`, not a singledispatch function. We
    don't attempt special handling of constant diagonal operators here and instead
    defer to XLA to recognise the broadcast followed by a reduction.
    """
    return jnp.sum(diagonal(operator))


@ft.singledispatch
def tridiagonal(
    operator: AbstractLinearOperator,
) -> tuple[
    Shaped[Array, " size"],
    Shaped[Array, " max(size-1,0)"],
    Shaped[Array, " max(size-1,0)"],
]:
    """Extracts the diagonal, lower diagonal, and upper diagonal, from a linear
    operator. Returns three vectors.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    A 3-tuple, consisting of:

    - The diagonal of the matrix, represented as a vector.
    - The lower diagonal of the matrix, represented as a vector.
    - The upper diagonal of the matrix, represented as a vector.

    If the diagonal has shape `(a,)` then the lower and upper diagonals will have shape
    `(a - 1,)` (or `(0,)` if `a` is zero).

    For most operators these are computed by materialising the array and then extracting
    the relevant elements, e.g. getting the main diagonal via
    `jnp.diag(operator.as_matrix())`. Some operators (e.g.
    [`lineax.TridiagonalLinearOperator`][]) can have more efficient implementations.
    If you don't know what kind of operator you might have, then this function ensures
    that you always get the most efficient implementation.
    """
    if is_tridiagonal(operator):
        return tridiagonal_via_coloring(operator)
    matrix = operator.as_matrix()
    assert matrix.ndim == 2
    main_diagonal = jnp.diagonal(matrix, offset=0)
    upper_diagonal = jnp.diagonal(matrix, offset=1)
    lower_diagonal = jnp.diagonal(matrix, offset=-1)
    return main_diagonal, lower_diagonal, upper_diagonal


def has_matching_structures(operator) -> bool:
    """Check if an operator's input and output structures (shapes and dtypes) match.

    A diagonal operator is symmetric only when this holds: e.g. a reshaping
    `IdentityLinearOperator` is diagonal (as a matrix acting on flattened inputs) but
    is not equal to its transpose, which maps between the structures the other way.
    """
    return structure_equal(operator.in_structure(), operator.out_structure())


def has_real_dtype(operator) -> bool:
    """Check if all dtypes in an operator's structure are real (not complex)."""
    leaves = jtu.tree_leaves((operator.in_structure(), operator.out_structure()))
    dtype = jnp.result_type(*leaves)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        return False
    elif jnp.issubdtype(dtype, jnp.floating):
        return True
    else:
        assert False, (
            "Only `jnp.floating` and `jnp.complexfloating` dtypes are understood."
        )


@ft.singledispatch
def first_column(operator: AbstractLinearOperator) -> Shaped[Array, " size"]:
    """Extracts the first column from a linear operator, and returns a vector.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    A rank-1 JAX array. (That is, it has shape `(a,)` for some integer `a`.)

    For most operators this is just `operator.mv(e_0)`, for `e_0` the first basis
    vector. Some operators (e.g. [`lineax.CirculantLinearOperator`][]) can have more
    efficient implementations. If you don't know what kind of operator you might have,
    then this function ensures that you always get the most efficient implementation.
    """
    check_has_matrix(operator)
    # The default for unregistered types: the matvec is a correct answer for any
    # operator.
    with jax.ensure_compile_time_eval():
        flat, unravel = strip_weak_dtype(
            eqx.filter_eval_shape(ravel_pytree, operator.in_structure())
        )
    # Built in the trace, as in `diagonal_via_mv`: a concrete basis vector would be
    # passed in as a runtime argument rather than generated in place.
    basis = unravel(jnp.zeros(flat.size, flat.dtype).at[0].set(1))
    return ravel_pytree(operator.mv(basis))[0]


@ft.singledispatch
def is_symmetric(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is marked as symmetric.

    See [the documentation on linear operator tags](../api/tags.md) for more
    information.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False.`
    """
    tags = _tags(operator)
    if symmetric_tag in tags:
        return True
    # A reshaping diagonal operator differs from its transpose
    if diagonal_tag in tags and has_matching_structures(operator):
        return True
    # Semidefinite/Hermitian imply A = A^T only for real dtypes. Semidefiniteness goes
    # via `is_semidefinite` so that a registered sign check (not just a tag) counts.
    # This keeps the defaults acyclic: `is_hermitian` -> `is_symmetric` ->
    # `is_semidefinite` -> `is_{positive,negative}_semidefinite`, never back up.
    if hermitian_tag in tags or is_semidefinite(operator):
        return has_real_dtype(operator)
    return False


@ft.singledispatch
def is_hermitian(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is marked as Hermitian (self-adjoint).

    See [the documentation on linear operator tags](../api/tags.md) for more
    information.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False.`
    """
    # Default for operators that don't register `is_hermitian` explicitly: an explicit
    # tag, or else derived from the other property checks (which a custom operator may
    # register even if it predates `is_hermitian`).
    # (`is_semidefinite` subsumes `is_positive_semidefinite`/`is_negative_semidefinite`)
    if hermitian_tag in _tags(operator):
        return True
    if is_semidefinite(operator):
        return True
    if is_symmetric(operator) and has_real_dtype(operator):
        return True
    return False


@ft.singledispatch
def is_diagonal(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is marked as diagonal.

    See [the documentation on linear operator tags](../api/tags.md) for more
    information.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False.`
    """
    # A 1x1 operator is diagonal
    return diagonal_tag in _tags(operator) or (
        operator.in_size() == 1 and operator.out_size() == 1
    )


@ft.singledispatch
def is_tridiagonal(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is marked as tridiagonal.

    See [the documentation on linear operator tags](../api/tags.md) for more
    information.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False.`
    """
    return tridiagonal_tag in _tags(operator) or is_diagonal(operator)


@ft.singledispatch
def has_unit_diagonal(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is marked as having unit diagonal.

    See [the documentation on linear operator tags](../api/tags.md) for more
    information.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False.`
    """
    return unit_diagonal_tag in _tags(operator)


@ft.singledispatch
def is_lower_triangular(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is marked as lower triangular.

    See [the documentation on linear operator tags](../api/tags.md) for more
    information.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False.`
    """
    # A diagonal operator is both lower and upper triangular.
    return lower_triangular_tag in _tags(operator) or is_diagonal(operator)


@ft.singledispatch
def is_upper_triangular(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is marked as upper triangular.

    See [the documentation on linear operator tags](../api/tags.md) for more
    information.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False.`
    """
    # A diagonal operator is both lower and upper triangular.
    return upper_triangular_tag in _tags(operator) or is_diagonal(operator)


@ft.singledispatch
def is_circulant(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is marked as circulant.

    See [the documentation on linear operator tags](../api/tags.md) for more
    information.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False.`
    """
    return circulant_tag in _tags(operator)


@ft.singledispatch
def is_positive_semidefinite(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is marked as positive semidefinite.

    See [the documentation on linear operator tags](../api/tags.md) for more
    information.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False.`
    """
    return positive_semidefinite_tag in _tags(operator)


@ft.singledispatch
def is_negative_semidefinite(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is marked as negative semidefinite.

    See [the documentation on linear operator tags](../api/tags.md) for more
    information.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False.`
    """
    return negative_semidefinite_tag in _tags(operator)


@ft.singledispatch
def is_semidefinite(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is marked as (positive or negative) semidefinite,
    without necessarily knowing which sign it is.

    See [`lineax.semidefinite_tag`][] and
    [the documentation on linear operator tags](../api/tags.md) for more information.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False.`
    """
    # Default for operators that don't register `is_semidefinite` explicitly: an
    # explicit tag, or else a known sign, which always implies the weaker,
    # sign-agnostic property.
    if semidefinite_tag in _tags(operator):
        return True
    return is_positive_semidefinite(operator) or is_negative_semidefinite(operator)


@ft.singledispatch
def conj(operator: AbstractLinearOperator) -> AbstractLinearOperator:
    """Elementwise conjugate of a linear operator. This returns another linear operator.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Another linear operator.
    """
    _default_not_implemented("conj", operator)


# rank_range


@ft.singledispatch
def rank_range(operator: AbstractLinearOperator) -> tuple[int, int]:
    """Returns the tightest known bounds `(lo, hi)` on the rank of the linear operator,
    i.e. `lo <= rank(operator) <= hi`.

    The bounds are inferred from:

    - Shape: `0 <= rank <= min(out_size, in_size)`
    - Structure: a triangular operator with a unit diagonal has full rank.
    - User-provided tags: i.e. [`lineax.RankRangeTag`][], as constructed by
        [`lineax.MaxRankTag`][], [`lineax.MinRankTag`][], [`lineax.RankTag`][] and
        [`lineax.full_rank_tag`][]. Multiple rank tags on one operator combine into the
        tightest range they imply.
    - Transposition and inversion, which preserve the rank.
    - Composition rules:
        - `A @ B`: `hi = min(hi_A, hi_B)` and, by Sylvester's rank inequality,
            `lo = max(0, lo_A + lo_B - k)`, where `k` is the inner dimension.
        - `A + B`: `hi = min(hi_A + hi_B, in_size, out_size)` and
            `lo = min(lo_A, lo_B, max(0, lo_A - hi_B, lo_B - hi_A))`. The last term is
            the reverse triangle inequality for rank; the `min` with `lo_A` and `lo_B`
            keeps the bound valid at finite `rcond` whichever operand dominates in
            magnitude.

    !!! Example

        ```python
        k, n = 5, 100
        U = lx.MatrixLinearOperator(jax.random.normal(key1, (n, k)), lx.full_rank_tag)
        Vt = lx.MatrixLinearOperator(jax.random.normal(key2, (k, n)), lx.MinRankTag(k))

        assert lx.rank_range(U @ Vt) == (k, k)   # Sylvester: k + k - k <= rank <= k
        assert lx.rank_range(U.T) == (k, k)      # transposition preserves rank
        ```

    A custom `rank_range` dispatch should derive what bounds `lo` and `hi` it can and
    return `lineax.internal.resolve_rank_range(operator, lo, hi)`, which applies the
    operator's rank tags (handling their `None` bounds) and its structure.

    See also [`lineax.max_rank`][], [`lineax.min_rank`][] and
    [`lineax.is_full_rank`][], which are convenience wrappers around this function.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    A 2-tuple `(lo, hi)` of plain Python `int`s (never JAX tracers), suitable for use
    in solver-dispatch control flow, satisfying
    `0 <= lo <= hi <= min(out_size, in_size)`. `hi` is `0` for known zero operators
    (e.g. multiplication by a static zero scalar).

    **Raises:**

    A `ValueError` if the operator's rank tags, or its structure, require a rank that
    cannot be met: above its size, or above an upper bound from a tag or from
    composition.
    """
    return resolve_rank_range(operator)


def resolve_rank_range(
    operator: AbstractLinearOperator, lo: int = 0, hi: int | None = None
) -> tuple[int, int]:
    """Narrows the bounds `[lo, hi]` known on the rank of `operator` by its rank tags
    and its structure.

    This is for custom operator types that register their own [`lineax.rank_range`][]
    dispatch: it should derive what bounds it can from the operator itself (e.g. the
    rank range of an operator it wraps) and return
    `lineax.internal.resolve_rank_range(operator, lo, hi)`, so that the operator's
    tags and structure count as they do for any other operator. Operators without a
    dispatch of their own get this from the default `rank_range`. It applies:

    - The [`lineax.RankRangeTag`][]s in the operator's tags, if it is a
        [`lineax.AbstractTaggedLinearOperator`][],
        with `None` bounds resolved to `min(operator.in_size(), operator.out_size())`.
    - Its structure: an operator that has a unit diagonal
        ([`lineax.has_unit_diagonal`][]) and is triangular
        ([`lineax.is_lower_triangular`][] or [`lineax.is_upper_triangular`][]) has full
        rank.

    !!! Example

        ```python
        @lx.rank_range.register(MyOperator)
        def _(operator):
            # The product `u @ v` of an (n, k) and a (k, n) matrix cannot have a rank
            # above k.
            k = operator.u.shape[1]
            return lx.internal.resolve_rank_range(operator, 0, k)
        ```

    **Arguments:**

    - `operator`: a linear operator.
    - `lo`, `hi`: the bounds on its rank known without its tags and structure, with
        `0 <= lo <= hi`. `hi=None` means the bound given by its shape,
        `min(operator.in_size(), operator.out_size())`, and a larger `hi` is capped at
        that.

    **Returns:**

    The narrowed range `(lo, hi)`, as plain Python `int`s.

    **Raises:**

    A `ValueError` if the tags or the structure require a rank that cannot be met:
    above the operator's size, or above an upper bound from a tag or from `hi`.
    """
    dim_bound = min(operator.out_size(), operator.in_size())
    if hi is None:
        hi = dim_bound
    known = (lo, hi)
    rank_tags = [tag for tag in _tags(operator) if isinstance(tag, RankRangeTag)]
    for tag in rank_tags:
        lo = max(lo, dim_bound if tag.lo is None else tag.lo)
        if tag.hi is not None:
            hi = min(hi, tag.hi)
    # A tag's upper bound may exceed the size, e.g. `MaxRankTag(20)` on a 6x6 operator.
    # Unlike a lower bound above the size, that is still true (just not tight), so cap
    # it rather than raise.
    hi = min(hi, dim_bound)
    if lo > hi:
        shape = (operator.out_size(), operator.in_size())
        raise ValueError(
            f"The rank tags {sorted(map(repr, rank_tags))} cannot be met by an "
            f"operator of shape {shape} whose rank is otherwise known to lie in "
            f"{list(known)}: together they require rank at least {lo} but at most "
            f"{hi}."
        )
    # A triangular operator is square, and with a unit diagonal its determinant is one.
    if has_unit_diagonal(operator) and (
        is_lower_triangular(operator) or is_upper_triangular(operator)
    ):
        if hi < dim_bound:
            raise ValueError(
                "A triangular operator with a unit diagonal must have full rank "
                f"{dim_bound}, which cannot be met by an operator whose rank is "
                f"otherwise known to be at most {hi}."
            )
        lo = dim_bound
    return lo, hi


def max_rank(operator: AbstractLinearOperator) -> int:
    """Returns the maximum possible rank of the linear operator. This is the upper
    bound returned by [`lineax.rank_range`][].

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    A non-negative plain Python `int` (never a JAX tracer). This is `0` for known zero
    operators (e.g. multiplication by a static zero scalar).
    """
    return rank_range(operator)[1]


def min_rank(operator: AbstractLinearOperator) -> int:
    """Returns a guaranteed lower bound on the rank of the linear operator. This is the
    lower bound returned by [`lineax.rank_range`][].

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    A non-negative plain Python `int` (never a JAX tracer).
    """
    return rank_range(operator)[0]


def is_full_rank(operator: AbstractLinearOperator) -> bool:
    """Returns whether the linear operator is statically known to be full rank, i.e.
    whether `min_rank(operator) == min(operator.in_size(), operator.out_size())`.

    `False` means only that full rank is not *known*, not that the operator is
    rank-deficient.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    A plain Python `bool`.
    """
    return min_rank(operator) == min(operator.in_size(), operator.out_size())


# All public API operators use default rank_range except for IdentityLinearOperator
# (always full rank) and TaggedLinearOperator


@ft.singledispatch
def is_partial_isometry(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is marked as a partial isometry, i.e. whether its
    nonzero singular values are all equal to one.

    See [`lineax.partial_isometry_tag`][] and
    [the documentation on linear operator tags](../api/tags.md) for more information.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False.`
    """
    return partial_isometry_tag in _tags(operator)


def is_unitary(operator: AbstractLinearOperator) -> bool:
    """Returns whether an operator is known to be unitary (orthogonal, if real), i.e.
    whether it is both a partial isometry ([`lineax.is_partial_isometry`][]) and full
    rank ([`lineax.is_full_rank`][]). This is what [`lineax.unitary_tag`][] declares.

    This deliberately does not check that the operator is square, so that it also
    covers rectangular matrices with orthonormal columns or rows, rather than needing
    the more verbose name "semi-unitary". Check `operator.in_size() ==
    operator.out_size()` as well if squareness matters.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    Either `True` or `False`.
    """
    return is_partial_isometry(operator) and is_full_rank(operator)


# The core operators use the default `is_partial_isometry`; IdentityLinearOperator, the
# wrappers and the compositions register their own.


def has_adjoint_pseudoinverse(operator: AbstractLinearOperator) -> bool:
    """Whether the pseudoinverse of `operator` is known to be its conjugate transpose.

    This is true of any partial isometry, unless it maps real to complex (or vice
    versa), as the tag then describes its matrix. If the matrix has orthonormal columns
    then the operator preserves the norm of real vectors, so it is still true. But it
    need not be if the matrix is wide, e.g. for a real FFT.
    """
    if not is_partial_isometry(operator):
        return False
    if maps_real_to_complex(operator) and min_rank(operator) < operator.in_size():
        return False
    if maps_complex_to_real(operator) and min_rank(operator) < operator.out_size():
        return False
    return True


@ft.singledispatch
def split_sum(
    operator: AbstractLinearOperator,
) -> tuple[AbstractLinearOperator, ...] | None:
    """Splits a linear operator into the operators it is a sum of, one level deep.

    For example, `split_sum(A + B)` is `(A, B)`, and `split_sum(2 * (A + B))` is
    `(2 * A, 2 * B)`. This is used by [`lineax.partition`][], which calls it
    recursively.

    To let [`lineax.partition`][] look inside a custom linear operator, register a rule
    for it with `split_sum.register`. The returned operators must sum to exactly
    `operator`, and have its input and output structures. They should not carry tags
    that only hold for the sum: for example, a positive semidefinite sum may have
    indefinite summands. They should also not be any more expensive to apply than
    `operator` itself, which is why `A @ (B + C)` is not split.

    **Arguments:**

    - `operator`: a linear operator.

    **Returns:**

    A tuple of at least two linear operators that sum to `operator`, or `None` if
    `operator` is not known to be a sum. (A wrapper can return the summands of the
    operator it wraps, as is done for [`lineax.TaggedLinearOperator`][].)
    """
    # Unlike most of the functions here, this deliberately does not raise for
    # unregistered types: treating an operator as not a sum is always correct, so
    # third-party operators work without registering anything.
    del operator
    return None


def _partition_summands(
    operator: AbstractLinearOperator,
    filter_fn: Callable[[AbstractLinearOperator], bool],
    preserve_fn: Callable[[AbstractLinearOperator], bool] | None,
) -> tuple[list[AbstractLinearOperator], list[AbstractLinearOperator]]:
    # `filter_fn` takes priority: an operator satisfying both goes into `matching`.
    if filter_fn(operator):
        return [operator], []
    summands = split_sum(operator)
    if summands is None:
        return [], [operator]
    if len(summands) < 2:
        # `(operator,)` would recurse forever, and `()` would make it disappear.
        raise ValueError(
            "`lineax.split_sum` must return at least two summands, or `None` if the "
            f"operator is not a sum, but returned {len(summands)} for a "
            f"{type(operator).__name__}."
        )
    # Recursing on each summand also re-checks `filter_fn` after scaling, as a scaled
    # summand like `-A` is itself a summand here. (Scaling need not preserve the
    # property: if `A` is positive semidefinite then `-A` is not.)
    matching, rest = [], []
    for summand in summands:
        summand_matching, summand_rest = _partition_summands(
            summand, filter_fn, preserve_fn
        )
        matching.extend(summand_matching)
        rest.extend(summand_rest)
    if not matching:
        # Nothing to split off, so keep the operator whole: rebuilding it from its
        # summands would drop its tags, and cost time for a large sum.
        return [], [operator]
    if preserve_fn is not None and rest and preserve_fn(operator):
        # Don't split an operator satisfying `preserve_fn` if what it would leave in
        # `rest` doesn't. The sum is checked, rather than each summand, as
        # `preserve_fn` need not be preserved by addition (e.g. a bound on the rank).
        rest_sum = _sum(rest)
        assert rest_sum is not None
        if not preserve_fn(rest_sum):
            return [], [operator]
    return matching, rest


def _sum(operators: list[AbstractLinearOperator]) -> AbstractLinearOperator | None:
    if not operators:
        return None
    if len(operators) == 1:
        return operators[0]
    # Pairwise, so that the depth of the sum grows only logarithmically with the
    # number of summands. (A chain of them can exceed the recursion limit of the
    # functions that walk it.)
    half = len(operators) // 2
    left = _sum(operators[:half])
    right = _sum(operators[half:])
    assert left is not None and right is not None
    return left + right


def partition(
    operator: AbstractLinearOperator,
    filter_fn: Callable[[AbstractLinearOperator], bool],
    preserve_fn: Callable[[AbstractLinearOperator], bool] | None = None,
) -> tuple[AbstractLinearOperator | None, AbstractLinearOperator | None]:
    """Splits a linear operator into a sum of two: the part that satisfies a filter,
    and the rest. This is analogous to `equinox.partition`, with the two parts adding
    up to the operator rather than combining into a PyTree.

    For example, `partition(A + D + B, lineax.is_diagonal)` with `D` a
    [`lineax.DiagonalLinearOperator`][] (and `A`, `B` not diagonal) returns `D` and
    `A + B`.

    A second function, `preserve_fn`, protects a property of the rest. For example, with
    `K = TaggedLinearOperator(K1 + 1e-6 * I, positive_semidefinite_tag)` and `K1`
    untagged, `partition(K + D, lineax.is_diagonal, lineax.is_positive_semidefinite)`
    returns `D` and `K`, keeping the jitter `1e-6 * I` inside `K`: splitting it off
    would leave `K1`, which is not known to be positive semidefinite.

    Only the structure of the operator is inspected: it is looked inside through sums
    (`A + B`, `A - B`), scalings (`2 * A`, `A / 2`, `-A`) and
    [`lineax.TaggedLinearOperator`][], and through any custom operator for which
    [`lineax.split_sum`][] is registered. Summands hidden inside any other operator,
    e.g. a [`lineax.FunctionLinearOperator`][], are not found.

    !!! info

        Tags are dropped from a [`lineax.TaggedLinearOperator`][] when the sum inside
        it is split, as they need not hold for its summands: for example, a positive
        semidefinite sum may have indefinite summands. Operators that are not split,
        including sums with no summands satisfying `filter_fn`, are returned
        unchanged, with their tags.

    **Arguments:**

    - `operator`: a linear operator.
    - `filter_fn`: a function taking a linear operator and returning a Python `bool`,
        for example [`lineax.is_diagonal`][]. It must be preserved by addition: if two
        operators satisfy it, then so must their sum. This holds for the structural
        checks such as [`lineax.is_diagonal`][], [`lineax.is_tridiagonal`][],
        [`lineax.is_circulant`][], [`lineax.is_symmetric`][] and
        [`lineax.is_positive_semidefinite`][], but not for e.g.
        `lambda op: lineax.is_diagonal(op) or lineax.is_circulant(op)`.
    - `preserve_fn`: optionally, another such function, for a property that splitting
        should not give up. A summand that satisfies `preserve_fn` is only split if the
        part of it left in `rest` satisfies `preserve_fn` too: otherwise it is kept
        whole, including any summands inside it that satisfy `filter_fn`. So if
        `operator` satisfies `preserve_fn`, then so does `rest` (unless it is `None`).
        Otherwise `rest` may not, and this is not an error: check `preserve_fn(rest)`
        if you need it. A summand satisfying both functions goes into `matching`.
        Unlike `filter_fn`, this need not be preserved by addition. For example, with
        `L = TaggedLinearOperator(MatrixLinearOperator(M) + E, MaxRankTag(r))` for a
        dense `M` and a diagonal `E`,
        `partition(T + L, lineax.is_tridiagonal, lambda op: lineax.max_rank(op) < k)`
        (with `r < k`) returns a tridiagonal `T` and the low-rank `L`, for a
        Woodbury-style solve. Without `preserve_fn`, `E` would be split off into the
        tridiagonal part, leaving `M`, which is not known to be low-rank.

    **Returns:**

    A 2-tuple of `(matching, rest)`, with `operator = matching + rest`, where
    `matching` satisfies `filter_fn`. Each is either a linear operator with the same
    input and output structures as `operator`, or `None` if it would be zero (there
    are no such summands). So recombining them needs a branch for `None`: `None + rest`
    raises a `TypeError`.

    **Raises:**

    A `ValueError` if the summands satisfying `filter_fn` add up to an operator that
    does not, i.e. if `filter_fn` is not preserved by addition.
    """
    matching, rest = _partition_summands(operator, filter_fn, preserve_fn)
    matching_sum = _sum(matching)
    if matching_sum is not None and not filter_fn(matching_sum):
        raise ValueError(
            "`lineax.partition`: the summands satisfying `filter_fn` add up to an "
            "operator that does not satisfy it, so `filter_fn` is not preserved by "
            "addition. (For example, the sum of a diagonal and a circulant operator "
            "is neither.) Partition by one property at a time instead."
        )
    return matching_sum, _sum(rest)
