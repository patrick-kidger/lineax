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
from typing import cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lineax as lx
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from lineax._operator.base import (
    diagonal_via_mv,
    is_materialised,
    tridiagonal_via_coloring,
)
from lineax._operator.wrapper import TangentLinearOperator
from lineax._tags import invert_tags, tags_from_checks

from .helpers import (
    count_flops,
    make_circulant_operator,
    make_function_operator,
    make_identity_operator,
    make_jacrev_operator,
    make_matrix_operator,
    make_operators,
    make_tridiagonal_operator,
    make_trivial_diagonal_operator,
    tree_allclose,
)


# Custom operators (issue #248). An operator type that registers none of the property
# checks behaves like a `FunctionLinearOperator` with the same tags; the core operators
# exercise those defaults with tags, so these tests cover what only a third-party
# operator does: not being an `AbstractTaggedLinearOperator` (so the defaults see no
# tags), being a custom `AbstractTaggedLinearOperator`, and registering only some
# checks.
# Adapted from #271.
class _CustomMatrixOperator(lx.AbstractLinearOperator):
    matrix: jax.Array

    def mv(self, vector):
        return self.matrix @ vector

    def as_matrix(self):
        return self.matrix

    def transpose(self):
        return _CustomMatrixOperator(self.matrix.T)

    def in_structure(self):
        return jax.ShapeDtypeStruct((self.matrix.shape[1],), self.matrix.dtype)

    def out_structure(self):
        return jax.ShapeDtypeStruct((self.matrix.shape[0],), self.matrix.dtype)


class _PositiveSemidefiniteOperator(_CustomMatrixOperator):
    pass


@lx.is_positive_semidefinite.register(_PositiveSemidefiniteOperator)
def _(_operator):
    return True


def test_custom_operator_unregistered():
    matrix = jnp.array([[4.0, 1.0, 9.0], [2.0, 5.0, 1.0], [7.0, 3.0, 6.0]])
    operator = _CustomMatrixOperator(matrix)
    checks = (
        lx.is_symmetric,
        lx.is_hermitian,
        lx.is_diagonal,
        lx.is_tridiagonal,
        lx.is_circulant,
        lx.has_unit_diagonal,
        lx.is_lower_triangular,
        lx.is_upper_triangular,
        lx.is_positive_semidefinite,
        lx.is_negative_semidefinite,
        lx.is_semidefinite,
    )
    for check in checks:
        assert check(operator) is False
    solver = lx.AutoLinearSolver(well_posed=True)
    assert isinstance(solver.select_solver(operator), lx.LU)
    expected = jnp.array([1.0, 2.0, 3.0])
    assert tree_allclose(lx.linear_solve(operator, matrix @ expected).value, expected)
    assert tree_allclose(lx.diagonal(operator), jnp.diag(matrix))
    main, lower, upper = lx.tridiagonal(operator)
    assert tree_allclose(main, jnp.diagonal(matrix))
    assert tree_allclose(lower, jnp.diagonal(matrix, offset=-1))
    assert tree_allclose(upper, jnp.diagonal(matrix, offset=1))

    # As for `FunctionLinearOperator`, a 1x1 operator is diagonal (and so tridiagonal)
    # whatever its value, which dispatches to `Diagonal` and so needs `diagonal` to
    # fall back too. Symmetry is not inferred from size.
    scalar = _CustomMatrixOperator(jnp.array([[4.0]]))
    assert lx.is_diagonal(scalar) is True
    assert lx.is_tridiagonal(scalar) is True
    assert lx.is_symmetric(scalar) is False
    assert isinstance(solver.select_solver(scalar), lx.Diagonal)
    assert tree_allclose(
        lx.linear_solve(scalar, jnp.array([2.0])).value, jnp.array([0.5])
    )


class _CustomTaggedMatrixOperator(lx.AbstractTaggedLinearOperator):
    matrix: jax.Array
    tags: frozenset[object] = eqx.field(static=True)

    def __init__(self, matrix: jax.Array, tags: frozenset[object]):
        self.matrix = matrix
        self.tags = tags

    def mv(self, vector):
        return self.matrix @ vector

    def as_matrix(self):
        return self.matrix

    def transpose(self):
        return _CustomTaggedMatrixOperator(self.matrix.T, lx.transpose_tags(self.tags))

    def in_structure(self):
        return jax.ShapeDtypeStruct((self.matrix.shape[1],), self.matrix.dtype)

    def out_structure(self):
        return jax.ShapeDtypeStruct((self.matrix.shape[0],), self.matrix.dtype)


def test_custom_operator_tagged():
    matrix = jnp.array([[3.0, 1.0], [1.0, 2.0]])
    operator = _CustomTaggedMatrixOperator(
        matrix, frozenset([lx.positive_semidefinite_tag, lx.symmetric_tag])
    )
    assert lx.is_positive_semidefinite(operator) is True
    assert lx.is_hermitian(operator) is True
    assert lx.is_symmetric(operator) is True
    assert lx.is_diagonal(operator) is False
    solver = lx.AutoLinearSolver(well_posed=True)
    assert isinstance(solver.select_solver(operator), lx.Cholesky)

    lower = _CustomTaggedMatrixOperator(
        jnp.array([[1.0, 0.0], [2.0, 1.0]]),
        frozenset([lx.lower_triangular_tag, lx.unit_diagonal_tag]),
    )
    assert lx.rank_range(lower) == (2, 2)
    assert lx.rank_range(
        _CustomTaggedMatrixOperator(matrix, frozenset([lx.MaxRankTag(1)]))
    ) == (0, 1)

    # A `tags` attribute on an operator that is not an `AbstractTaggedLinearOperator`
    # is invisible to the default implementations.
    class _Untagged(_CustomMatrixOperator):
        tags: frozenset[object] = eqx.field(static=True, default=frozenset())

    untagged = _Untagged(matrix, frozenset([lx.symmetric_tag]))
    assert lx.is_symmetric(untagged) is False


def test_custom_operator_registered():
    # Registering only `is_positive_semidefinite` still implies the derived checks.
    operator = _PositiveSemidefiniteOperator(jnp.array([[3.0, 1.0], [1.0, 2.0]]))
    assert lx.is_positive_semidefinite(operator) is True
    assert lx.is_semidefinite(operator) is True
    assert lx.is_hermitian(operator) is True
    # Real and Hermitian, so symmetric too.
    assert lx.is_symmetric(operator) is True
    solver = lx.AutoLinearSolver(well_posed=True)
    assert isinstance(solver.select_solver(operator), lx.Cholesky)

    with pytest.raises(ValueError, match="must have matching input and output"):
        _PositiveSemidefiniteOperator(jnp.ones((2, 3)))


def _square_matrix_and_tags(make_operator, getkey, dtype, size=3):
    if (
        make_operator is make_trivial_diagonal_operator
        or make_operator is make_identity_operator
    ):
        matrix = jnp.eye(size, dtype=dtype)
        tags = lx.diagonal_tag
    elif make_operator is make_tridiagonal_operator:
        matrix = jnp.eye(size, dtype=dtype)
        tags = lx.tridiagonal_tag
    elif make_operator is make_circulant_operator:
        column = jr.normal(getkey(), (size,), dtype=dtype)
        i, j = jnp.ogrid[:size, :size]
        matrix = column[(i - j) % size]
        tags = lx.circulant_tag
    else:
        matrix = jr.normal(getkey(), (size, size), dtype=dtype)
        tags = ()
    return matrix, tags


@pytest.mark.parametrize("make_operator", make_operators)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_ops(make_operator, getkey, dtype):
    matrix, tags = _square_matrix_and_tags(make_operator, getkey, dtype)
    if make_operator is make_jacrev_operator and dtype is jnp.complex128:
        # JacobianLinearOperator does not support complex dtypes when jac="bwd"
        return
    matrix1 = make_operator(getkey, matrix, tags)
    matrix2 = lx.MatrixLinearOperator(jr.normal(getkey(), (3, 3), dtype=dtype))
    scalar = jr.normal(getkey(), (), dtype=dtype)
    add = matrix1 + matrix2
    composed = matrix1 @ matrix2
    mul = matrix1 * scalar
    rmul = cast(lx.AbstractLinearOperator, scalar * matrix1)
    div = matrix1 / scalar
    vec = jr.normal(getkey(), (3,), dtype=dtype)

    assert tree_allclose(matrix1.mv(vec) + matrix2.mv(vec), add.mv(vec))
    assert tree_allclose(matrix1.mv(matrix2.mv(vec)), composed.mv(vec))
    scalar_matvec = scalar * matrix1.mv(vec)
    assert tree_allclose(scalar_matvec, mul.mv(vec))
    assert tree_allclose(scalar_matvec, rmul.mv(vec))
    assert tree_allclose(matrix1.mv(vec) / scalar, div.mv(vec))

    add_matrix = matrix1.as_matrix() + matrix2.as_matrix()
    composed_matrix = matrix1.as_matrix() @ matrix2.as_matrix()
    mul_matrix = scalar * matrix1.as_matrix()
    div_matrix = matrix1.as_matrix() / scalar
    assert tree_allclose(add_matrix, add.as_matrix())
    assert tree_allclose(composed_matrix, composed.as_matrix())
    assert tree_allclose(mul_matrix, mul.as_matrix())
    assert tree_allclose(mul_matrix, rmul.as_matrix())
    assert tree_allclose(div_matrix, div.as_matrix())

    assert tree_allclose(add_matrix.T, add.T.as_matrix())
    assert tree_allclose(composed_matrix.T, composed.T.as_matrix())
    assert tree_allclose(mul_matrix.T, mul.T.as_matrix())
    assert tree_allclose(mul_matrix.T, rmul.T.as_matrix())
    assert tree_allclose(div_matrix.T, div.T.as_matrix())


@pytest.mark.parametrize("make_operator", make_operators)
def test_structures_vector(make_operator, getkey):
    if (
        make_operator is make_trivial_diagonal_operator
        or make_operator is make_identity_operator
    ):
        matrix = jnp.eye(4)
        tags = lx.diagonal_tag
        in_size = out_size = 4
    elif make_operator is make_tridiagonal_operator:
        matrix = jnp.eye(4)
        tags = lx.tridiagonal_tag
        in_size = out_size = 4
    elif make_operator is make_circulant_operator:
        column = jr.normal(getkey(), (4,))
        i, j = jnp.ogrid[:4, :4]
        matrix = column[(i - j) % 4]
        tags = lx.circulant_tag
        in_size = out_size = 4
    else:
        matrix = jr.normal(getkey(), (3, 5))
        tags = ()
        in_size = 5
        out_size = 3
    operator = make_operator(getkey, matrix, tags)
    in_structure = jax.ShapeDtypeStruct((in_size,), jnp.float64)
    out_structure = jax.ShapeDtypeStruct((out_size,), jnp.float64)
    assert tree_allclose(in_structure, operator.in_structure())
    assert tree_allclose(out_structure, operator.out_structure())


def _setup(getkey, matrix, tag: object | frozenset[object] = frozenset()):
    for make_operator in make_operators:
        if make_operator is make_trivial_diagonal_operator and tag != lx.diagonal_tag:
            continue
        if make_operator is make_tridiagonal_operator and tag not in (
            lx.tridiagonal_tag,
            lx.diagonal_tag,
            lx.symmetric_tag,
        ):
            continue
        if make_operator is make_circulant_operator and tag is not lx.circulant_tag:
            continue
        if make_operator is make_identity_operator and tag not in (
            lx.tridiagonal_tag,
            lx.diagonal_tag,
            lx.symmetric_tag,
        ):
            continue
        operator = make_operator(getkey, matrix, tag)
        yield operator


def _assert_except_diag(cond_fun, operators, flip_cond):
    if flip_cond:
        _cond_fun = cond_fun
        cond_fun = lambda x: not _cond_fun(x)
    for operator in operators:
        jitted_identity = eqx.filter_jit(lambda x: x)
        if isinstance(operator, lx.DiagonalLinearOperator):
            assert not cond_fun(operator)
            assert not cond_fun(jitted_identity(operator))
        else:
            assert cond_fun(operator)
            assert cond_fun(jitted_identity(operator))


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_linearise(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    operators = list(_setup(getkey, matrix))
    vec = jr.normal(getkey(), (3,), dtype=dtype)
    for operator in operators:
        # Skip jacrev operators with complex dtype (jacrev doesn't support complex)
        if (
            isinstance(operator, lx.JacobianLinearOperator)
            and operator.jac == "bwd"
            and dtype is jnp.complex128
        ):
            continue
        linearised = lx.linearise(operator)
        # Actually evaluate the linearised operator to ensure it works
        result = linearised.mv(vec)
        expected = operator.mv(vec)
        assert tree_allclose(result, expected)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_materialise(dtype, getkey):
    operators = _setup(getkey, jr.normal(getkey(), (3, 3), dtype=dtype))
    for operator in operators:
        lx.materialise(operator)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_materialise_large(dtype, getkey):
    operators = _setup(getkey, jr.normal(getkey(), (200, 500), dtype=dtype))
    for operator in operators:
        lx.materialise(operator)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_diagonal(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    matrix_diag = jnp.diag(matrix)
    # test we properly extract diagonal from a dense matrix when not tagged
    operators = _setup(getkey, matrix)
    for operator in operators:
        assert jnp.allclose(lx.diagonal(operator), matrix_diag)
    # test we properly extract diagonal from diagonal matrix when tagged
    operators = _setup(getkey, jnp.diag(matrix_diag), lx.diagonal_tag)
    for operator in operators:
        if isinstance(operator, lx.IdentityLinearOperator):
            assert jnp.allclose(lx.diagonal(operator), jnp.ones(3, dtype))
        else:
            assert jnp.allclose(lx.diagonal(operator), matrix_diag)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_diagonal_tridiagonal_tagged_wraps_untagged_operator(dtype, getkey):
    # `TaggedLinearOperator` retroactively asserting is_diagonal/is_tridiagonal on an
    # opaque (`FunctionLinearOperator`) operator that doesn't know about it itself
    # should take the coloring-based fast path, not fall through to materialising it.
    # Using a dense (rather than genuinely diagonal/tridiagonal) matrix here means
    # `diagonal`/`tridiagonal` would give a different answer had they instead fallen
    # through to materialising: matching diagonal_via_mv/tridiagonal_via_coloring
    # directly is what proves it's the fast path that actually ran.
    size = 4
    matrix = jr.normal(getkey(), (size, size), dtype=dtype)
    in_struct = jax.ShapeDtypeStruct((size,), dtype)
    fn_op = lx.FunctionLinearOperator(lambda x: matrix @ x, in_struct)

    diag_wrapped = lx.TaggedLinearOperator(fn_op, lx.diagonal_tag)
    assert jnp.allclose(lx.diagonal(diag_wrapped), diagonal_via_mv(diag_wrapped))

    tridiag_wrapped = lx.TaggedLinearOperator(fn_op, lx.tridiagonal_tag)
    assert tree_allclose(
        lx.tridiagonal(tridiag_wrapped), tridiagonal_via_coloring(tridiag_wrapped)
    )


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_has_unit_diagonal_tagged_wrapper_trusts_tag(dtype, getkey):
    # The has_unit_diagonal fast path must trust `TaggedLinearOperator`'s own tag
    # rather than the wrapped operator's. Tag a genuinely non-unit-diagonal function
    # (`2x`, real diagonal `[2, 2, ...]`) as unit-diagonal anyway: getting back all
    # ones proves the fast path fired (trusting the tag), rather than falling through
    # to the wrapped operator and materialising its real diagonal.
    size = 4
    in_struct = jax.ShapeDtypeStruct((size,), dtype)
    fn_op = lx.FunctionLinearOperator(lambda x: 2.0 * x, in_struct)
    wrapped = lx.TaggedLinearOperator(fn_op, lx.unit_diagonal_tag)
    assert jnp.allclose(lx.diagonal(wrapped), jnp.ones(size, dtype))
    assert jnp.allclose(lx.trace(wrapped), size)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_tridiagonal(dtype, getkey):
    matrix = jr.normal(getkey(), (5, 5), dtype=dtype)
    matrix_diag = jnp.diag(matrix)
    matrix_lower_diag = jnp.diag(matrix, k=-1)
    matrix_upper_diag = jnp.diag(matrix, k=1)
    tridiag_matrix = (
        jnp.diag(matrix_diag)
        + jnp.diag(matrix_lower_diag, k=-1)
        + jnp.diag(matrix_upper_diag, k=1)
    )
    operators = _setup(getkey, tridiag_matrix, lx.tridiagonal_tag)
    for operator in operators:
        diag, lower_diag, upper_diag = lx.tridiagonal(operator)
        if isinstance(operator, lx.IdentityLinearOperator):
            assert jnp.allclose(diag, jnp.ones(5, dtype))
            assert jnp.allclose(lower_diag, jnp.zeros(4, dtype))
            assert jnp.allclose(upper_diag, jnp.zeros(4, dtype))
        else:
            assert jnp.allclose(diag, matrix_diag)
            assert jnp.allclose(lower_diag, matrix_lower_diag)
            assert jnp.allclose(upper_diag, matrix_upper_diag)

    # Test ComposedLinearOperator: diagonal @ tridiagonal and tridiagonal @ diagonal
    random_diag = jr.normal(getkey(), (5,), dtype=dtype)
    tridiag_op = lx.TridiagonalLinearOperator(
        matrix_diag, matrix_lower_diag, matrix_upper_diag
    )
    diag_op = lx.DiagonalLinearOperator(random_diag)

    # diagonal @ tridiagonal (row scaling)
    dt_matrix = jnp.matmul(jnp.diag(random_diag), tridiag_matrix)
    diag, lower_diag, upper_diag = lx.tridiagonal(diag_op @ tridiag_op)
    assert jnp.allclose(diag, jnp.diagonal(dt_matrix, 0))
    assert jnp.allclose(lower_diag, jnp.diagonal(dt_matrix, -1))
    assert jnp.allclose(upper_diag, jnp.diagonal(dt_matrix, 1))

    # tridiagonal @ diagonal (column scaling)
    td_matrix = jnp.matmul(tridiag_matrix, jnp.diag(random_diag))
    diag, lower_diag, upper_diag = lx.tridiagonal(tridiag_op @ diag_op)
    assert jnp.allclose(diag, jnp.diagonal(td_matrix, 0))
    assert jnp.allclose(lower_diag, jnp.diagonal(td_matrix, -1))
    assert jnp.allclose(upper_diag, jnp.diagonal(td_matrix, 1))


@pytest.mark.parametrize("make_operator2", make_operators)
@pytest.mark.parametrize("make_operator1", make_operators)
def test_diagonal_composed(make_operator1, make_operator2, getkey):
    # Sweeping every pair of operator flavours naturally exercises every fast path in
    # `diagonal(ComposedLinearOperator)`: diagonal-or-anything (make_trivial_diagonal/
    # make_identity crossed with anything), tridiagonal-or-anything, and circulant @
    # circulant, in addition to the generic materialising fallback.
    dtype = jnp.float64
    matrix1, tags1 = _square_matrix_and_tags(make_operator1, getkey, dtype)
    matrix2, tags2 = _square_matrix_and_tags(make_operator2, getkey, dtype)
    op1 = make_operator1(getkey, matrix1, tags1)
    op2 = make_operator2(getkey, matrix2, tags2)
    composed_matrix = op1.as_matrix() @ op2.as_matrix()
    composed = op1 @ op2
    assert tree_allclose(lx.diagonal(composed), jnp.diag(composed_matrix))
    assert tree_allclose(lx.trace(composed), jnp.trace(composed_matrix))


@pytest.mark.parametrize(
    "make_operator2", (make_matrix_operator, make_function_operator)
)
@pytest.mark.parametrize(
    "make_operator1", (make_matrix_operator, make_function_operator)
)
@pytest.mark.parametrize(
    "sizes", ((5, 2, 4), (4, 2, 5), (2, 5, 4), (4, 5, 2), (3, 0, 3))
)
def test_diagonal_composed_rectangular(make_operator1, make_operator2, sizes, getkey):
    out_size, inner_size, in_size = sizes
    matrix1 = jr.normal(getkey(), (out_size, inner_size))
    matrix2 = jr.normal(getkey(), (inner_size, in_size))
    op1 = make_operator1(getkey, matrix1, ())
    op2 = make_operator2(getkey, matrix2, ())
    composed, composed_matrix = op1 @ op2, matrix1 @ matrix2
    assert tree_allclose(lx.diagonal(composed), jnp.diag(composed_matrix))
    assert tree_allclose(lx.trace(composed), jnp.trace(composed_matrix))


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_diagonal_composed_triangular(dtype, getkey):
    # `make_operators` has no triangular-tagged flavour, so this isn't reachable via
    # the sweep in `test_diagonal_composed` above and needs its own construction.
    size = 5

    def make_triangular(triangularise, tag):
        matrix = triangularise(jr.normal(getkey(), (size, size), dtype=dtype))
        return lx.MatrixLinearOperator(matrix, tags=tag), matrix

    def check(composed, composed_matrix):
        assert tree_allclose(lx.diagonal(composed), jnp.diag(composed_matrix))
        assert tree_allclose(lx.trace(composed), jnp.trace(composed_matrix))

    # same-orientation triangular @ triangular
    lower_op, lower_matrix = make_triangular(jnp.tril, lx.lower_triangular_tag)
    lower_op2, lower_matrix2 = make_triangular(jnp.tril, lx.lower_triangular_tag)
    check(lower_op @ lower_op2, lower_matrix @ lower_matrix2)

    upper_op, upper_matrix = make_triangular(jnp.triu, lx.upper_triangular_tag)
    upper_op2, upper_matrix2 = make_triangular(jnp.triu, lx.upper_triangular_tag)
    check(upper_op @ upper_op2, upper_matrix @ upper_matrix2)

    # mixed-orientation triangular @ triangular: falls back to materialising, but
    # should still be correct
    check(lower_op @ upper_op, lower_matrix @ upper_matrix)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_tangent_operator_structure(dtype, getkey):
    # A tangent operator inherits its primal's structure -- extraction returns the
    # *tangent's* entries (consistent with `TangentLinearOperator.as_matrix`), by
    # differentiating whatever fast path the primal has.
    size = 5

    primal_diag = jr.normal(getkey(), (size,), dtype=dtype)
    tangent_diag = jr.normal(getkey(), (size,), dtype=dtype)
    tangent_op = TangentLinearOperator(
        lx.DiagonalLinearOperator(primal_diag), lx.DiagonalLinearOperator(tangent_diag)
    )
    assert lx.is_diagonal(tangent_op)
    assert jnp.allclose(lx.diagonal(tangent_op), tangent_diag)
    assert jnp.allclose(lx.trace(tangent_op), jnp.sum(tangent_diag))

    primal_col = jr.normal(getkey(), (size,), dtype=dtype)
    tangent_col = jr.normal(getkey(), (size,), dtype=dtype)
    tangent_op = TangentLinearOperator(
        lx.CirculantLinearOperator(primal_col), lx.CirculantLinearOperator(tangent_col)
    )
    assert lx.is_circulant(tangent_op)
    assert jnp.allclose(lx.first_column(tangent_op), tangent_col)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_tangent_operator_tridiagonal_probes(dtype, getkey):
    # An opaque tridiagonal-tagged primal extracts by colouring; the tangent's bands
    # come from differentiating that probe, with no materialisation. The tangent
    # operator is built the way lineax itself builds them: as the jvp of the operator's
    # construction, so the primal and tangent share their static (closure) structure.
    size = 5
    band = lambda m: jnp.tril(jnp.triu(m, -1), 1)
    primal_matrix = band(jr.normal(getkey(), (size, size), dtype=dtype))
    tangent_matrix = band(jr.normal(getkey(), (size, size), dtype=dtype))
    in_struct = jax.ShapeDtypeStruct((size,), dtype)

    def make(m):
        return lx.TaggedLinearOperator(
            lx.FunctionLinearOperator(lambda x: m @ x, in_struct), lx.tridiagonal_tag
        )

    primal_op, t_op = eqx.filter_jvp(make, (primal_matrix,), (tangent_matrix,))
    tangent_op = TangentLinearOperator(primal_op, t_op)
    assert lx.is_tridiagonal(tangent_op)
    main, lower, upper = lx.tridiagonal(tangent_op)
    assert jnp.allclose(main, jnp.diag(tangent_matrix))
    assert jnp.allclose(lower, jnp.diag(tangent_matrix, -1))
    assert jnp.allclose(upper, jnp.diag(tangent_matrix, 1))


def test_tangent_operator_unit_diagonal_is_zero(getkey):
    # The tangent of a unit-diagonal family has a *zero* diagonal, so the tag must not
    # be inherited; nor is semidefiniteness of either sign.
    size = 4
    in_struct = jax.ShapeDtypeStruct((size,), jnp.float64)

    def make(scale):
        return lx.TaggedLinearOperator(
            lx.FunctionLinearOperator(lambda x: scale * x, in_struct),
            (lx.diagonal_tag, lx.unit_diagonal_tag, lx.positive_semidefinite_tag),
        )

    primal_op, t_op = eqx.filter_jvp(make, (jnp.array(1.0),), (jnp.array(0.5),))
    tangent_op = TangentLinearOperator(primal_op, t_op)
    assert lx.is_diagonal(tangent_op)
    assert not lx.has_unit_diagonal(tangent_op)
    assert not lx.is_positive_semidefinite(tangent_op)
    assert not lx.is_negative_semidefinite(tangent_op)
    # The unit-diagonal tag means the primal's diagonal is *constant* ones whatever
    # `scale` is, so the honest tangent diagonal here is zero, not 0.5: the tag wins
    # over the arithmetic, exactly as it does for the primal.
    assert jnp.allclose(lx.diagonal(tangent_op), 0.0)


def test_tangent_operator_max_rank(getkey):
    # A rank bound doubles rather than transfers: writing the family as
    # `A(t) = U(t) V(t)^T` with rank <= k, the tangent `dU V^T + U dV^T` has rank up
    # to `2k` -- still capped by the dimension bound.
    def make(m, r):
        return lx.MatrixLinearOperator(m, lx.MaxRankTag(r))

    matrix = jr.normal(getkey(), (6, 6))
    t_matrix = jr.normal(getkey(), (6, 6))
    tangent_op = TangentLinearOperator(make(matrix, 1), make(t_matrix, 1))
    assert lx.max_rank(tangent_op) == 2
    tangent_op = TangentLinearOperator(make(matrix, 4), make(t_matrix, 4))
    assert lx.max_rank(tangent_op) == 6


def test_is_materialised_recurses_through_wrappers(getkey):
    # A flat isinstance check is not enough here: `fn_op + fn_op` is an
    # `AddLinearOperator`, whose `as_matrix` still costs one `mv` per column of each
    # operand. The predicate has to recurse.
    matrix = jr.normal(getkey(), (3, 3))
    mat_op = lx.MatrixLinearOperator(matrix)
    in_struct = jax.ShapeDtypeStruct((3,), matrix.dtype)
    fn_op = lx.FunctionLinearOperator(lambda x: matrix @ x, in_struct)
    assert is_materialised(mat_op)
    assert not is_materialised(fn_op)
    assert is_materialised(lx.TaggedLinearOperator(mat_op, ()))
    assert not is_materialised(lx.TaggedLinearOperator(fn_op, ()))
    assert is_materialised(mat_op + mat_op)
    assert not is_materialised(fn_op + fn_op)
    assert not is_materialised(mat_op + fn_op)
    assert is_materialised(-mat_op)
    assert is_materialised(2.0 * mat_op)
    assert not is_materialised(fn_op / 2.0)
    # A composition's matrix is computed on demand, never stored.
    assert not is_materialised(mat_op @ mat_op)
    # These have the same matrix as the other operand.
    identity = lx.IdentityLinearOperator(mat_op.in_structure())
    assert is_materialised(mat_op @ identity)
    assert is_materialised(identity @ mat_op)
    assert not is_materialised(fn_op @ identity)


@pytest.mark.parametrize("tag", (lx.tridiagonal_tag, lx.circulant_tag))
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize("structure", ("array", "pytree", "empty"))
@pytest.mark.parametrize("make", ("function", "pytree"))
def test_materialise_structured_nonflat(tag, dtype, structure, make, getkey):
    """Tridiagonal and circulant operators that do not act on vectors are still stored
    by their bands or first column, without losing any tags."""
    if structure == "array":
        shapes = (3, 4)
    elif structure == "pytree":
        shapes = {"a": (2, 3), "b": (6,)}
    else:
        shapes = {"a": (0, 2), "b": (0,)}
    is_shape = lambda x: isinstance(x, tuple)
    struct = jtu.tree_map(
        lambda s: jax.ShapeDtypeStruct(s, dtype), shapes, is_leaf=is_shape
    )
    zeros = jtu.tree_map(lambda s: jnp.zeros(s.shape, s.dtype), struct)
    flat, unravel = ravel_pytree(zeros)
    size = flat.size
    # Symmetric, in order to check that this is not forgotten.
    if tag is lx.tridiagonal_tag:
        off_diag = jr.normal(getkey(), (max(size - 1, 0),), dtype=dtype)
        matrix = jnp.diag(jr.normal(getkey(), (size,), dtype=dtype))
        if size > 0:
            matrix = matrix + jnp.diag(off_diag, 1) + jnp.diag(off_diag, -1)
        expected_type = lx.TridiagonalLinearOperator
    else:
        column = jr.normal(getkey(), (size,), dtype=dtype)
        column = column + jnp.roll(column[::-1], 1)
        matrix = jax.scipy.linalg.circulant(column)
        expected_type = lx.CirculantLinearOperator
    tags = (tag, lx.symmetric_tag, lx.full_rank_tag)
    fn_op = lx.FunctionLinearOperator(
        lambda x: unravel(matrix @ ravel_pytree(x)[0]), struct, tags
    )
    if make == "function":
        op = fn_op
    else:
        untagged = lx.FunctionLinearOperator(fn_op.fn, struct)
        pytree = lx.materialise(untagged)
        assert isinstance(pytree, lx.PyTreeLinearOperator)
        op = lx.PyTreeLinearOperator(pytree.pytree, struct, tags)

    out = lx.materialise(op)
    num_stored = sum(x.size for x in jtu.tree_leaves(eqx.filter(out, eqx.is_array)))
    assert num_stored <= 3 * size
    is_structured = lambda x: isinstance(x, expected_type)
    assert any(map(is_structured, jtu.tree_leaves(out, is_leaf=is_structured)))
    assert is_materialised(out)
    assert tags_from_checks(out) >= tags_from_checks(op)
    assert out.in_structure() == struct
    assert out.out_structure() == struct

    vector = jtu.tree_map(lambda s: jr.normal(getkey(), s.shape, s.dtype), struct)
    assert tree_allclose(out.mv(vector), fn_op.mv(vector))
    assert tree_allclose(out.T.mv(vector), fn_op.mv(vector))
    assert tree_allclose(out.as_matrix(), matrix)
    assert eqx.tree_equal(lx.materialise(out), out)


@pytest.mark.parametrize("tag", (lx.diagonal_tag, lx.tridiagonal_tag, lx.circulant_tag))
@pytest.mark.parametrize("shape", ((1,), (2,), (4,), (2, 2)))
def test_materialise_structured_tags(tag, shape):
    """`materialise` uses any structure, does not lose tags, and is idempotent."""
    struct = jax.ShapeDtypeStruct(shape, jnp.float64)
    size = math.prod(shape)
    pytree = 2 * jnp.eye(size, dtype=jnp.float64).reshape(shape + shape)
    tags = (tag, lx.positive_semidefinite_tag, "custom")
    for make in (
        lambda tags: lx.FunctionLinearOperator(lambda x: 2 * x, struct, tags),
        lambda tags: lx.PyTreeLinearOperator(pytree, struct, tags),
    ):
        for op in (
            make(tags),
            lx.TaggedLinearOperator(make(()), tags),
            lx.TaggedLinearOperator(make(tags[1:]), tag),
            lx.TaggedLinearOperator(make(tag), tags[1:]),
        ):
            out = lx.materialise(op)
            arrays = jtu.tree_leaves(eqx.filter(out, eqx.is_array))
            assert sum(x.size for x in arrays) <= 3 * size
            assert tags_from_checks(out) >= tags_from_checks(op)
            assert isinstance(out, lx.TaggedLinearOperator)
            # Only those that the structured operator does not already have.
            assert out.tags.isdisjoint(tags_from_checks(out.operator))
            assert ("custom" in out.tags) == ("custom" in op.tags)
            assert eqx.tree_equal(lx.materialise(out), out)
        # There is no need for a wrapper if no tags would be lost.
        if len(shape) == 1:
            out = lx.materialise(lx.TaggedLinearOperator(make(()), tag))
            assert not isinstance(out, lx.TaggedLinearOperator)


@pytest.mark.parametrize("tag", (lx.diagonal_tag, lx.tridiagonal_tag, lx.circulant_tag))
@pytest.mark.parametrize("out_dtype", (jnp.float32, jnp.float64, jnp.complex128))
@pytest.mark.parametrize("in_shape, out_shape", (((6,), (6,)), ((2, 3), (6,))))
def test_materialise_structured_mismatched(tag, out_dtype, in_shape, out_shape, getkey):
    """The input and output structures need not match."""
    if tag is lx.diagonal_tag:
        matrix = jnp.diag(jr.normal(getkey(), (6,), out_dtype))
    elif tag is lx.tridiagonal_tag:
        matrix = jnp.diag(jr.normal(getkey(), (5,), out_dtype), 1)
    else:
        matrix = jax.scipy.linalg.circulant(jr.normal(getkey(), (6,), out_dtype))

    def fn(x):
        with jax.numpy_dtype_promotion("standard"):
            return (matrix @ x.reshape(-1)).reshape(out_shape).astype(out_dtype)

    in_struct = jax.ShapeDtypeStruct(in_shape, jnp.float64)
    op = lx.FunctionLinearOperator(fn, in_struct, (tag, lx.full_rank_tag))
    vector = jr.normal(getkey(), in_shape, jnp.float64)
    # These map complex to real if `out_dtype` is complex. Then they have no matrix, but
    # their transpose does.
    for operator, x in ((op, vector), (op.T, fn(vector))):
        out = lx.materialise(operator)
        arrays = jtu.tree_leaves(eqx.filter(out, eqx.is_array))
        assert sum(x.size for x in arrays) <= 3 * 6
        assert out.in_structure() == operator.in_structure()
        assert out.out_structure() == operator.out_structure()
        assert tags_from_checks(out) >= tags_from_checks(operator)
        assert tree_allclose(out.mv(x), operator.mv(x), rtol=1e-5, atol=1e-5)
        assert eqx.tree_equal(lx.materialise(out), out)


def test_materialise_tagged_identity():
    struct = jax.ShapeDtypeStruct((3,), jnp.float64)
    identity = lx.IdentityLinearOperator(struct)
    out = lx.materialise(lx.TaggedLinearOperator(identity, lx.symmetric_tag))
    assert eqx.tree_equal(out, identity)


def test_materialise_structured_complex_to_real():
    """An operator with both real and complex parts may have no matrix."""
    struct = (
        jax.ShapeDtypeStruct((2,), jnp.complex128),
        jax.ShapeDtypeStruct((1,), jnp.float64),
    )
    pytree = (
        (jnp.eye(2, dtype=jnp.complex128), jnp.zeros((2, 1), dtype=jnp.complex128)),
        (jnp.zeros((1, 2)), jnp.ones((1, 1))),
    )
    op = lx.PyTreeLinearOperator(
        pytree, struct, lx.tridiagonal_tag, input_structure=struct
    )
    vector = (jnp.array([1 + 1j, 2 - 1j]), jnp.array([3.0]))
    assert tree_allclose(op.mv(vector), vector)


@pytest.mark.parametrize("tag", (lx.diagonal_tag, lx.tridiagonal_tag, lx.circulant_tag))
@pytest.mark.parametrize("shape", ((36,), (6, 6)))
def test_linearise_structured(tag, shape, getkey):
    """`linearise` extracts diagonal and tridiagonal structure, after which there are no
    more products with the original operator. `mv` does not, so always takes one product
    per operand. Nor does `linearise` for circulant operators, as using an FFT may be
    slower than the original operator."""
    num_products = 0

    def count(_):
        nonlocal num_products
        num_products += 1

    def fn(x):
        # This is called for each element of a batch, as it depends on `x`.
        jax.debug.callback(count, x)
        return 2 * x

    def count_products(fn, *args):
        nonlocal num_products
        num_products = 0
        out = fn(*args)
        jax.effects_barrier()
        return out, num_products

    struct = jax.ShapeDtypeStruct(shape, jnp.float64)
    op = lx.FunctionLinearOperator(fn, struct, tag)
    untagged = lx.FunctionLinearOperator(fn, struct)
    # (Not `op @ op`, as the product of two tridiagonal operators is not tridiagonal.)
    diag = (
        op if tag is lx.circulant_tag else lx.TaggedLinearOperator(op, lx.diagonal_tag)
    )
    vectors = jr.normal(getkey(), (20,) + shape, dtype=jnp.float64)
    for operator, num_operands, scale in (
        (op, 1, 2),
        (-op, 1, -2),
        (lx.TaggedLinearOperator(untagged, tag), 1, 2),
        (op + op, 2, 4),
        (diag @ op, 2, 4),
    ):
        out, products = count_products(operator.mv, vectors[0])
        assert products == num_operands
        assert tree_allclose(out, scale * vectors[0])
        linearised, products = count_products(lx.linearise, operator)
        extracted = tag is not lx.circulant_tag
        assert products <= 3 * num_operands
        assert (products > 0) == extracted
        out, products = count_products(jax.vmap(linearised.mv), vectors)
        assert (products == 0) == extracted
        assert tree_allclose(out, scale * vectors)
        if extracted:
            assert eqx.tree_equal(linearised, lx.materialise(operator))
        assert eqx.tree_equal(linearised, lx.linearise(linearised))


def test_linearise_tridiagonal_circulant():
    # At size two, every circulant operator is tridiagonal.
    struct = jax.ShapeDtypeStruct((2,), jnp.float64)
    op = lx.FunctionLinearOperator(
        lambda x: x + 2 * x[::-1], struct, lx.tridiagonal_tag
    )
    linearised = lx.linearise(lx.TaggedLinearOperator(op, lx.circulant_tag))
    assert eqx.tree_equal(linearised, lx.linearise(linearised))
    assert tree_allclose(linearised.as_matrix(), jnp.array([[1.0, 2.0], [2.0, 1.0]]))


@pytest.mark.parametrize("make_operator", make_operators)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_trace(make_operator, dtype, getkey):
    matrix, tags = _square_matrix_and_tags(make_operator, getkey, dtype)
    if make_operator is make_jacrev_operator and dtype is jnp.complex128:
        # JacobianLinearOperator does not support complex dtypes when jac="bwd"
        return
    operator = make_operator(getkey, matrix, tags)
    assert jnp.allclose(lx.trace(operator), jnp.trace(matrix))
    assert jnp.allclose(lx.trace(operator), jnp.sum(lx.diagonal(operator)))


def test_trace_is_not_singledispatch():
    # Other than swapping the operands of a composition, all fast paths belong in
    # `diagonal` -- so `trace` should stay a plain function, not a
    # `functools.singledispatch` one (which would expose a `.register` method).
    assert not hasattr(lx.trace, "register")


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize(
    "make_operator", (make_matrix_operator, make_function_operator)
)
def test_trace_swaps_composition(make_operator, dtype, getkey):
    n, r = 11, 2
    u, v = jr.normal(getkey(), (n, r), dtype), jr.normal(getkey(), (r, n), dtype)
    dense, diag = jr.normal(getkey(), (n, n), dtype), jr.normal(getkey(), (r,), dtype)

    def make(matrix):
        return make_operator(getkey, matrix, ())

    def traces(u, diag, v, dense):
        a, d, b = make(u), lx.DiagonalLinearOperator(diag), make(v)
        operators = (a @ b, a @ d @ b, a @ (d @ (b @ make(dense))))
        return jnp.stack([lx.trace(x) for x in operators])

    def true_traces(u, diag, v, dense):
        ud = u * diag[None, :]
        return jnp.stack([jnp.trace(x) for x in (u @ v, ud @ v, ud @ v @ dense)])

    args = (u, diag, v, dense)
    t_args = jtu.tree_map(lambda x: jr.normal(getkey(), x.shape, dtype), args)
    out = jax.jvp(traces, args, t_args)
    true_out = jax.jvp(true_traces, args, t_args)
    assert tree_allclose(out, true_out)

    # Never forms an `n x n` matrix.
    jaxpr = str(jax.make_jaxpr(ft.partial(traces, dense=dense))(u, diag, v))
    results = [line.split(" = ")[0] for line in jaxpr.splitlines() if " = " in line]
    assert len(results) > 0
    assert not any(f"[{n},{n}]" in x for x in results)


def test_trace_composition_different_structures(getkey):
    # Square, but the operands cannot be swapped.
    structure = (jax.ShapeDtypeStruct((2,), float), jax.ShapeDtypeStruct((3,), float))
    a, b = jr.normal(getkey(), (5, 2)), jr.normal(getkey(), (2, 5))
    inner = lx.FunctionLinearOperator(lambda x: b @ jnp.concatenate(x), structure)
    operator = lx.MatrixLinearOperator(a) @ inner
    assert tree_allclose(lx.trace(operator), jnp.trace(a @ b))


def test_trace_composition_real_part(getkey):
    # `trace(A @ B)` need not equal `trace(B @ A)` if one of them takes the real part.
    dtype = jnp.complex128
    a, b = jr.normal(getkey(), (4, 2), dtype), jr.normal(getkey(), (2, 4), dtype)
    take_real = lx.FunctionLinearOperator(
        lambda x: (a @ x).real, jax.ShapeDtypeStruct((2,), dtype)
    )
    to_complex = lx.IdentityLinearOperator(
        jax.ShapeDtypeStruct((4,), jnp.float64), jax.ShapeDtypeStruct((4,), dtype)
    )
    operator = take_real @ (lx.MatrixLinearOperator(b) @ to_complex)
    assert tree_allclose(lx.trace(operator), jnp.trace((a @ b).real))


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_first_column(dtype, getkey):
    column = jr.normal(getkey(), (5,), dtype=dtype)
    i, j = jnp.ogrid[:5, :5]
    circulant_matrix = column[(i - j) % 5]
    operators = _setup(getkey, circulant_matrix, lx.circulant_tag)
    for operator in operators:
        col = lx.first_column(operator)
        assert jnp.allclose(col, column)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize(
    "tree_sizes",
    # (size1, size2), (size2, size3)  ..., (size_nm1, size_n)
    [
        ([4, {"a": 2, "b": 2}], [{"a": 2, "b": 2}, 3]),
        ([{"a": 2, "b": 2}, 4], [4, {"a": 2, "b": 1}]),
        ([[2, 1], [2, 3]], [[2, 3], 3]),
        ([4, 5], [5, 2]),
        (
            [4, {"a": 2, "b": 2}],
            [{"a": 2, "b": 2}, {"a": 2, "b": 1}],
            [{"a": 2, "b": 1}, {"a": 1, "b": 1}],
        ),
    ],
)
def test_first_column_composite(dtype, tree_sizes, getkey):
    operators = []
    for out_size, inp_size in tree_sizes:
        out_struct = jax.tree_util.tree_map(
            lambda size: jax.ShapeDtypeStruct((size,), dtype), out_size
        )
        pytree = jax.tree_util.tree_map(
            lambda out: jax.tree_util.tree_map(
                lambda inp: jr.normal(getkey(), (out, inp), dtype=dtype), inp_size
            ),
            out_size,
        )
        operators.append(lx.PyTreeLinearOperator(pytree, out_struct))

    composite = ft.reduce(lambda a, b: a @ b, operators)
    column = lx.first_column(composite)
    column_matrix = composite.as_matrix()[:, 0]
    assert jnp.allclose(column, column_matrix)
    assert column.dtype == dtype


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_symmetric(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    symmetric_operators = _setup(getkey, matrix.T @ matrix, lx.symmetric_tag)
    for operator in symmetric_operators:
        assert lx.is_symmetric(operator)

    not_symmetric_operators = _setup(getkey, matrix)
    _assert_except_diag(lx.is_symmetric, not_symmetric_operators, flip_cond=True)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_hermitian(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    hermitian_operators = _setup(getkey, matrix + matrix.conj().T, lx.hermitian_tag)
    for operator in hermitian_operators:
        assert lx.is_hermitian(operator)

    not_hermitian_operators = _setup(getkey, matrix)
    _assert_except_diag(lx.is_hermitian, not_hermitian_operators, flip_cond=True)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_hermitian_implications(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    real = jnp.issubdtype(dtype, jnp.floating)

    # PSD/NSD are Hermitian for both real and complex dtypes.
    psd = matrix @ matrix.conj().T
    assert lx.is_hermitian(lx.MatrixLinearOperator(psd, lx.positive_semidefinite_tag))
    assert lx.is_hermitian(lx.MatrixLinearOperator(-psd, lx.negative_semidefinite_tag))

    # Symmetric (A = Aᵀ) and diagonal operators are Hermitian iff real-valued.
    sym = lx.MatrixLinearOperator(matrix + matrix.T, lx.symmetric_tag)
    assert lx.is_hermitian(sym) == real
    assert lx.is_hermitian(lx.DiagonalLinearOperator(jnp.diag(matrix))) == real

    # Conversely a Hermitian operator is symmetric iff real-valued.
    herm = lx.MatrixLinearOperator(matrix + matrix.conj().T, lx.hermitian_tag)
    assert lx.is_hermitian(herm)
    assert lx.is_symmetric(herm) == real


def test_hermitian_tag_propagation(getkey):
    # Hermitian-ness is preserved through transpose and inversion, addition, and real
    # (but not complex) scaling.
    assert lx.hermitian_tag in lx.transpose_tags(frozenset({lx.hermitian_tag}))
    assert lx.hermitian_tag in invert_tags(frozenset({lx.hermitian_tag}))

    def herm_op():
        m = jr.normal(getkey(), (3, 3), dtype=jnp.complex128)
        return lx.MatrixLinearOperator(m + m.conj().T, lx.hermitian_tag)

    op = herm_op()
    assert lx.is_hermitian(op + herm_op())  # sum of Hermitian is Hermitian
    assert lx.is_hermitian(-op)  # negation preserves
    assert lx.is_hermitian(op * 2.0)  # real scaling preserves
    assert not lx.is_hermitian(op * (1.0 + 1j))  # complex scaling does not


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_diagonal(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    diagonal_operators = _setup(getkey, jnp.diag(jnp.diag(matrix)), lx.diagonal_tag)
    for operator in diagonal_operators:
        assert lx.is_diagonal(operator)

    not_diagonal_operators = _setup(getkey, matrix)
    _assert_except_diag(lx.is_diagonal, not_diagonal_operators, flip_cond=True)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_diagonal_scalar(dtype, getkey):
    matrix = jr.normal(getkey(), (1, 1), dtype=dtype)
    diagonal_operators = _setup(getkey, matrix)
    for operator in diagonal_operators:
        assert lx.is_diagonal(operator)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_diagonal_scalar_composed(dtype, getkey):
    # A 1x1 composition whose operands are not themselves 1x1.
    row = lx.MatrixLinearOperator(jr.normal(getkey(), (1, 3), dtype=dtype))
    column = lx.MatrixLinearOperator(jr.normal(getkey(), (3, 1), dtype=dtype))
    operator = row @ column
    assert lx.is_diagonal(operator)
    assert jnp.allclose(lx.diagonal(operator), jnp.diag(operator.as_matrix()))
    solver = lx.AutoLinearSolver(well_posed=True).select_solver(operator)
    assert isinstance(solver, lx.Diagonal)
    vector = jr.normal(getkey(), (1,), dtype=dtype)
    solution = lx.linear_solve(operator, vector).value
    assert jnp.allclose(operator.mv(solution), vector)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_diagonal_tridiagonal(dtype, getkey):
    diag1 = jr.normal(getkey(), (1,), dtype=dtype)
    diag2 = jnp.zeros((0,), dtype=dtype)
    op1 = lx.TridiagonalLinearOperator(diag1, diag2, diag2)
    assert lx.is_diagonal(op1)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_diagonal_circulant(dtype, getkey):
    column = jr.normal(getkey(), (1,), dtype=dtype)
    op1 = lx.CirculantLinearOperator(column)
    assert lx.is_diagonal(op1)

    column = jnp.zeros(3, dtype=dtype).at[0].set(2.0)
    op2 = lx.TaggedLinearOperator(lx.CirculantLinearOperator(column), lx.diagonal_tag)
    assert lx.is_diagonal(op2)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_has_unit_diagonal(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    not_unit_diagonal = _setup(getkey, matrix)
    for operator in not_unit_diagonal:
        assert not lx.has_unit_diagonal(operator)

    matrix_unit_diag = matrix.at[jnp.arange(3), jnp.arange(3)].set(1)
    unit_diagonal = _setup(getkey, matrix_unit_diag, lx.unit_diagonal_tag)
    _assert_except_diag(lx.has_unit_diagonal, unit_diagonal, flip_cond=False)
    assert not lx.has_unit_diagonal(
        2 * lx.MatrixLinearOperator(matrix, tags=lx.unit_diagonal_tag)
    )


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_lower_triangular(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    lower_triangular = _setup(getkey, jnp.tril(matrix), lx.lower_triangular_tag)
    for operator in lower_triangular:
        assert lx.is_lower_triangular(operator)

    not_lower_triangular = _setup(getkey, matrix)
    _assert_except_diag(lx.is_lower_triangular, not_lower_triangular, flip_cond=True)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_upper_triangular(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    upper_triangular = _setup(getkey, jnp.triu(matrix), lx.upper_triangular_tag)
    for operator in upper_triangular:
        assert lx.is_upper_triangular(operator)

    not_upper_triangular = _setup(getkey, matrix)
    _assert_except_diag(lx.is_upper_triangular, not_upper_triangular, flip_cond=True)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_diagonal_is_triangular(dtype, getkey):
    # A diagonal operator is lower triangular, upper triangular and tridiagonal, however
    # it comes to be diagonal.
    matrix = jnp.diag(jr.normal(getkey(), (3,), dtype=dtype))
    operators = [
        *_setup(getkey, matrix, lx.diagonal_tag),
        # Diagonal only through the wrapper's own tags.
        lx.TaggedLinearOperator(lx.MatrixLinearOperator(matrix), lx.diagonal_tag),
        # Diagonal only through its size.
        lx.MatrixLinearOperator(jnp.ones((1, 1), dtype=dtype)),
        lx.MatrixLinearOperator(jnp.ones((1, 3), dtype=dtype))
        @ lx.MatrixLinearOperator(jnp.ones((3, 1), dtype=dtype)),
    ]
    for operator in operators:
        assert lx.is_diagonal(operator)
        assert lx.is_lower_triangular(operator)
        assert lx.is_upper_triangular(operator)
        assert lx.is_tridiagonal(operator)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_diagonal_composed_with_triangular_uses_triangular(dtype, getkey):
    # Composing with a diagonal operator keeps triangularity, so these solve in O(n^2)
    # with `Triangular` rather than O(n^3) with `LU`.
    size = 4
    diag_matrix = jnp.diag(jr.normal(getkey(), (size,), dtype=dtype) + 3)
    diag = lx.MatrixLinearOperator(diag_matrix, lx.diagonal_tag)
    vector = jr.normal(getkey(), (size,), dtype=dtype)
    for triangularise, tag, check, other_check in (
        (
            jnp.tril,
            lx.lower_triangular_tag,
            lx.is_lower_triangular,
            lx.is_upper_triangular,
        ),
        (
            jnp.triu,
            lx.upper_triangular_tag,
            lx.is_upper_triangular,
            lx.is_lower_triangular,
        ),
    ):
        matrix = triangularise(jr.normal(getkey(), (size, size), dtype=dtype))
        matrix = matrix + 3 * jnp.eye(size, dtype=dtype)
        triangular = lx.MatrixLinearOperator(matrix, tag)
        for operator, dense in (
            (diag @ triangular, diag_matrix @ matrix),
            (triangular @ diag, matrix @ diag_matrix),
        ):
            assert check(operator)
            assert not other_check(operator)
            solver = lx.AutoLinearSolver(well_posed=True).select_solver(operator)
            assert isinstance(solver, lx.Triangular)
            solution = lx.linear_solve(operator, vector).value
            assert tree_allclose(solution, jnp.linalg.solve(dense, vector))
    # `Triangular` accepts a diagonal operator too.
    solution = lx.linear_solve(diag, vector, lx.Triangular()).value
    assert tree_allclose(solution, vector / jnp.diag(diag_matrix))


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_positive_semidefinite(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    not_positive_semidefinite = _setup(getkey, matrix)
    for operator in not_positive_semidefinite:
        assert not lx.is_positive_semidefinite(operator)

    positive_semidefinite = _setup(
        getkey, matrix.T.conj() @ matrix, lx.positive_semidefinite_tag
    )
    _assert_except_diag(
        lx.is_positive_semidefinite, positive_semidefinite, flip_cond=False
    )


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_negative_semidefinite(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    not_negative_semidefinite = _setup(getkey, matrix)
    for operator in not_negative_semidefinite:
        assert not lx.is_negative_semidefinite(operator)

    negative_semidefinite = _setup(
        getkey, -matrix.T.conj() @ matrix, lx.negative_semidefinite_tag
    )
    _assert_except_diag(
        lx.is_negative_semidefinite, negative_semidefinite, flip_cond=False
    )


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_semidefinite(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    not_semidefinite = _setup(getkey, matrix)
    for operator in not_semidefinite:
        assert not lx.is_semidefinite(operator)

    semidefinite = _setup(getkey, matrix.T.conj() @ matrix, lx.semidefinite_tag)
    _assert_except_diag(lx.is_semidefinite, semidefinite, flip_cond=False)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_semidefinite_implications(dtype, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    psd = matrix @ matrix.conj().T

    # A known sign implies the weaker, sign-agnostic `is_semidefinite`.
    assert lx.is_semidefinite(
        lx.MatrixLinearOperator(psd, lx.positive_semidefinite_tag)
    )
    assert lx.is_semidefinite(
        lx.MatrixLinearOperator(-psd, lx.negative_semidefinite_tag)
    )

    # But not the other way around: the weaker tag doesn't imply a known sign.
    ambiguous = lx.MatrixLinearOperator(psd, lx.semidefinite_tag)
    assert lx.is_semidefinite(ambiguous)
    assert not lx.is_positive_semidefinite(ambiguous)
    assert not lx.is_negative_semidefinite(ambiguous)

    # Semidefinite (of either sign) implies Hermitian, same as PSD/NSD.
    assert lx.is_hermitian(ambiguous)


def test_semidefinite_tag_propagation(getkey):
    # Semidefiniteness is preserved through transpose and inversion, negation, and
    # real (but not complex) scaling -- including scaling by a value whose sign isn't
    # known statically.
    assert lx.semidefinite_tag in lx.transpose_tags(frozenset({lx.semidefinite_tag}))
    assert lx.semidefinite_tag in invert_tags(frozenset({lx.semidefinite_tag}))

    def semidefinite_op():
        m = jr.normal(getkey(), (3, 3), dtype=jnp.complex128)
        psd = m @ m.conj().T
        return lx.MatrixLinearOperator(psd, lx.semidefinite_tag)

    op = semidefinite_op()
    assert lx.is_semidefinite(-op)  # negation preserves
    assert lx.is_semidefinite(op * 2.0)  # real scaling preserves
    assert lx.is_semidefinite(op * -2.0)  # ...regardless of the scalar's sign
    assert not lx.is_semidefinite(op * (1.0 + 1j))  # complex scaling does not

    @jax.jit
    def scale_by_traced(operator, scalar):
        scaled = operator * scalar
        # The specific sign is genuinely unknown at trace time...
        assert not lx.is_positive_semidefinite(scaled)
        assert not lx.is_negative_semidefinite(scaled)
        # ...but it's still recognised as semidefinite.
        return lx.is_semidefinite(scaled)

    assert scale_by_traced(op, jnp.asarray(-3.0))


def test_partial_isometry_tag_propagation(getkey):
    tag = lx.partial_isometry_tag
    # Preserved by transposition and by (pseudo)inversion, whose result is `A^H`.
    assert tag in lx.transpose_tags(frozenset({tag}))
    assert tag in invert_tags(frozenset({tag}))

    q, _ = jnp.linalg.qr(jr.normal(getkey(), (5, 3), dtype=jnp.complex128))
    tall = lx.MatrixLinearOperator(q, tag)  # orthonormal columns
    assert lx.is_partial_isometry(tall)
    assert not lx.is_partial_isometry(lx.MatrixLinearOperator(q))
    assert tag in lx.tags_from_checks(tall)
    assert tag not in lx.tags_from_checks(lx.MatrixLinearOperator(q))
    for op in (tall.T, tall.H, lx.conj(tall), lx.materialise(tall), -tall):
        assert lx.is_partial_isometry(op)
    assert lx.is_partial_isometry(
        lx.TaggedLinearOperator(lx.MatrixLinearOperator(q), tag)
    )
    assert lx.is_partial_isometry(lx.TaggedLinearOperator(tall, lx.MaxRankTag(3)))
    assert lx.is_partial_isometry(
        lx.invert(tall, lx.AutoLinearSolver(well_posed=False))
    )

    # Scaling preserves it only by a static unit-modulus scalar (or zero, which gives
    # the zero operator).
    assert lx.is_partial_isometry(tall * 1j)
    assert lx.is_partial_isometry(tall * -1.0)
    assert lx.is_partial_isometry(tall / 1j)
    assert lx.is_partial_isometry(tall * 0.0)
    assert not lx.is_partial_isometry(tall * 2.0)
    assert not lx.is_partial_isometry(tall / 2.0)

    @jax.jit
    def scale_by_traced(scalar):
        assert not lx.is_partial_isometry(tall * scalar)
        assert not lx.is_partial_isometry(tall / scalar)
        return scalar

    scale_by_traced(jnp.asarray(1.0))

    # The identity is one, whatever its input and output structures.
    struct = jax.ShapeDtypeStruct((4,), jnp.float64)
    other = {"a": jax.ShapeDtypeStruct((2, 2), jnp.float64)}
    assert lx.is_partial_isometry(lx.IdentityLinearOperator(struct))
    assert lx.is_partial_isometry(lx.IdentityLinearOperator(struct, other))

    # Neither sums nor tangents are partial isometries in general, nor structured
    # operators, whose values the tag check does not inspect.
    assert not lx.is_partial_isometry(tall + tall)
    assert not lx.is_partial_isometry(TangentLinearOperator(tall, tall))
    assert not lx.is_partial_isometry(lx.DiagonalLinearOperator(jnp.ones(3)))


def test_tag_bundles_are_flattened():
    matrix = jnp.eye(3)
    struct = jax.ShapeDtypeStruct((3,), jnp.float64)
    bundle = frozenset({lx.symmetric_tag, lx.full_rank_tag})
    for make in (
        lambda tags: lx.MatrixLinearOperator(matrix, tags),
        lambda tags: lx.PyTreeLinearOperator(matrix, struct, tags),
        lambda tags: lx.FunctionLinearOperator(lambda x: matrix @ x, struct, tags),
        lambda tags: lx.JacobianLinearOperator(
            lambda x, _: matrix @ x, jnp.zeros(3), tags=tags
        ),
        lambda tags: lx.TaggedLinearOperator(lx.MatrixLinearOperator(matrix), tags),
    ):
        op = make((bundle, lx.diagonal_tag))
        assert op.tags == {lx.symmetric_tag, lx.full_rank_tag, lx.diagonal_tag}
        op = make((lx.unitary_tag, lx.symmetric_tag))
        assert op.tags == {
            lx.partial_isometry_tag,
            lx.full_rank_tag,
            lx.symmetric_tag,
        }
        assert make(lx.unitary_tag).tags == lx.unitary_tag
        assert lx.is_partial_isometry(op) and lx.is_full_rank(op)
        # Only `frozenset`s are bundles: a tuple is not flattened.
        nested = (lx.symmetric_tag, lx.diagonal_tag)
        assert make((nested, lx.full_rank_tag)).tags == {nested, lx.full_rank_tag}


def test_is_unitary(getkey):
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (5, 5)))
    square = lx.MatrixLinearOperator(q, lx.unitary_tag)
    # Squareness is deliberately not required: orthonormal columns or rows count too.
    tall = lx.MatrixLinearOperator(q[:, :3], lx.unitary_tag)
    for op in (square, tall, tall.T, tall.H, -square, square.T):
        assert lx.is_unitary(op)
    struct = jax.ShapeDtypeStruct((4,), jnp.float64)
    assert lx.is_unitary(lx.IdentityLinearOperator(struct))
    # Both halves are needed.
    assert not lx.is_unitary(lx.MatrixLinearOperator(q, lx.partial_isometry_tag))
    assert not lx.is_unitary(lx.MatrixLinearOperator(q, lx.full_rank_tag))
    assert not lx.is_unitary(square * 2.0)
    assert not lx.is_unitary(lx.MatrixLinearOperator(q))


def test_partial_isometry_composition(getkey):
    tag = lx.partial_isometry_tag
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (5, 5)))
    # Without a rank bound, neither factor is known injective or surjective, and the
    # product need not be a partial isometry: two projectors onto non-orthogonal lines
    # compose to a contraction.
    u = jnp.array([1.0, 0.0])
    v = jnp.array([1.0, 1.0]) / jnp.sqrt(2.0)
    p_u = lx.MatrixLinearOperator(jnp.outer(u, u), tag)
    p_v = lx.MatrixLinearOperator(jnp.outer(v, v), tag)
    assert not lx.is_partial_isometry(p_u @ p_v)
    assert jnp.allclose(jnp.linalg.svd((p_u @ p_v).as_matrix())[1][0], jnp.sqrt(0.5))

    square = lx.MatrixLinearOperator(q, tag)
    assert not lx.is_partial_isometry(square @ square)
    orthogonal = lx.MatrixLinearOperator(q, (tag, lx.RankTag(5)))
    assert lx.is_partial_isometry(orthogonal @ orthogonal)

    # An isometry (injective) first factor, or a co-isometry (surjective) second
    # factor, suffices; the other factor may be any partial isometry.
    isometry = lx.MatrixLinearOperator(q[:, :3], (tag, lx.RankTag(3)))  # 5x3
    projector = lx.MatrixLinearOperator(jnp.diag(jnp.array([1.0, 1.0, 0.0])), tag)
    assert lx.is_partial_isometry(isometry @ projector)  # injective first
    assert lx.is_partial_isometry(projector @ isometry.T)  # surjective second
    assert not lx.is_partial_isometry(projector @ projector)  # rank unknown
    # Full rank is not enough for the first factor: it has to be full *column* rank.
    # A wide co-isometry is full rank, yet composed with a projector it contracts.
    co_isometry = lx.MatrixLinearOperator(
        jnp.array([[1.0, 1.0]]) / jnp.sqrt(2.0), (tag, lx.RankTag(1))
    )
    assert lx.is_full_rank(co_isometry)
    first_axis = lx.MatrixLinearOperator(jnp.diag(jnp.array([1.0, 0.0])), tag)
    assert not lx.is_partial_isometry(co_isometry @ first_axis)
    assert jnp.allclose(
        (co_isometry @ first_axis).as_matrix(), jnp.sqrt(0.5) * u[None, :]
    )
    for op in (isometry @ projector, projector @ isometry.T):
        s = jnp.linalg.svd(op.as_matrix(), compute_uv=False)
        assert jnp.allclose(s[s > 1e-8], 1.0)

    # Composing with the identity preserves it.
    identity = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((5,), jnp.float64))
    assert lx.is_partial_isometry(identity @ square)
    assert lx.is_partial_isometry(square @ identity)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_partial_isometry_semidefinite_matmul_shortcut(dtype, getkey):
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (5, 3), dtype=dtype))
    matrix = q @ q.conj().T
    tags = (lx.partial_isometry_tag, lx.positive_semidefinite_tag)
    projector = lx.MatrixLinearOperator(matrix, tags)
    # An orthogonal projector is idempotent...
    assert projector @ projector is projector
    # ...and a negated one squares to the projector.
    negated = lx.MatrixLinearOperator(
        -matrix, (lx.partial_isometry_tag, lx.negative_semidefinite_tag)
    )
    squared = negated @ negated
    assert isinstance(squared, lx.NegLinearOperator) and squared.operator is negated
    assert lx.is_positive_semidefinite(squared)
    assert tree_allclose(squared.as_matrix(), matrix)
    # Also for derived operators, e.g. the identity or a negation.
    identity = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((5,), dtype))
    assert identity @ identity is identity
    neg = -projector
    assert isinstance(neg @ neg, lx.NegLinearOperator)
    assert tree_allclose((neg @ neg).as_matrix(), matrix)

    # Not a shortcut: distinct (if equal) objects, a partial isometry that isn't
    # semidefinite, or a semidefinite operator that isn't a partial isometry.
    other = lx.MatrixLinearOperator(matrix, tags)
    assert isinstance(projector @ other, lx.ComposedLinearOperator)
    reflection = lx.MatrixLinearOperator(
        jnp.eye(5, dtype=dtype) - 2 * matrix,
        (lx.partial_isometry_tag, lx.hermitian_tag),
    )
    assert isinstance(reflection @ reflection, lx.ComposedLinearOperator)
    psd = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
    assert isinstance(psd @ psd, lx.ComposedLinearOperator)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_tridiagonal(dtype, getkey):
    diag1 = jr.normal(getkey(), (5,), dtype=dtype)
    diag2 = jr.normal(getkey(), (4,), dtype=dtype)
    diag3 = jr.normal(getkey(), (4,), dtype=dtype)
    op1 = lx.TridiagonalLinearOperator(diag1, diag2, diag3)
    op2 = lx.IdentityLinearOperator(jax.eval_shape(lambda: diag1))
    op3 = lx.MatrixLinearOperator(jnp.diag(diag1))
    assert lx.is_tridiagonal(op1)
    assert lx.is_tridiagonal(op2)
    assert not lx.is_tridiagonal(op3)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_is_circulant(dtype, getkey):
    column1 = jr.normal(getkey(), (5,), dtype=dtype)
    op1 = lx.CirculantLinearOperator(column1)
    assert lx.is_circulant(op1)

    # C1 + C2 is circulant
    column2 = jr.normal(getkey(), (5,), dtype=dtype)
    op2 = lx.CirculantLinearOperator(column2)
    assert lx.is_circulant(op1 + op2)
    assert jnp.allclose(lx.first_column(op1 + op2), column1 + column2)

    # C1 @ C2 is Circulant
    assert lx.is_circulant(op1 @ op2)
    assert jnp.allclose(
        lx.first_column(op1 @ op2), (op1.as_matrix() @ op2.as_matrix())[:, 0]
    )

    # C1 @ Diag is not circulant
    op3 = lx.DiagonalLinearOperator(column2)
    assert not lx.is_circulant(op1 @ op3)

    # Untagged
    op4 = lx.MatrixLinearOperator(op1.as_matrix())
    assert not lx.is_circulant(op4)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_tangent_as_matrix(dtype, getkey):
    def _list_setup(matrix):
        # Exclude jacrev operator: jac="bwd" uses custom_vjp which doesn't support JVP
        return [
            op
            for op in _setup(getkey, matrix)
            if not (isinstance(op, lx.JacobianLinearOperator) and op.jac == "bwd")
        ]

    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    t_matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    operators, t_operators = eqx.filter_jvp(_list_setup, (matrix,), (t_matrix,))
    for operator, t_operator in zip(operators, t_operators):
        t_operator = lx.TangentLinearOperator(operator, t_operator)
        if isinstance(operator, lx.DiagonalLinearOperator):
            assert jnp.allclose(operator.as_matrix(), jnp.diag(jnp.diag(matrix)))
            assert jnp.allclose(t_operator.as_matrix(), jnp.diag(jnp.diag(t_matrix)))
        else:
            assert jnp.allclose(operator.as_matrix(), matrix)
            assert jnp.allclose(t_operator.as_matrix(), t_matrix)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_materialise_function_linear_operator(dtype, getkey):
    x = (
        jr.normal(getkey(), (5, 9), dtype=dtype),
        jr.normal(getkey(), (3,), dtype=dtype),
    )
    input_structure = jax.eval_shape(lambda: x)
    fn = lambda x: {"a": jnp.broadcast_to(jnp.sum(x[0]), (1, 2))}
    output_structure = jax.eval_shape(fn, input_structure)
    operator = lx.FunctionLinearOperator(fn, input_structure)
    materialised_operator = lx.materialise(operator)
    assert materialised_operator.in_structure() == input_structure
    assert materialised_operator.out_structure() == output_structure
    assert isinstance(materialised_operator, lx.PyTreeLinearOperator)
    expected_struct = {
        "a": (
            jax.ShapeDtypeStruct((1, 2, 5, 9), dtype),
            jax.ShapeDtypeStruct((1, 2, 3), dtype),
        )
    }
    assert jax.eval_shape(lambda: materialised_operator.pytree) == expected_struct


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_pytree_transpose(dtype, getkey):
    out_struct = jax.eval_shape(
        lambda: ({"a": jnp.zeros((2, 3, 3), dtype=dtype)}, jnp.zeros((2,), dtype=dtype))
    )
    in_struct = jax.eval_shape(lambda: {"b": jnp.zeros((4,), dtype=dtype)})
    leaf1 = jr.normal(getkey(), (2, 3, 3, 4), dtype=dtype)
    leaf2 = jr.normal(getkey(), (2, 4), dtype=dtype)
    pytree = ({"a": {"b": leaf1}}, {"b": leaf2})
    operator = lx.PyTreeLinearOperator(pytree, out_struct)
    assert operator.in_structure() == in_struct
    assert operator.out_structure() == out_struct
    leaf1_T = jnp.moveaxis(leaf1, -1, 0)
    leaf2_T = jnp.moveaxis(leaf2, -1, 0)
    pytree_T = {"b": ({"a": leaf1_T}, leaf2_T)}
    operator_T = operator.T
    assert operator_T.in_structure() == out_struct
    assert operator_T.out_structure() == in_struct
    assert eqx.tree_equal(operator_T.pytree, pytree_T)  # pyright: ignore


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_T_symmetric_and_hermitian(dtype, getkey):
    # `.T` returns `self` for a symmetric operator and `conj(self)` for a Hermitian
    # one. Either way it must agree with `.transpose()`, as must `.H` with `Aᴴ`.
    matrix = jr.normal(getkey(), (3, 3), dtype=dtype)
    real = jnp.issubdtype(dtype, jnp.floating)
    for tag, structured in (
        (lx.symmetric_tag, matrix + matrix.T),
        (lx.hermitian_tag, matrix + matrix.conj().T),
    ):
        for operator in _setup(getkey, structured, tag):
            if isinstance(operator, lx.JacobianLinearOperator) and not real:
                continue  # `jac="bwd"` does not support complex dtypes
            if tag is lx.symmetric_tag or real:
                assert operator.T is operator
            # Not `structured`: e.g. an identity operator ignores the matrix.
            dense = operator.as_matrix()
            assert tree_allclose(operator.T.as_matrix(), dense.T)
            assert tree_allclose(operator.H.as_matrix(), dense.conj().T)
            # Within a sum, only the Hermitian part takes the shortcut.
            other = lx.MatrixLinearOperator(matrix)
            assert tree_allclose((operator + other).T.as_matrix(), (dense + matrix).T)


def test_T_hermitian_reverse_mode(getkey):
    # Reverse mode through a solve transposes the operator (and CG's state), which for
    # a Hermitian `FunctionLinearOperator` is now done by conjugating it.
    m = jr.normal(getkey(), (4, 4), dtype=jnp.complex128)
    matrix = m @ m.conj().T + jnp.eye(4, dtype=jnp.complex128)
    operator = lx.FunctionLinearOperator(
        lambda x: matrix @ x,
        jax.ShapeDtypeStruct((4,), jnp.complex128),
        lx.positive_semidefinite_tag,
    )
    vector = jr.normal(getkey(), (4,), dtype=jnp.complex128)
    cotangent = jr.normal(getkey(), (4,), dtype=jnp.complex128)
    solver = lx.CG(rtol=1e-12, atol=1e-12)
    _, vjp = jax.vjp(lambda b: lx.linear_solve(operator, b, solver).value, vector)
    (cotangent_vector,) = vjp(cotangent)
    assert tree_allclose(cotangent_vector, jnp.linalg.solve(matrix.T, cotangent))


def test_diagonal_tangent():
    diag = jnp.array([1.0, 2.0, 3.0])
    t_diag = jnp.array([4.0, 5.0, 6.0])

    def run(diag):
        op = lx.DiagonalLinearOperator(diag)
        out = lx.linear_solve(op, jnp.array([1.0, 1.0, 1.0]), solver=lx.Diagonal())
        return out.value

    jax.jvp(run, (diag,), (t_diag,))


def test_diagonal_solver_empty():
    diag = jnp.zeros((0,), dtype=jnp.float32)
    vector = jnp.zeros((0,), dtype=jnp.float32)
    op = lx.DiagonalLinearOperator(diag)
    out = lx.linear_solve(op, vector, solver=lx.Diagonal())
    assert out.value.shape == (0,)
    assert out.value.dtype == jnp.float32
    assert out.result == lx.RESULTS.successful


@pytest.mark.parametrize(
    "dtype", (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128)
)
def test_tridiagonal_diagonal_dtype(dtype):
    diag = jnp.array([2, 3, 4], dtype=dtype)
    vector = jnp.array([2, 6, 12], dtype=dtype)
    op = lx.DiagonalLinearOperator(diag)
    main_diag, lower_diag, upper_diag = lx.tridiagonal(op)
    assert main_diag.dtype == dtype
    assert lower_diag.dtype == dtype
    assert upper_diag.dtype == dtype
    out = lx.linear_solve(op, vector, solver=lx.Tridiagonal())
    assert out.value.dtype == dtype
    assert jnp.allclose(out.value, jnp.array([1, 2, 3], dtype=dtype))
    assert out.result == lx.RESULTS.successful


@pytest.mark.parametrize(
    "dtype", (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128)
)
@pytest.mark.parametrize("well_posed", (False, True))
def test_circulant_empty(dtype, well_posed):
    column = jnp.zeros((0,), dtype=dtype)
    vector = jnp.zeros((0,), dtype=dtype)
    op = lx.CirculantLinearOperator(column)

    mv = op.mv(vector)
    assert mv.shape == (0,)
    assert mv.dtype == dtype

    assert op.T.as_matrix().shape == (0, 0)

    diag = lx.diagonal(op)
    assert diag.shape == (0,)
    assert diag.dtype == dtype

    main, lower, upper = lx.tridiagonal(op)
    assert main.shape == (0,)
    assert lower.shape == (0,)
    assert upper.shape == (0,)

    mat_op = lx.MatrixLinearOperator(jnp.zeros((0, 0), dtype=dtype), lx.circulant_tag)
    pytree_op = lx.PyTreeLinearOperator(
        jnp.zeros((0, 0), dtype=dtype),
        jax.ShapeDtypeStruct((0,), dtype),
        lx.circulant_tag,
    )
    for empty_op in (mat_op, pytree_op):
        fc = lx.first_column(empty_op)
        assert fc.shape == (0,)
        assert fc.dtype == dtype

    rect_fc = lx.first_column(lx.MatrixLinearOperator(jnp.zeros((3, 0), dtype=dtype)))
    assert rect_fc.shape == (3,)
    assert rect_fc.dtype == dtype
    assert jnp.all(rect_fc == 0)

    solver = lx.Circulant(well_posed=well_posed)
    for test_op in (op, mat_op, pytree_op):
        out = lx.linear_solve(test_op, vector, solver=solver)
        assert out.value.shape == (0,)
        assert out.value.dtype == dtype
        assert out.result == lx.RESULTS.successful

        sign, lad = lx.slogdet(test_op, solver=solver)
        real_dtype = jnp.finfo(dtype).dtype
        assert sign.shape == ()
        assert sign.dtype == dtype
        assert sign == 1
        assert lad.shape == ()
        assert lad.dtype == real_dtype
        assert lad == 0

    # Verify JVP through linear_solve and grad through slogdet on zero-size circulant.
    def solve_fn(c, b):
        return lx.linear_solve(lx.CirculantLinearOperator(c), b, solver=solver).value

    primal, tangent = jax.jvp(solve_fn, (column, vector), (column, vector))
    assert primal.shape == (0,)
    assert tangent.shape == (0,)
    assert tangent.dtype == dtype

    grad_lad = jax.grad(
        lambda c: lx.slogdet(lx.CirculantLinearOperator(c), solver=solver)[1]
    )(column)
    assert grad_lad.shape == (0,)
    assert grad_lad.dtype == dtype


@pytest.mark.parametrize("dtype", (jnp.float32, jnp.complex128))
def test_identity_with_different_structures(dtype):
    # Same number of elements, laid out differently across the PyTree.
    structure1 = (
        jax.ShapeDtypeStruct((), dtype),
        jax.ShapeDtypeStruct((2, 3), jnp.float16),
    )
    structure2 = {"a": jax.ShapeDtypeStruct((7,), dtype)}
    op1 = lx.IdentityLinearOperator(structure1, structure2)
    op2 = lx.IdentityLinearOperator(structure2, structure1)

    assert op1.T == op2
    assert jnp.array_equal(op1.as_matrix(), jnp.eye(7, dtype=dtype))
    assert op1.in_size() == 7
    assert op1.out_size() == 7
    vec1 = (
        jnp.array(1.0, dtype=dtype),
        jnp.array([[2, 3, 4], [5, 6, 7]], dtype=jnp.float16),
    )
    vec2 = {"a": jnp.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=dtype)}
    assert tree_allclose(op1.mv(vec1), vec2)
    # Unlike the truncating behaviour this replaced, the round trip is exact.
    assert tree_allclose(op2.mv(vec2), vec1)


def test_identity_must_be_square():
    structure1 = (
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct((2, 3), jnp.float16),
    )
    structure2 = {"a": jax.ShapeDtypeStruct((5,), jnp.float32)}
    with pytest.raises(ValueError, match="same number of elements"):
        lx.IdentityLinearOperator(structure1, structure2)


@pytest.mark.parametrize("dtype", (jnp.float32, jnp.float64, jnp.complex128))
def test_identity_diagonal_dtype(dtype):
    # These used to fall back to the default floating dtype, which then blew up under
    # strict dtype promotion when combined with a non-default-dtype operator.
    operator = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((3,), dtype))
    assert lx.diagonal(operator).dtype == dtype
    assert all(x.dtype == dtype for x in lx.tridiagonal(operator))
    assert operator.as_matrix().dtype == dtype


@pytest.mark.parametrize("dtype", (jnp.float32, jnp.float64, jnp.complex128))
def test_unit_diagonal_dtype_matches_untagged(dtype, getkey):
    # The has_unit_diagonal fast path (`in_dtype`/`in_size`) must agree, dtype
    # included, with the ordinary is_diagonal/materialise route taken when the
    # operator isn't tagged -- not just agree on values.
    size = 4
    in_struct = jax.ShapeDtypeStruct((size,), dtype)
    tagged = lx.FunctionLinearOperator(
        lambda x: x, in_struct, tags=lx.unit_diagonal_tag
    )
    untagged = lx.FunctionLinearOperator(lambda x: x, in_struct)
    fast_path = lx.diagonal(tagged)
    slow_path = lx.diagonal(untagged)
    assert fast_path.dtype == slow_path.dtype
    assert jnp.allclose(fast_path, slow_path)


def test_unit_diagonal_mixed_dtype_structure():
    # The has_unit_diagonal fast path (`in_dtype`/`in_size`) must promote across
    # leaves the same way `IdentityLinearOperator` does, or this blows up under
    # strict dtype promotion. Unlike `test_unit_diagonal_dtype_matches_untagged`, this
    # can't be cross-checked against the untagged form: `materialise` itself builds
    # its basis via a plain (non-"standard"-promoting) `ravel_pytree`, so it has the
    # same failure mode for a genuinely mixed-dtype structure -- a separate,
    # pre-existing limitation, not something introduced by the fast path here.
    in_struct = {
        "a": jax.ShapeDtypeStruct((2,), jnp.float32),
        "b": jax.ShapeDtypeStruct((3,), jnp.float64),
    }
    operator = lx.FunctionLinearOperator(
        lambda x: x, in_struct, tags=lx.unit_diagonal_tag
    )
    assert jnp.allclose(lx.diagonal(operator), jnp.ones(5))
    assert lx.trace(operator) == 5


@pytest.mark.parametrize("shape", ((3, 5), (5, 3)))
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_unit_diagonal_rectangular(shape, dtype, getkey):
    # A rectangular operator's diagonal has `min(out_size, in_size)` elements, as
    # `jnp.diag` of its matrix does.
    size = min(shape)
    matrix = jr.normal(getkey(), shape, dtype=dtype)
    matrix = matrix.at[jnp.arange(size), jnp.arange(size)].set(1)
    for operator in _setup(getkey, matrix, lx.unit_diagonal_tag):
        assert lx.has_unit_diagonal(operator)
        assert tree_allclose(lx.diagonal(operator), jnp.diag(matrix))


def test_compose_identity_with_different_structures():
    structure1 = (
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct((2,), jnp.float32),
    )
    structure2 = {"a": jax.ShapeDtypeStruct((3,), jnp.float32)}
    op1 = lx.IdentityLinearOperator(structure1, structure2)
    diagonal = lx.DiagonalLinearOperator(
        (
            jnp.array(2.0, dtype=jnp.float32),
            jnp.array([3.0, 4.0], dtype=jnp.float32),
        )
    )

    # Diagonal, but the composition does not land back in `structure1`, so it is not
    # symmetric and must not be rejected for having mismatched structures.
    composed = op1 @ diagonal
    assert lx.is_diagonal(composed)
    assert not lx.is_symmetric(composed)
    assert jnp.allclose(
        composed.as_matrix(), jnp.diag(jnp.array([2.0, 3.0, 4.0], dtype=jnp.float32))
    )
    vector = {"a": jnp.array([2.0, 6.0, 12.0], dtype=jnp.float32)}
    solution = lx.linear_solve(composed, vector).value
    assert tree_allclose(
        solution,
        (
            jnp.array(1.0, dtype=jnp.float32),
            jnp.array([2.0, 3.0], dtype=jnp.float32),
        ),
    )

    # But composing back to `structure1` is genuinely symmetric, even though neither
    # operand has matching input and output structures.
    op2 = lx.IdentityLinearOperator(structure2, structure1)
    round_trip = op2 @ op1
    assert lx.is_symmetric(round_trip)
    assert jnp.array_equal(round_trip.as_matrix(), jnp.eye(3, dtype=jnp.float32))


def test_identity_solve_with_different_structures():
    structure1 = (
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct((2, 3), jnp.float32),
    )
    structure2 = {"a": jax.ShapeDtypeStruct((7,), jnp.float32)}
    operator = lx.IdentityLinearOperator(structure1, structure2)
    vector = {"a": jnp.arange(1.0, 8.0, dtype=jnp.float32)}
    expected = (
        jnp.array(1.0, dtype=jnp.float32),
        jnp.array([[2, 3, 4], [5, 6, 7]], dtype=jnp.float32),
    )
    # The solution lives in the operator's in-structure, not its out-structure.
    solution = lx.linear_solve(operator, vector).value
    assert tree_allclose(solution, expected)
    assert tree_allclose(operator.mv(solution), vector)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_zero_pytree_as_matrix(dtype):
    a = jnp.array([], dtype=dtype).reshape(2, 1, 0, 2, 1, 0)
    struct = jax.ShapeDtypeStruct((2, 1, 0), a.dtype)
    op = lx.PyTreeLinearOperator(a, struct)
    assert op.as_matrix().shape == (0, 0)


def test_jacrev_operator():
    # Test that custom_vjp is respected. The custom backward multiplies by 3
    # instead of the true derivative (which would be 2).
    # This tests that lineax uses the custom_vjp, not the true derivative.
    @jax.custom_vjp
    def f(x, _):
        return dict(foo=x["bar"] * 2)  # forward: multiply by 2

    def f_fwd(x, _):
        return f(x, None), None

    def f_bwd(_, g):
        # Custom backward: multiply by 3 (not the true derivative 2)
        # This must be linear in g for linear_transpose to work correctly.
        return dict(bar=g["foo"] * 3), None

    f.defvjp(f_fwd, f_bwd)

    x = dict(bar=jnp.arange(2.0))
    rev_op = lx.JacobianLinearOperator(f, x, jac="bwd")
    # Jacobian is 3*I (from custom backward, not 2*I from true derivative)
    as_matrix = jnp.array([[3.0, 0.0], [0.0, 3.0]])
    assert tree_allclose(rev_op.as_matrix(), as_matrix)

    y = dict(bar=jnp.arange(2.0) + 1)  # y = [1, 2]
    true_out = dict(foo=jnp.array([3.0, 6.0]))  # 3*I @ [1, 2] = [3, 6]
    for op in (rev_op, lx.materialise(rev_op)):
        out = op.mv(y)
        assert tree_allclose(out, true_out)

    fwd_op = lx.JacobianLinearOperator(f, x, jac="fwd")
    with pytest.raises(TypeError, match="can't apply forward-mode autodiff"):
        fwd_op.mv(y)
    with pytest.raises(TypeError, match="can't apply forward-mode autodiff"):
        lx.materialise(fwd_op)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_circulant_tags_preserved(dtype, getkey):
    # Palindromic column -> symmetric, and eigenvalues [6.5, 3.5, 2.5, 3.5] > 0,
    # so the tags below are truthful rather than merely asserted.
    column = jnp.array([4.0, 1.0, 0.5, 1.0], dtype=dtype)

    # `CirculantLinearOperator` takes no tags of its own, so extra properties are
    # declared by wrapping. `TaggedLinearOperator` unions its tags with the inner
    # operator's checks, so circulance survives alongside the declared tag.
    op = lx.TaggedLinearOperator(
        lx.CirculantLinearOperator(column), lx.positive_semidefinite_tag
    )
    assert lx.is_positive_semidefinite(op.T)
    assert lx.is_positive_semidefinite(lx.conj(op))
    assert lx.is_circulant(op.T)
    assert lx.is_circulant(lx.conj(op))
    # The wrapper must not cost us the cheap first-column extraction.
    assert jnp.allclose(lx.first_column(op), column)

    op_sym = lx.TaggedLinearOperator(
        lx.CirculantLinearOperator(column), lx.symmetric_tag
    )
    assert lx.is_symmetric(op_sym.T)


@pytest.mark.parametrize("periodic", (False, True))
def test_materialise_structured_array(periodic):
    def stencil(x):
        v = jnp.pad(x.ravel(), 1, mode="wrap" if periodic else "constant")
        return 3 * x - (v[:-2] + v[2:]).reshape(x.shape)

    x = jnp.arange(6.0).reshape(3, 2)
    structure = jax.ShapeDtypeStruct(x.shape, x.dtype)
    tag = lx.circulant_tag if periodic else lx.tridiagonal_tag
    operator = lx.materialise(lx.FunctionLinearOperator(stencil, structure, tag))
    assert operator.in_structure() == structure
    assert operator.out_structure() == structure
    assert jnp.allclose(operator.mv(x), stencil(x))


@pytest.mark.parametrize(
    "dtype", (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128)
)
@pytest.mark.parametrize("left", (False, True))
@pytest.mark.parametrize("kind", ("dense", "diagonal", "tridiagonal", "circulant"))
def test_materialise_reshaping_identity(dtype, left, kind):
    if kind == "dense":
        matrix = jnp.array([[4, 1, 0.5], [-0.5, 3, 1], [1, 0.5, 2]], dtype)
        tags = ()
    elif kind == "diagonal":
        matrix = jnp.diag(jnp.array([2, 3, 4], dtype))
        tags = lx.diagonal_tag
    elif kind == "tridiagonal":
        matrix = jnp.array([[4, 1, 0], [-0.5, 3, 0.75], [0, 0.5, 2]], dtype)
        tags = lx.tridiagonal_tag
    else:
        matrix = jnp.array([[4, 0.5, 1], [1, 4, 0.5], [0.5, 1, 4]], dtype)
        tags = lx.circulant_tag
    flat = jax.ShapeDtypeStruct((3,), dtype)
    tree = (jax.ShapeDtypeStruct((), dtype), {"v": jax.ShapeDtypeStruct((2,), dtype)})
    pack = lambda x: (x[0], {"v": x[1:]})
    operator = lx.MatrixLinearOperator(matrix, tags)
    vector = jnp.array([1, 2, 3], dtype)
    expected = matrix @ vector
    if left:
        operator = lx.IdentityLinearOperator(flat, tree) @ operator
        expected = pack(expected)
    else:
        operator = operator @ lx.IdentityLinearOperator(tree, flat)
        vector = pack(vector)
    materialised = lx.materialise(operator)
    assert eqx.tree_equal(materialised.in_structure(), operator.in_structure())
    assert eqx.tree_equal(materialised.out_structure(), operator.out_structure())
    for op in (operator, materialised):
        assert tree_allclose(op.mv(vector), expected)
        assert tree_allclose(eqx.filter_jit(op.mv)(vector), expected)


@pytest.mark.parametrize(
    "dtype", (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128)
)
@pytest.mark.parametrize("left", (False, True))
def test_normal_solve_reshaping_identity(dtype, left):
    matrix = jnp.array([[3, 1], [1, 2]], dtype)
    flat = jax.ShapeDtypeStruct((2,), dtype)
    tree = {"v": flat}
    operator = lx.MatrixLinearOperator(matrix)
    expected = jnp.array([1, 2], dtype)
    vector = matrix @ expected
    if left:
        operator = lx.IdentityLinearOperator(flat, tree) @ operator
        vector = {"v": vector}
    else:
        operator = operator @ lx.IdentityLinearOperator(tree, flat)
        expected = {"v": expected}

    def solve(vector):
        return lx.linear_solve(operator, vector, lx.Normal(lx.Cholesky())).value

    assert tree_allclose(solve(vector), expected)
    assert tree_allclose(eqx.filter_jit(solve)(vector), expected)
    _, tangent = eqx.filter_jvp(solve, (vector,), (vector,))
    assert tree_allclose(tangent, expected)


@pytest.mark.parametrize("scalar_type", (complex, np.complex128, np.asarray))
@pytest.mark.parametrize("divide", (False, True))
@pytest.mark.parametrize("value", (1 + 0j, 1 + 2j, -1 + 2j, 2j))
def test_complex_scalar_structure(scalar_type, divide, value):
    scalar = scalar_type(value)
    operator = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((3,), jnp.complex128))
    operator = operator / scalar if divide else operator * scalar
    assert lx.has_unit_diagonal(operator) == (value == 1)
    assert not lx.is_positive_semidefinite(operator)
    assert not lx.is_negative_semidefinite(operator)
    assert lx.max_rank(operator) == 3


@pytest.mark.parametrize("scalar_type", (complex, np.complex128, np.asarray))
@pytest.mark.parametrize("divide", (False, True))
@pytest.mark.parametrize("triangular", (False, True))
@pytest.mark.parametrize("value", (1 + 0j, 1 + 2j))
def test_complex_scalar_cached_solve(scalar_type, divide, triangular, value):
    scalar = scalar_type(value)
    matrix = np.eye(3, dtype=np.complex128)
    if triangular:
        matrix[0, 1] = 0.5 + 0.25j
        matrix[1, 2] = -0.75j
        operator = lx.MatrixLinearOperator(
            jnp.asarray(matrix),
            tags=(lx.upper_triangular_tag, lx.unit_diagonal_tag),
        )
        solver = lx.Triangular()
    else:
        operator = lx.DiagonalLinearOperator(jnp.ones(3, dtype=jnp.complex128))
        solver = lx.Diagonal()
    operator = operator / scalar if divide else operator * scalar
    scaled_matrix = matrix / value if divide else matrix * value
    vector = np.array([3 + 1j, 2 - 1j, -1 + 0.5j])
    expected = np.linalg.solve(scaled_matrix, vector)
    state = solver.init(operator, {})

    def solve(vector):
        return lx.linear_solve(operator, vector, solver, state=state).value

    np.testing.assert_allclose(solve(jnp.asarray(vector)), expected, atol=1e-12)
    np.testing.assert_allclose(
        jax.jit(solve)(jnp.asarray(vector)), expected, atol=1e-12
    )
    # The derivative in an RHS direction is another solve with that direction.
    direction = np.array([0.5j, 1 - 2j, 3 + 1j])
    _, tangent = jax.jvp(solve, (jnp.asarray(vector),), (jnp.asarray(direction),))
    np.testing.assert_allclose(
        tangent, np.linalg.solve(scaled_matrix, direction), atol=1e-12
    )


@pytest.mark.parametrize("scalar_type", (float, np.float64, np.asarray))
@pytest.mark.parametrize("value", (-1, 0, 1, 2))
def test_real_scalar_structure(scalar_type, value):
    operator = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((1,), jnp.float64))
    scalar = scalar_type(value)
    scaled = operator * scalar
    assert lx.has_unit_diagonal(scaled) == (value == 1)
    assert lx.is_positive_semidefinite(scaled) == (value >= 0)
    assert lx.is_negative_semidefinite(scaled) == (value <= 0)
    if value != 0:
        divided = operator / scalar
        assert lx.has_unit_diagonal(divided) == (value == 1)
        assert lx.is_positive_semidefinite(divided) == (value > 0)
        assert lx.is_negative_semidefinite(divided) == (value < 0)


@pytest.mark.parametrize("scalar_type", (float, np.float64, np.asarray))
@pytest.mark.parametrize("value", (0.0, -0.0))
def test_zero_scalar_structure(scalar_type, value):
    scalar = scalar_type(value)

    # Non-square and reshaping operators are never Hermitian, symmetric, or
    # semidefinite, even when scaled by zero.
    rect = lx.MatrixLinearOperator(jnp.ones((3, 5), dtype=jnp.float64)) * scalar
    reshaping = (
        lx.IdentityLinearOperator(
            jax.ShapeDtypeStruct((4,), jnp.float64),
            jax.ShapeDtypeStruct((2, 2), jnp.float64),
        )
        * scalar
    )
    for op in (rect, reshaping):
        assert not lx.is_positive_semidefinite(op)
        assert not lx.is_negative_semidefinite(op)
        assert not lx.is_semidefinite(op)
        assert not lx.is_hermitian(op)
        assert not lx.is_symmetric(op)
        assert lx.rank_range(op) == (0, 0)

    # A zero-scaled operator with matching structures is the zero operator on X -> X,
    # so all of PSD, NSD, semidefinite, Hermitian, and symmetric hold consistently.
    for dtype in (jnp.float64, jnp.complex128):
        matrix = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=dtype)
        if jnp.issubdtype(dtype, jnp.complexfloating):
            matrix = matrix + 1j * jnp.array([[0.5, -1.0], [2.0, -0.5]], dtype=dtype)
        zero_sq = lx.MatrixLinearOperator(matrix) * scalar
        assert lx.is_positive_semidefinite(zero_sq)
        assert lx.is_negative_semidefinite(zero_sq)
        assert lx.is_semidefinite(zero_sq)
        assert lx.is_hermitian(zero_sq)
        assert lx.is_symmetric(zero_sq)
        assert lx.rank_range(zero_sq) == (0, 0)
        x = jnp.array([1.0, 2.0], dtype=dtype)
        with jax.numpy_dtype_promotion("standard"):
            assert lx.inv_quad(zero_sq, x, solver=lx.SVD()) == 0.0


@pytest.mark.parametrize("scalar_type", (float, np.float64, np.asarray))
@pytest.mark.parametrize("value", (float("nan"), float("inf"), float("-inf")))
def test_nonfinite_scalar_structure(scalar_type, value):
    scalar = scalar_type(value)
    op = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((3,), jnp.float64))
    scaled = op * scalar
    assert not lx.is_positive_semidefinite(scaled)
    assert not lx.is_negative_semidefinite(scaled)
    assert not lx.is_partial_isometry(scaled)
    assert lx.rank_range(scaled) == (0, 3)

    divided = op / scalar
    assert not lx.is_positive_semidefinite(divided)
    assert not lx.is_negative_semidefinite(divided)

    if np.isnan(value):
        sol = lx.linear_solve(
            scaled, jnp.ones(3, dtype=jnp.float64), solver=lx.SVD(), throw=False
        )
        assert sol.result == lx.RESULTS.singular
        assert bool(jnp.all(jnp.isnan(sol.value)))


@pytest.mark.parametrize("scalar_type", (complex, np.complex128, np.asarray))
def test_imaginary_scalar_cached_svd(scalar_type):
    operator = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((3,), jnp.complex128))
    operator = operator * scalar_type(2j)
    solver = lx.SVD()
    state = solver.init(operator, {})
    vector = jnp.array([1 + 2j, -3j, 4 - 1j])
    solution = lx.linear_solve(operator, vector, solver, state=state).value
    np.testing.assert_allclose(solution, np.asarray(vector) / (2j), atol=1e-12)
    assert lx.max_rank(operator) == 3


# A diagonal tag implies symmetry only when the input and output structures match: a
# diagonal operator may also reshape, as a reshaping `IdentityLinearOperator` does.
def _reshaping_diagonal_operators(dtype):
    flat = jax.ShapeDtypeStruct((3,), dtype)
    diag = jnp.array([2, 4, 8], dtype)
    fn = lambda x: {"v": diag * x}
    return diag, {
        "function": lx.FunctionLinearOperator(fn, flat, lx.diagonal_tag),
        "pytree": lx.PyTreeLinearOperator(
            {"v": jnp.diag(diag)}, {"v": flat}, lx.diagonal_tag
        ),
        "jacobian": lx.JacobianLinearOperator(
            lambda x, _: fn(x), jnp.ones(3, dtype), None, lx.diagonal_tag
        ),
        "tagged": lx.TaggedLinearOperator(
            lx.FunctionLinearOperator(fn, flat), lx.diagonal_tag
        ),
    }


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize("kind", ("function", "pytree", "jacobian", "tagged"))
def test_reshaping_diagonal_operator(dtype, kind):
    diag, operators = _reshaping_diagonal_operators(dtype)
    operator = operators[kind]
    assert lx.is_diagonal(operator)
    assert not lx.is_symmetric(operator)
    assert not lx.is_hermitian(operator)
    assert tree_allclose(lx.diagonal(operator), diag)
    assert tree_allclose(lx.tridiagonal(operator)[0], diag)

    x = jnp.array([1, 2, 3], dtype)
    b = {"v": diag * x}
    solver = lx.AutoLinearSolver(well_posed=True)
    assert isinstance(solver.select_solver(operator), lx.Diagonal)
    assert tree_allclose(lx.linear_solve(operator, b).value, x)

    transpose = operator.T
    assert eqx.tree_equal(transpose.in_structure(), operator.out_structure())
    assert eqx.tree_equal(transpose.out_structure(), operator.in_structure())
    assert tree_allclose(transpose.mv(b), diag * b["v"])
    assert tree_allclose(lx.materialise(operator).mv(x), b)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_diagonal_tag_symmetric_with_matching_structures(dtype):
    struct = jax.ShapeDtypeStruct((3,), dtype)
    diag = jnp.array([2, 4, 8], dtype)
    real = not jnp.issubdtype(dtype, jnp.complexfloating)
    function = lx.FunctionLinearOperator(lambda x: diag * x, struct, lx.diagonal_tag)
    tagged = lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(jnp.diag(diag)), lx.diagonal_tag
    )
    for operator in (function, tagged):
        assert lx.is_symmetric(operator)
        assert lx.is_hermitian(operator) == real
    # The symmetric shortcut: no need to transpose the function.
    assert function.T is function


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize(
    "tag", (lx.symmetric_tag, lx.hermitian_tag, lx.positive_semidefinite_tag)
)
def test_reshaping_operator_impossible_tags(dtype, tag):
    # Unlike a diagonal tag, these promise properties that require matching input
    # and output structures, so they are rejected at construction.
    flat = jax.ShapeDtypeStruct((3,), dtype)
    with pytest.raises(ValueError, match="must have matching input and output"):
        lx.FunctionLinearOperator(lambda x: {"v": x}, flat, (lx.diagonal_tag, tag))
    with pytest.raises(ValueError, match="must have matching input and output"):
        lx.TaggedLinearOperator(
            lx.FunctionLinearOperator(lambda x: {"v": x}, flat), tag
        )


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_diagonal_tag_requires_square(dtype):
    with pytest.raises(ValueError, match="must be square"):
        lx.MatrixLinearOperator(jnp.ones((4, 3), dtype), lx.diagonal_tag)
    with pytest.raises(ValueError, match="must be square"):
        lx.TaggedLinearOperator(
            lx.MatrixLinearOperator(jnp.ones((4, 3), dtype)), lx.diagonal_tag
        )


@pytest.mark.parametrize(
    "tag",
    (
        lx.tridiagonal_tag,
        lx.circulant_tag,
        lx.lower_triangular_tag,
        lx.upper_triangular_tag,
    ),
)
@pytest.mark.parametrize("construction", ("matrix", "function", "tagged"))
def test_structured_tags_require_square(tag, construction):
    with pytest.raises(ValueError, match="must be square"):
        if construction == "matrix":
            lx.MatrixLinearOperator(jnp.ones((3, 4)), tag)
        elif construction == "function":
            lx.FunctionLinearOperator(
                lambda x: jnp.concatenate([x, x[:1]]),
                jax.ShapeDtypeStruct((3,), jnp.float64),
                tag,
            )
        else:
            lx.TaggedLinearOperator(lx.MatrixLinearOperator(jnp.ones((3, 4))), tag)


class _TridiagonalOperator(_CustomMatrixOperator):
    pass


@lx.is_tridiagonal.register(_TridiagonalOperator)
def _(_operator):
    return True


def test_registered_structure_requires_square():
    # The square requirement follows the property checks, not just the tags, so it
    # also applies to a custom operator that registers the property directly.
    _TridiagonalOperator(jnp.eye(3))
    with pytest.raises(ValueError, match="A tridiagonal operator must be square"):
        _TridiagonalOperator(jnp.ones((4, 3)))


def _mixed_operator(matrix, in_dtypes, out_dtypes, make):
    """An operator on PyTrees, that takes the real part wherever the output is real."""

    def fn(x):
        y = matrix @ jnp.concatenate([v.astype(jnp.complex128) for v in x])
        pieces = jnp.split(y, len(out_dtypes))
        return tuple(
            p if jnp.issubdtype(d, jnp.complexfloating) else p.real
            for p, d in zip(pieces, out_dtypes)
        )

    size = matrix.shape[1] // len(in_dtypes)
    structure = tuple(jax.ShapeDtypeStruct((size,), d) for d in in_dtypes)
    if make == "function":
        return lx.FunctionLinearOperator(fn, structure)
    elif make == "not transposable":

        def loop_fn(x):
            zeros = jtu.tree_map(jnp.zeros_like, x)
            # The trip count is not known at compile time.
            cond = lambda carry: carry[0] < 1
            body = lambda carry: (carry[0] + 1, x)
            return fn(jax.lax.while_loop(cond, body, (0, zeros))[1])

        return lx.FunctionLinearOperator(loop_fn, structure)
    else:
        x = jtu.tree_map(lambda s: jnp.ones(s.shape, s.dtype), structure)
        return lx.JacobianLinearOperator(lambda x, _: fn(x), x, jac=make)


_f64, _c128 = jnp.float64, jnp.complex128


@pytest.mark.parametrize("shape", ((4, 4), (4, 2), (12, 4), (2, 2)))
@pytest.mark.parametrize("make", ("function", "not transposable", "fwd", "bwd"))
@pytest.mark.parametrize("out_dtypes", ((_f64,), (_c128,), (_f64, _c128)))
@pytest.mark.parametrize("in_dtypes", ((_f64,), (_c128,), (_f64, _c128)))
def test_materialise_mixed_complex_real(in_dtypes, out_dtypes, make, shape, getkey):
    matrix = jr.normal(getkey(), shape, dtype=_c128)
    operator = _mixed_operator(matrix, in_dtypes, out_dtypes, make)
    # The imaginary part does not matter for a real input and a real output.
    real_rows = jnp.repeat(jnp.array([d == _f64 for d in out_dtypes]), shape[0])
    real_rows = real_rows[:: len(out_dtypes)]
    real_cols = jnp.repeat(jnp.array([d == _f64 for d in in_dtypes]), shape[1])
    real_cols = real_cols[:: len(in_dtypes)]
    both_real = real_rows[:, None] & real_cols[None, :]
    expected = jnp.where(both_real, matrix.real.astype(_c128), matrix)
    if set(in_dtypes) == set(out_dtypes) == {_f64}:
        expected = expected.real

    x = tuple(jr.normal(getkey(), s.shape, s.dtype) for s in operator.in_structure())
    y = tuple(jr.normal(getkey(), s.shape, s.dtype) for s in operator.out_structure())
    if _c128 in in_dtypes and _f64 in out_dtypes:
        # This uses the transpose, which must exist and have a matrix.
        if _f64 in in_dtypes and _c128 in out_dtypes:
            error = "only linear over the real"
        elif make == "not transposable":
            error = "Reverse-mode differentiation does not work"
        else:
            error = None
        if error is not None:
            with pytest.raises(ValueError, match=error):
                lx.materialise(operator)
            return
    materialised = lx.materialise(operator)
    assert materialised.in_structure() == operator.in_structure()
    assert materialised.out_structure() == operator.out_structure()
    assert tree_allclose(materialised.mv(x), operator.mv(x))
    conj_x = jtu.tree_map(jnp.conj, x)
    conj_out = jtu.tree_map(jnp.conj, operator.mv(conj_x))
    assert tree_allclose(lx.conj(materialised).mv(x), conj_out)
    if make != "not transposable":
        assert tree_allclose(materialised.T.mv(y), operator.T.mv(y))

    if _c128 in in_dtypes and _f64 in out_dtypes:
        for op in (operator, materialised):
            for fn in (lambda op: op.as_matrix(), lx.diagonal, lx.first_column):
                with pytest.raises(ValueError, match="only linear over the real"):
                    fn(op)
    else:
        for op in (operator, materialised):
            assert tree_allclose(op.as_matrix(), expected)
            assert tree_allclose(lx.first_column(op), expected[:, 0])
    if not (_f64 in in_dtypes and _c128 in out_dtypes):
        assert tree_allclose(materialised.T.as_matrix(), expected.T)


def test_diagonal_mixed_complex_real(getkey):
    # This maps real to real, and complex to complex, so it has a matrix.
    d = (jr.normal(getkey(), (2,)), jr.normal(getkey(), (3,), dtype=_c128))
    operator = lx.FunctionLinearOperator(
        lambda x: (d[0] * x[0], d[1] * x[1]), jax.eval_shape(lambda: d), lx.diagonal_tag
    )
    expected = jnp.concatenate([d[0].astype(_c128), d[1]])
    assert tree_allclose(lx.diagonal(operator), expected)
    assert tree_allclose(operator.as_matrix(), jnp.diag(expected))


@pytest.mark.parametrize("tag", (lx.diagonal_tag, lx.tridiagonal_tag))
def test_extract_complex_to_real(tag):
    structure = jax.ShapeDtypeStruct((3,), _c128)
    operator = lx.FunctionLinearOperator(lambda x: x.real, structure, tag)
    for fn in (lx.diagonal, lx.tridiagonal):
        with pytest.raises(ValueError, match="only linear over the real"):
            fn(operator)


@pytest.mark.parametrize("structure", ("diagonal", "size one", "scaled", "divided"))
def test_real_gram_of_real_to_complex(structure, getkey):
    n = 1 if structure == "size one" else 3
    matrix = jr.normal(getkey(), (n, n), dtype=_c128)
    tags = ()
    if structure == "diagonal":
        matrix = jnp.diag(jnp.diag(matrix))
        tags = lx.diagonal_tag
    operator = lx.FunctionLinearOperator(
        lambda x: matrix @ x.astype(_c128), jax.ShapeDtypeStruct((n,), _f64), tags
    )
    if structure == "scaled":
        operator, matrix = operator * (1 + 2j), matrix * (1 + 2j)
    elif structure == "divided":
        operator, matrix = operator / (1 + 2j), matrix / (1 + 2j)
    y = jr.normal(getkey(), (n,), dtype=_c128)
    assert tree_allclose(operator.H.mv(y), (matrix.conj().T @ y).real)

    gram = operator.H @ operator
    expected = (matrix.conj().T @ matrix).real
    x = jr.normal(getkey(), (n,))
    assert tree_allclose(gram.as_matrix(), expected)
    assert tree_allclose(gram.mv(x), expected @ x)
    assert tree_allclose(lx.materialise(gram).mv(x), expected @ x)
    assert tree_allclose(lx.diagonal(gram), jnp.diag(expected))
    if lx.is_tridiagonal(gram):
        assert tree_allclose(lx.tridiagonal(gram)[0], jnp.diag(expected))
    for solver in (lx.AutoLinearSolver(well_posed=True), lx.LU()):
        out = lx.linear_solve(gram, x, solver).value
        assert tree_allclose(out, jnp.linalg.solve(expected, x))


def test_real_pytree_operator_complex_input(getkey):
    # The input does not match the operator, but don't discard its imaginary part.
    matrix = jr.normal(getkey(), (3, 2), dtype=_f64)
    operator = lx.PyTreeLinearOperator(matrix, jax.ShapeDtypeStruct((3,), _f64))
    x = jr.normal(getkey(), (2,), dtype=_c128)
    assert tree_allclose(operator.mv(x), matrix.astype(_c128) @ x)


@pytest.mark.parametrize("scale", (lambda x, s: x * s, lambda x, s: x / s))
@jax.numpy_dtype_promotion("standard")
def test_real_operator_complex_scalar(scale, getkey):
    matrix = jr.normal(getkey(), (3, 3), dtype=_f64)
    matrix = matrix + matrix.T
    scalar = 1 + 2j
    operator = scale(lx.MatrixLinearOperator(matrix, lx.symmetric_tag), scalar)
    expected = scale(matrix, scalar)
    real = jax.ShapeDtypeStruct((3,), _f64)
    complex = jax.ShapeDtypeStruct((3,), _c128)
    assert operator.in_structure() == real
    assert operator.out_structure() == complex
    assert operator.T.in_structure() == complex
    assert operator.T.out_structure() == real
    # The structures of its input and output differ.
    assert not lx.is_symmetric(operator)
    x = jr.normal(getkey(), (3,), dtype=_f64)
    y = jr.normal(getkey(), (3,), dtype=_c128)
    assert tree_allclose(operator.mv(x), expected @ x)
    assert tree_allclose(operator.as_matrix(), expected)
    assert tree_allclose(operator.H.mv(y), (expected.conj().T @ y).real)


def test_rank_complex_to_real_to_complex():
    fft = lx.FunctionLinearOperator(
        jnp.fft.fft, jax.ShapeDtypeStruct((4,), _f64), lx.full_rank_tag
    )
    assert lx.rank_range(fft.H @ fft) == (4, 4)
    # This takes the real part in between.
    assert lx.rank_range(fft @ fft.H) == (0, 4)


def test_identity_complex_to_real(getkey):
    # This takes the real part.
    n = 3
    matrix = jr.normal(getkey(), (n, n), dtype=_c128)
    real = jax.ShapeDtypeStruct((n,), _f64)
    take_real = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((n,), _c128), real)
    operator = lx.FunctionLinearOperator(lambda x: matrix @ x.astype(_c128), real)
    assert tree_allclose((take_real @ operator).as_matrix(), matrix.real)
    for op in (take_real, operator @ take_real):
        with pytest.raises(ValueError, match="only linear over the real"):
            op.as_matrix()


def test_compose_complex_to_real(getkey):
    n = 5
    real = jax.ShapeDtypeStruct((n,), _f64)
    fft = lx.FunctionLinearOperator(ft.partial(jnp.fft.fft, norm="ortho"), real)
    D = lx.DiagonalLinearOperator(jr.normal(getkey(), (n,), dtype=_c128))
    A = lx.MatrixLinearOperator(jr.normal(getkey(), (n, n)))
    F = fft.as_matrix()
    # real -> complex -> real
    out = (fft.H @ (D @ fft)).as_matrix()
    assert tree_allclose(out, (F.conj().T @ D.as_matrix() @ F).real)
    # complex -> complex -> real, complex -> real -> real, complex -> real -> complex
    for operator in (fft.H @ D, A @ fft.H, fft @ fft.H):
        with pytest.raises(ValueError, match="only linear over the real"):
            operator.as_matrix()


def test_pytree_input_structure():
    matrix = jnp.array([[1.0 + 2.0j, 3.0j]])
    out_structure = jax.ShapeDtypeStruct((1,), _c128)
    in_structure = jax.ShapeDtypeStruct((2,), _f64)
    operator = lx.PyTreeLinearOperator(
        matrix, out_structure, input_structure=in_structure
    )
    assert operator.in_structure() == in_structure
    assert tree_allclose(operator.mv(jnp.ones(2)), jnp.array([1.0 + 5.0j]))
    # The transpose maps complex to real, so it takes the real part.
    assert tree_allclose(operator.T.mv(jnp.array([1.0j])), jnp.array([-2.0, -3.0]))
    with pytest.raises(ValueError, match="input_structure"):
        lx.PyTreeLinearOperator(
            matrix, out_structure, input_structure=jax.ShapeDtypeStruct((3,), _f64)
        )


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize(
    "kind,tag",
    (
        ("diagonal", lx.diagonal_tag),
        ("tridiagonal", lx.tridiagonal_tag),
        ("circulant", lx.circulant_tag),
    ),
)
@pytest.mark.parametrize("opaque", (False, True))
def test_as_matrix_composed_structured(kind, tag, opaque, dtype, getkey):
    n, m = 40, 30
    structure = jax.ShapeDtypeStruct((n,), dtype)
    bands = jr.normal(getkey(), (3, n), dtype)
    left, right = jr.normal(getkey(), (m, n), dtype), jr.normal(getkey(), (n, m), dtype)

    def make(bands):
        if kind == "diagonal":
            operator = lx.DiagonalLinearOperator(bands[0])
        elif kind == "tridiagonal":
            operator = lx.TridiagonalLinearOperator(
                bands[0], bands[1, 1:], bands[2, 1:]
            )
        else:
            operator = lx.CirculantLinearOperator(bands[0])
        if opaque:
            matrix = operator.as_matrix()
            operator = lx.FunctionLinearOperator(lambda x: matrix @ x, structure, tag)
        return operator

    def products(left, bands, right):
        a, s, b = lx.MatrixLinearOperator(left), make(bands), make(bands[::-1])
        c = lx.MatrixLinearOperator(right)
        operators = (a @ s, s @ c, s @ b, b @ s, a @ s @ c)
        return [x.as_matrix() for x in operators]

    def true_products(left, bands, right):
        s, b = make(bands).as_matrix(), make(bands[::-1]).as_matrix()
        return [left @ s, s @ right, s @ b, b @ s, left @ s @ right]

    args = (left, bands, right)
    t_args = jtu.tree_map(lambda x: jr.normal(getkey(), x.shape, dtype), args)
    assert tree_allclose(
        jax.jvp(products, args, t_args), jax.jvp(true_products, args, t_args)
    )
    if not opaque:

        def product(left, bands):
            return (lx.MatrixLinearOperator(left) @ make(bands)).as_matrix()

        flops, dense_flops = (
            count_flops(f, left, x)
            for f, x in (
                (product, bands),
                (jnp.matmul, make(bands).as_matrix()),
            )
        )
        assert flops < dense_flops / 2 or kind == "circulant"


def test_as_matrix_composed_structured_pytree(getkey):
    tree = {"a": jr.normal(getkey(), (2, 2)), "b": jr.normal(getkey(), (3,))}
    diagonal = lx.DiagonalLinearOperator(tree)
    matrix = jr.normal(getkey(), (4, 7))

    def fn(x):
        return matrix @ jnp.concatenate([x["a"].reshape(-1), x["b"]])

    operator = lx.FunctionLinearOperator(fn, diagonal.in_structure())
    diag = jnp.concatenate([tree["a"].reshape(-1), tree["b"]])
    assert tree_allclose((operator @ diagonal).as_matrix(), matrix * diag[None, :])
    assert tree_allclose((diagonal @ operator.T).as_matrix(), matrix.T * diag[:, None])

    dtype = jnp.complex128
    a, b = jr.normal(getkey(), (4, 3), dtype), jr.normal(getkey(), (3,), dtype)
    take_real = lx.FunctionLinearOperator(
        lambda x: (a @ x).real, jax.ShapeDtypeStruct((3,), dtype)
    )
    to_complex = lx.IdentityLinearOperator(
        jax.ShapeDtypeStruct((3,), jnp.float64), jax.ShapeDtypeStruct((3,), dtype)
    )
    operator = take_real @ (lx.DiagonalLinearOperator(b) @ to_complex)
    assert tree_allclose(operator.as_matrix(), (a * b[None, :]).real)


def test_as_matrix_composed_structured_not_transposable(getkey):
    # Only the transpose of the extracted structure is needed.
    matrix = jnp.diag(jr.normal(getkey(), (5,))) + jnp.diag(jnp.ones(4), 1)
    left = jr.normal(getkey(), (3, 5))

    def fn(x):
        # A `while_loop` cannot be transposed.
        init = (0, matrix @ jnp.concatenate(x))
        _, out = jax.lax.while_loop(
            lambda val: val[0] < 1, lambda val: (val[0] + 1, 2 * val[1]), init
        )
        return out

    float64 = jnp.float64
    structure = [
        jax.ShapeDtypeStruct((2,), float64),
        jax.ShapeDtypeStruct((3,), float64),
    ]
    operator1 = lx.MatrixLinearOperator(left)
    operator2 = lx.FunctionLinearOperator(fn, structure, lx.tridiagonal_tag)
    assert tree_allclose((operator1 @ operator2).as_matrix(), 2 * left @ matrix)


@pytest.mark.parametrize("tag", (lx.diagonal_tag, lx.tridiagonal_tag))
def test_as_matrix_composed_structured_complex_to_real(tag):
    real = jax.ShapeDtypeStruct((3,), jnp.float64)
    complex_ = jax.ShapeDtypeStruct((3,), jnp.complex128)
    operator1 = lx.PyTreeLinearOperator(
        jnp.ones((3, 3), jnp.complex128), complex_, input_structure=real
    )
    operator2 = lx.FunctionLinearOperator(jnp.real, complex_, tag)
    with pytest.raises(ValueError, match="cannot be represented as a matrix"):
        (operator1 @ operator2).as_matrix()
