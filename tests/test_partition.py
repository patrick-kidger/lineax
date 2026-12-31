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

import jax
import jax.numpy as jnp
import lineax as lx
import pytest

from .helpers import tree_allclose


_matrix = jnp.array([[4.0, 1.0, 9.0], [2.0, 5.0, 1.0], [7.0, 3.0, 6.0]])
_other_matrix = jnp.array([[1.0, 2.0, 0.0], [0.0, 3.0, 1.0], [5.0, 0.0, 2.0]])
_psd_matrix = jnp.array([[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]])


def _dense():
    return lx.MatrixLinearOperator(_matrix)


def _other_dense():
    return lx.MatrixLinearOperator(_other_matrix)


def _diag(values=(1.0, 2.0, 3.0)):
    return lx.DiagonalLinearOperator(jnp.array(values))


def _assert_sums_to(operator, matching, rest):
    total = sum(
        (op.as_matrix() for op in (matching, rest) if op is not None),
        start=jnp.zeros_like(operator.as_matrix()),
    )
    assert tree_allclose(total, operator.as_matrix())


def test_split_sum_unregistered_is_none():
    assert lx.split_sum(_dense()) is None
    assert lx.split_sum(_diag()) is None
    function = lx.FunctionLinearOperator(
        lambda x: _matrix @ x, jax.ShapeDtypeStruct((3,), _matrix.dtype)
    )
    assert lx.split_sum(function) is None


def test_split_sum_one_level():
    dense, other, diag = _dense(), _other_dense(), _diag()
    assert lx.split_sum(dense + diag) == (dense, diag)
    # Only one level deep: the nested sum is a single summand.
    nested = (dense + other) + diag
    assert lx.split_sum(nested) == (dense + other, diag)


def test_split_sum_distributes_scalings():
    dense, diag = _dense(), _diag()
    for operator in (2.0 * (dense + diag), (dense + diag) / 2.0, -(dense + diag)):
        summands = lx.split_sum(operator)
        assert summands is not None
        assert len(summands) == 2
        _assert_sums_to(operator, summands[0], summands[1])
        assert lx.is_diagonal(summands[1])
        assert not lx.is_diagonal(summands[0])
    # A scaling of something that is not a sum is not split.
    assert lx.split_sum(2.0 * dense) is None


def test_partition_peels_diagonal():
    dense, other, diag = _dense(), _other_dense(), _diag()
    matching, rest = lx.partition(dense + diag + other, lx.is_diagonal)
    assert matching is diag
    assert rest is not None
    assert not lx.is_diagonal(rest)
    _assert_sums_to(dense + diag + other, matching, rest)


def test_partition_collects_several_matches():
    dense, diag1, diag2 = _dense(), _diag(), _diag((4.0, 5.0, 6.0))
    identity = lx.IdentityLinearOperator(diag1.in_structure())
    # `A - B` is `A + (-B)`, and scalings are looked inside.
    operator = 2.0 * (dense + diag1) - (diag2 + 0.5 * identity)
    matching, rest = lx.partition(operator, lx.is_diagonal)
    assert matching is not None
    assert rest is not None
    assert lx.is_diagonal(matching)
    assert not lx.is_diagonal(rest)
    assert tree_allclose(rest.as_matrix(), 2.0 * _matrix)
    _assert_sums_to(operator, matching, rest)


def test_partition_whole_operator_matches():
    diag = _diag()
    operator = lx.TaggedLinearOperator(diag + diag, lx.positive_semidefinite_tag)
    matching, rest = lx.partition(operator, lx.is_diagonal)
    # Returned whole, with its tags.
    assert matching is operator
    assert rest is None


def test_partition_no_match():
    dense, other = _dense(), _other_dense()
    operator = dense + other
    matching, rest = lx.partition(operator, lx.is_diagonal)
    assert matching is None
    assert rest is not None
    _assert_sums_to(operator, matching, rest)


def test_partition_keeps_tags_when_not_split():
    tagged = lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(_psd_matrix), lx.positive_semidefinite_tag
    )
    operator = tagged + _diag()
    matching, rest = lx.partition(operator, lx.is_diagonal)
    assert rest is tagged
    assert lx.is_positive_semidefinite(rest)
    _assert_sums_to(operator, matching, rest)


def test_partition_drops_tags_when_split():
    # The sum is positive semidefinite, but `-diag` isn't: the tag can't be copied
    # onto the summands.
    psd = lx.MatrixLinearOperator(_psd_matrix + 2 * jnp.eye(3))
    operator = lx.TaggedLinearOperator(
        psd - _diag(), frozenset({lx.positive_semidefinite_tag, lx.symmetric_tag})
    )
    matching, rest = lx.partition(operator, lx.is_diagonal)
    assert matching is not None
    assert rest is psd
    assert not lx.is_positive_semidefinite(matching)
    _assert_sums_to(operator, matching, rest)


def test_partition_rechecks_after_scaling():
    # `P` is positive semidefinite, but `-P` isn't, so it must not be matched.
    psd = lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(_psd_matrix), lx.positive_semidefinite_tag
    )
    operator = -(psd + _dense())
    matching, rest = lx.partition(operator, lx.is_positive_semidefinite)
    assert matching is None
    _assert_sums_to(operator, matching, rest)

    operator = 2.0 * (psd + _dense())
    matching, rest = lx.partition(operator, lx.is_positive_semidefinite)
    assert matching is not None
    assert lx.is_positive_semidefinite(matching)
    _assert_sums_to(operator, matching, rest)


def test_partition_does_not_distribute_composition():
    dense, diag = _dense(), _diag()
    operator = dense @ (dense + diag)
    matching, rest = lx.partition(operator, lx.is_diagonal)
    assert matching is None
    assert rest is operator


def test_partition_opaque_operator():
    function = lx.FunctionLinearOperator(
        lambda x: _matrix @ x + x, jax.ShapeDtypeStruct((3,), _matrix.dtype)
    )
    matching, rest = lx.partition(function, lx.is_diagonal)
    assert matching is None
    assert rest is function


class _DensePlusDiagonal(lx.AbstractLinearOperator):
    matrix: jax.Array
    diagonal: jax.Array

    def mv(self, vector):
        return self.matrix @ vector + self.diagonal * vector

    def as_matrix(self):
        return self.matrix + jnp.diag(self.diagonal)

    def transpose(self):
        return _DensePlusDiagonal(self.matrix.T, self.diagonal)

    def in_structure(self):
        return jax.ShapeDtypeStruct((self.matrix.shape[1],), self.matrix.dtype)

    def out_structure(self):
        return jax.ShapeDtypeStruct((self.matrix.shape[0],), self.matrix.dtype)


@lx.split_sum.register(_DensePlusDiagonal)
def _(operator):
    return (
        lx.MatrixLinearOperator(operator.matrix),
        lx.DiagonalLinearOperator(operator.diagonal),
    )


def test_partition_custom_operator():
    custom = _DensePlusDiagonal(_matrix, jnp.array([1.0, 2.0, 3.0]))
    operator = 3.0 * custom + _other_dense()
    matching, rest = lx.partition(operator, lx.is_diagonal)
    assert matching is not None
    assert rest is not None
    assert lx.is_diagonal(matching)
    assert tree_allclose(lx.diagonal(matching), jnp.array([3.0, 6.0, 9.0]))
    assert tree_allclose(rest.as_matrix(), 3.0 * _matrix + _other_matrix)
    _assert_sums_to(operator, matching, rest)


def test_partition_under_jit():
    @jax.jit
    def peel(matrix, values):
        operator = lx.MatrixLinearOperator(matrix) + lx.DiagonalLinearOperator(values)
        matching, rest = lx.partition(operator, lx.is_diagonal)
        assert matching is not None and rest is not None
        return lx.diagonal(matching), rest.as_matrix()

    values = jnp.array([1.0, 2.0, 3.0])
    diagonal, rest = peel(_matrix, values)
    assert tree_allclose(diagonal, values)
    assert tree_allclose(rest, _matrix)


def test_partition_structures():
    pytree_operator = lx.PyTreeLinearOperator(
        {
            "a": {"a": jnp.array(2.0), "b": jnp.array([1.0, 0.0])},
            "b": {"a": jnp.array([0.0, 3.0]), "b": jnp.eye(2)},
        },
        {
            "a": jax.ShapeDtypeStruct((), jnp.float64),
            "b": jax.ShapeDtypeStruct((2,), jnp.float64),
        },
    )
    identity = lx.IdentityLinearOperator(pytree_operator.in_structure())
    matching, rest = lx.partition(pytree_operator + 2.0 * identity, lx.is_diagonal)
    for part in (matching, rest):
        assert part is not None
        assert part.in_structure() == pytree_operator.in_structure()
        assert part.out_structure() == pytree_operator.out_structure()


def test_partition_filter_not_preserved_by_addition():
    circulant = lx.CirculantLinearOperator(jnp.array([1.0, 2.0, 3.0]))
    operator = _diag() + circulant + _dense()

    def filter_fn(op):
        return lx.is_diagonal(op) or lx.is_circulant(op)

    with pytest.raises(ValueError, match="not preserved by addition"):
        lx.partition(operator, filter_fn)
    # One property at a time works.
    diagonal, rest = lx.partition(operator, lx.is_diagonal)
    assert diagonal is not None
    assert rest is not None
    circulant_part, rest = lx.partition(rest, lx.is_circulant)
    assert circulant_part is circulant
    assert rest is not None
    _assert_sums_to(operator, diagonal + circulant_part, rest)


def test_partition_low_rank_bounds():
    n = 6
    tall = jnp.arange(n * 2, dtype=jnp.float64).reshape(n, 2) / 10
    wide = jnp.arange(2 * n, dtype=jnp.float64).reshape(2, n) / 10 + 1
    low_rank = lx.MatrixLinearOperator(tall) @ lx.MatrixLinearOperator(wide)
    diag = lx.DiagonalLinearOperator(jnp.arange(1.0, n + 1.0))
    matching, rest = lx.partition(low_rank + diag, lx.is_diagonal)
    assert matching is diag
    assert rest is not None
    assert rest is low_rank
    assert lx.max_rank(rest) == 2


def test_partition_keeps_tagged_sum_without_matches():
    tagged = lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(_psd_matrix) + lx.MatrixLinearOperator(_psd_matrix),
        lx.positive_semidefinite_tag,
    )
    matching, rest = lx.partition(tagged, lx.is_diagonal)
    assert matching is None
    assert rest is tagged

    matching, rest = lx.partition(tagged + 0.1 * _diag(), lx.is_diagonal)
    assert matching is not None
    assert rest is tagged
    assert lx.is_positive_semidefinite(rest)


def _depth(operator):
    if isinstance(operator, lx.AddLinearOperator):
        return 1 + max(_depth(operator.operator1), _depth(operator.operator2))
    return 0


def test_partition_many_summands():
    def balanced(operators):
        if len(operators) == 1:
            return operators[0]
        half = len(operators) // 2
        return balanced(operators[:half]) + balanced(operators[half:])

    dense = [lx.MatrixLinearOperator(i * _matrix) for i in range(1, 513)]
    operator = balanced(dense[:256]) + _diag() + balanced(dense[256:])
    matching, rest = lx.partition(operator, lx.is_diagonal)
    assert matching is not None
    assert rest is not None
    assert lx.is_diagonal(matching)
    # Rebuilt pairwise, not as a chain of 511 additions.
    assert _depth(rest) <= 10
    assert tree_allclose(rest.as_matrix(), sum(range(1, 513)) * _matrix)


class _BadSplit(_DensePlusDiagonal):
    pass


@lx.split_sum.register(_BadSplit)
def _(operator):
    return (operator,) if operator.diagonal[0] > 0 else ()


@pytest.mark.parametrize("first", (1.0, -1.0))
def test_partition_split_sum_too_few_summands(first):
    operator = _BadSplit(_matrix, jnp.array([first, 2.0, 3.0]))
    with pytest.raises(ValueError, match="at least two summands"):
        lx.partition(operator + _other_dense(), lx.is_diagonal)


def _identity():
    return lx.IdentityLinearOperator(jax.ShapeDtypeStruct((3,), _matrix.dtype))


def test_partition_preserve_fn_keeps_jitter():
    psd = lx.positive_semidefinite_tag
    jittered = lx.TaggedLinearOperator(_dense() + 1e-6 * _identity(), psd)
    diag = _diag()
    operator = lx.TaggedLinearOperator(jittered + diag, psd)
    # Without `preserve_fn`, the jitter is split off too, and the tag is lost.
    matching, rest = lx.partition(operator, lx.is_diagonal)
    assert rest is not None
    assert not lx.is_positive_semidefinite(rest)
    # With it, `jittered` is kept whole: splitting it would leave `_dense()`, which is
    # not known to be positive semidefinite.
    matching, rest = lx.partition(operator, lx.is_diagonal, lx.is_positive_semidefinite)
    assert matching is diag
    assert rest is jittered
    _assert_sums_to(operator, matching, rest)


def test_partition_preserve_fn_needs_tagged_summand():
    psd = lx.positive_semidefinite_tag
    hessian = lx.MatrixLinearOperator(_psd_matrix)
    shift = 0.5 * _identity()
    # `hessian` isn't known to be positive semidefinite, so the shift can't be split
    # off without losing that the rest is.
    operator = lx.TaggedLinearOperator(hessian + shift, psd)
    matching, rest = lx.partition(operator, lx.is_diagonal, lx.is_positive_semidefinite)
    assert matching is None
    assert rest is operator
    # If it is, then it can.
    tagged_hessian = lx.TaggedLinearOperator(hessian, psd)
    operator = lx.TaggedLinearOperator(tagged_hessian + shift, psd)
    matching, rest = lx.partition(operator, lx.is_diagonal, lx.is_positive_semidefinite)
    assert matching is shift
    assert rest is tagged_hessian


def test_partition_filter_fn_takes_priority():
    # Satisfies both: goes into `matching`.
    diag = lx.TaggedLinearOperator(_diag(), lx.positive_semidefinite_tag)
    operator = diag + _dense()
    matching, rest = lx.partition(operator, lx.is_diagonal, lx.is_positive_semidefinite)
    assert matching is diag
    assert rest is not None
    _assert_sums_to(operator, matching, rest)


def _low_rank(n, rank, offset):
    tall = jnp.arange(n * rank, dtype=jnp.float64).reshape(n, rank) / 10 + offset
    wide = jnp.arange(rank * n, dtype=jnp.float64).reshape(rank, n) / 10 - offset
    return lx.MatrixLinearOperator(tall) @ lx.MatrixLinearOperator(wide)


def _structured(kind, n):
    if kind == "tridiagonal":
        return lx.TridiagonalLinearOperator(
            jnp.full(n, 4.0), jnp.full(n - 1, 1.0), jnp.full(n - 1, -1.0)
        )
    else:
        return lx.CirculantLinearOperator(jnp.arange(1.0, n + 1.0))


@pytest.mark.parametrize("kind", ("tridiagonal", "circulant"))
def test_partition_structured_plus_low_rank(kind):
    # As for a Woodbury solve: neither the operator nor `preserve_fn` hold for the sum,
    # only for its summands.
    n = 8
    filter_fn = lx.is_tridiagonal if kind == "tridiagonal" else lx.is_circulant

    def is_rank_deficient(op):
        return lx.max_rank(op) < n // 2

    structured = _structured(kind, n)
    low_rank = _low_rank(n, 2, 1.0)
    operator = structured + low_rank
    assert not filter_fn(operator)
    assert not is_rank_deficient(operator)

    matching, rest = lx.partition(operator, filter_fn, is_rank_deficient)
    assert matching is structured
    assert rest is low_rank
    assert is_rank_deficient(rest)
    _assert_sums_to(operator, matching, rest)

    # Nested and scaled, with a tag that holds only for the sum.
    operator = lx.TaggedLinearOperator(
        2.0 * (low_rank + structured), lx.MaxRankTag(n)
    ) - _low_rank(n, 1, 2.0)
    matching, rest = lx.partition(operator, filter_fn, is_rank_deficient)
    assert matching is not None
    assert rest is not None
    assert filter_fn(matching)
    assert lx.max_rank(rest) == 3
    _assert_sums_to(operator, matching, rest)

    # `preserve_fn` is best effort when the operator doesn't satisfy it: the summands
    # left over add up to rank 4 here, which is not below `n // 2`.
    operator = structured + low_rank + _low_rank(n, 2, 2.0)
    matching, rest = lx.partition(operator, filter_fn, is_rank_deficient)
    assert matching is structured
    assert rest is not None
    assert not is_rank_deficient(rest)


def test_partition_preserve_fn_keeps_declared_low_rank():
    # `low_rank` is only known to be low-rank through the tag on the sum, which a
    # tridiagonal (here diagonal) summand inside it would be split out of.
    n = 8
    dense = lx.MatrixLinearOperator(
        _low_rank(n, 2, 1.0).as_matrix()
    )  # Not known to be low-rank on its own.
    diag = lx.DiagonalLinearOperator(jnp.zeros(n).at[0].set(1.0))
    low_rank = lx.TaggedLinearOperator(dense + diag, lx.MaxRankTag(3))
    structured = _structured("tridiagonal", n)
    operator = structured + low_rank
    assert lx.max_rank(dense) == n

    def is_rank_deficient(op):
        return lx.max_rank(op) < n // 2

    # Without `preserve_fn`, `diag` goes with `structured`, leaving `dense`.
    matching, rest = lx.partition(operator, lx.is_tridiagonal)
    assert rest is dense
    assert not is_rank_deficient(rest)
    _assert_sums_to(operator, matching, rest)
    # With it, `low_rank` is kept whole.
    matching, rest = lx.partition(operator, lx.is_tridiagonal, is_rank_deficient)
    assert matching is structured
    assert rest is low_rank
    assert is_rank_deficient(rest)
