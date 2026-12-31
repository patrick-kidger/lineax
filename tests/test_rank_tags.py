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

import equinox as eqx
import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest
from lineax._tags import invert_tags

from .helpers import tree_allclose


# ---------------------------------------------------------------------------
# RankRangeTag semantics
# ---------------------------------------------------------------------------


def test_rank_tag_constructors():
    assert lx.MaxRankTag(5) == lx.RankRangeTag(lo=0, hi=5)
    assert lx.MinRankTag(5) == lx.RankRangeTag(lo=5, hi=None)
    assert lx.RankTag(5) == lx.RankRangeTag(lo=5, hi=5)
    assert lx.RankRangeTag() == lx.RankRangeTag(lo=0, hi=None)
    assert isinstance(lx.MaxRankTag(5), lx.RankRangeTag)


def test_rank_tag_equality():
    assert lx.MaxRankTag(5) == lx.MaxRankTag(5)
    assert lx.MaxRankTag(5) != lx.MaxRankTag(3)
    assert lx.MaxRankTag(5) != lx.MinRankTag(5)
    assert lx.RankTag(5) != lx.MaxRankTag(5)


def test_rank_tag_hashable_frozenset_dedup():
    s = frozenset({lx.MaxRankTag(5), lx.MaxRankTag(5)})
    assert len(s) == 1
    # Dedup is by value, regardless of which constructor built the tag.
    s = frozenset({lx.RankTag(3), lx.RankRangeTag(3, 3)})
    assert len(s) == 1
    s = frozenset({lx.MinRankTag(2), lx.RankRangeTag(lo=2)})
    assert len(s) == 1


def test_rank_tag_zero_valid():
    tag = lx.MaxRankTag(0)
    assert (tag.lo, tag.hi) == (0, 0)
    tag = lx.MinRankTag(0)
    assert (tag.lo, tag.hi) == (0, None)


@pytest.mark.parametrize(
    "make",
    (
        lambda: lx.MaxRankTag(-1),
        lambda: lx.MinRankTag(-1),
        lambda: lx.RankTag(-1),
        lambda: lx.RankRangeTag(lo=-1),
        lambda: lx.RankRangeTag(lo=3, hi=2),  # contradictory
        lambda: lx.RankRangeTag(lo=None, hi=-1),
    ),
)
def test_rank_tag_invalid_raises(make):
    with pytest.raises(ValueError):
        make()


def test_rank_tag_repr():
    assert repr(lx.MaxRankTag(7)) == "max_rank_tag(7)"
    assert repr(lx.MinRankTag(7)) == "min_rank_tag(7)"
    assert repr(lx.RankTag(7)) == "rank_tag(7)"
    assert repr(lx.RankRangeTag(3, 7)) == "rank_range_tag(3, 7)"
    assert repr(lx.RankRangeTag()) == "rank_range_tag()"
    assert repr(lx.full_rank_tag) == "full_rank_tag"
    assert repr(lx.RankRangeTag(None, 4)) == "rank_range_tag(None, 4)"


def test_full_rank_tag_is_rank_range_tag():
    assert lx.RankRangeTag(lo=None) == lx.full_rank_tag
    assert lx.full_rank_tag != lx.MinRankTag(0)
    # Its upper bound can only be checked against an operator's size, so this is
    # constructible.
    lx.RankRangeTag(lo=None, hi=2)


# ---------------------------------------------------------------------------
# Basic operator dispatch
# ---------------------------------------------------------------------------


def test_max_rank_matrix_no_tag():
    op = lx.MatrixLinearOperator(jnp.eye(4))
    assert lx.max_rank(op) == 4  # min(4, 4)


def test_max_rank_matrix_rectangular_no_tag():
    op = lx.MatrixLinearOperator(jnp.zeros((6, 3)))
    assert lx.max_rank(op) == 3  # min(6, 3)


def test_max_rank_matrix_with_tag():
    op = lx.MatrixLinearOperator(jnp.zeros((10, 10)), lx.MaxRankTag(3))
    assert lx.max_rank(op) == 3


def test_max_rank_matrix_tag_capped_by_dimension():
    # Tag claims rank 20 but matrix is only 4×4 — dimension wins.
    op = lx.MatrixLinearOperator(jnp.zeros((4, 4)), lx.MaxRankTag(20))
    assert lx.max_rank(op) == 4


def test_max_rank_tagged_operator():
    inner = lx.MatrixLinearOperator(jnp.zeros((8, 8)))
    op = lx.TaggedLinearOperator(inner, lx.MaxRankTag(2))
    assert lx.max_rank(op) == 2


def test_max_rank_tagged_operator_narrows_inner():
    inner = lx.MatrixLinearOperator(jnp.zeros((8, 8)), lx.MaxRankTag(5))
    op = lx.TaggedLinearOperator(inner, lx.MaxRankTag(3))
    assert lx.max_rank(op) == 3


def test_max_rank_identity():
    import jax

    struct = jax.ShapeDtypeStruct((5,), jnp.float32)
    op = lx.IdentityLinearOperator(input_structure=struct)
    assert lx.max_rank(op) == 5


def test_max_rank_diagonal():
    op = lx.DiagonalLinearOperator(jnp.ones(6))
    assert lx.max_rank(op) == 6


# ---------------------------------------------------------------------------
# Composition rules
# ---------------------------------------------------------------------------


def test_max_rank_composed_both_tagged():
    # n×k @ k×n: min(k, k) = k
    k, n = 3, 10
    U = lx.MatrixLinearOperator(jnp.zeros((n, k)), lx.MaxRankTag(k))
    Vt = lx.MatrixLinearOperator(jnp.zeros((k, n)), lx.MaxRankTag(k))
    assert lx.max_rank(U @ Vt) == k


def test_max_rank_composed_one_tagged():
    k, n = 3, 10
    U = lx.MatrixLinearOperator(jnp.zeros((n, k)), lx.MaxRankTag(k))
    A = lx.MatrixLinearOperator(jnp.zeros((k, n)))  # no tag → min(k,n)=k
    assert lx.max_rank(U @ A) == k


def test_max_rank_composed_chain():
    k, n = 5, 100
    U = lx.MatrixLinearOperator(jnp.zeros((n, k)), lx.MaxRankTag(k))
    C = lx.MatrixLinearOperator(jnp.zeros((k, k)), lx.MaxRankTag(k))
    Vt = lx.MatrixLinearOperator(jnp.zeros((k, n)), lx.MaxRankTag(k))
    assert lx.max_rank(U @ C @ Vt) == k


def test_max_rank_add_both_tagged():
    op1 = lx.MatrixLinearOperator(jnp.zeros((6, 6)), lx.MaxRankTag(2))
    op2 = lx.MatrixLinearOperator(jnp.zeros((6, 6)), lx.MaxRankTag(1))
    assert lx.max_rank(op1 + op2) == 3  # min(2+1, 6)


def test_max_rank_add_capped_by_dimension():
    op1 = lx.MatrixLinearOperator(jnp.zeros((4, 4)), lx.MaxRankTag(3))
    op2 = lx.MatrixLinearOperator(jnp.zeros((4, 4)), lx.MaxRankTag(3))
    assert lx.max_rank(op1 + op2) == 4  # min(3+3=6, 4) = 4


def test_max_rank_add_one_untagged():
    op1 = lx.MatrixLinearOperator(jnp.zeros((5, 5)), lx.MaxRankTag(2))
    op2 = lx.MatrixLinearOperator(jnp.zeros((5, 5)))  # no tag → 5
    assert lx.max_rank(op1 + op2) == 5  # min(2+5, 5) = 5


# ---------------------------------------------------------------------------
# Scalar multiplication
# ---------------------------------------------------------------------------


def test_max_rank_scalar_mul_propagates():
    op = lx.MatrixLinearOperator(jnp.zeros((5, 5)), lx.MaxRankTag(2))
    assert lx.max_rank(3.0 * op) == 2


def test_max_rank_scalar_zero_gives_rank_zero():
    op = lx.MatrixLinearOperator(jnp.zeros((5, 5)), lx.MaxRankTag(2))
    assert lx.max_rank(0 * op) == 0


def test_max_rank_neg_propagates():
    op = lx.MatrixLinearOperator(jnp.zeros((5, 5)), lx.MaxRankTag(2))
    assert lx.max_rank(-op) == 2


def test_max_rank_div_propagates():
    op = lx.MatrixLinearOperator(jnp.zeros((5, 5)), lx.MaxRankTag(2))
    assert lx.max_rank(op / 2.0) == 2


# ---------------------------------------------------------------------------
# rank_range / min_rank / is_full_rank
# ---------------------------------------------------------------------------


def _mat(shape, *tags):
    return lx.MatrixLinearOperator(jnp.zeros(shape), tags)


@pytest.mark.parametrize(
    "tags, expected",
    (
        ((), (0, 6)),
        ((lx.MaxRankTag(3),), (0, 3)),
        ((lx.MinRankTag(2),), (2, 6)),
        ((lx.RankTag(4),), (4, 4)),
        ((lx.RankRangeTag(2, 5),), (2, 5)),
        # Stacked tags combine into the tightest range.
        ((lx.MaxRankTag(5), lx.MinRankTag(2), lx.RankRangeTag(1, 4)), (2, 4)),
        ((lx.full_rank_tag,), (6, 6)),
        ((lx.full_rank_tag, lx.MinRankTag(1)), (6, 6)),
        ((lx.full_rank_tag, lx.MaxRankTag(6)), (6, 6)),
        # Upper bounds beyond the shape are still true, so are capped by it.
        ((lx.MaxRankTag(20),), (0, 6)),
        ((lx.RankRangeTag(2, 20),), (2, 6)),
        # A triangular operator with a unit diagonal has full rank.
        ((lx.lower_triangular_tag, lx.unit_diagonal_tag), (6, 6)),
        ((lx.upper_triangular_tag, lx.unit_diagonal_tag), (6, 6)),
        ((lx.lower_triangular_tag,), (0, 6)),
        ((lx.unit_diagonal_tag,), (0, 6)),
    ),
)
@pytest.mark.parametrize("wrap", (False, True))
def test_rank_range_tags(tags, expected, wrap):
    if wrap:
        op = lx.TaggedLinearOperator(_mat((6, 6)), tags)
    else:
        op = _mat((6, 6), *tags)
    lo, hi = expected
    assert lx.rank_range(op) == expected
    assert lx.min_rank(op) == lo
    assert lx.max_rank(op) == hi
    assert lx.is_full_rank(op) == (lo == 6)
    assert all(type(x) is int for x in lx.rank_range(op))


@pytest.mark.parametrize(
    "tags",
    (
        (lx.full_rank_tag, lx.MaxRankTag(2)),
        (lx.MaxRankTag(2), lx.MinRankTag(4)),
        (lx.MinRankTag(20),),
        (lx.RankTag(20),),
        (lx.lower_triangular_tag, lx.unit_diagonal_tag, lx.MaxRankTag(2)),
    ),
)
@pytest.mark.parametrize("wrap", (False, True))
def test_rank_range_unfulfillable_tags_raise(tags, wrap):
    if wrap:
        op = lx.TaggedLinearOperator(_mat((6, 6)), tags)
    else:
        op = _mat((6, 6), *tags)
    with pytest.raises(ValueError, match="cannot be met"):
        lx.rank_range(op)


def test_rank_range_full_rank_over_low_rank_inner_raises():
    op = lx.TaggedLinearOperator(_mat((6, 6), lx.MaxRankTag(2)), lx.full_rank_tag)
    with pytest.raises(ValueError, match="cannot be met"):
        lx.rank_range(op)


@pytest.mark.parametrize("composed", (False, True))
def test_rank_range_unit_triangular_over_low_rank_inner_raises(composed):
    tags = (lx.lower_triangular_tag, lx.unit_diagonal_tag)
    if composed:
        # The upper bound may come from composition rather than from tags.
        inner = _mat((6, 2)) @ _mat((2, 6))
    else:
        inner = _mat((6, 6), lx.MaxRankTag(2))
    op = lx.TaggedLinearOperator(inner, tags)
    with pytest.raises(ValueError, match="must have full rank 6, .* at most 2"):
        lx.rank_range(op)


def test_resolve_rank_range():
    # `hi=None` is the bound given by the shape; the tags and structure are applied.
    op = _mat((6, 4), lx.MinRankTag(2))
    assert lx.internal.resolve_rank_range(op) == (2, 4)
    assert lx.internal.resolve_rank_range(op, 3, 3) == (3, 3)
    op = _mat((6, 6), lx.lower_triangular_tag, lx.unit_diagonal_tag)
    assert lx.internal.resolve_rank_range(op) == (6, 6)
    with pytest.raises(ValueError, match="must have full rank 6, .* at most 2"):
        lx.internal.resolve_rank_range(op, 0, 2)


def test_rank_range_tagged_operator_combines_with_inner():
    inner = _mat((8, 8), lx.RankRangeTag(2, 6))
    op = lx.TaggedLinearOperator(inner, lx.RankRangeTag(3, 7))
    assert lx.rank_range(op) == (3, 6)


def test_rank_range_rectangular():
    op = _mat((6, 3), lx.MinRankTag(3))
    assert lx.rank_range(op) == (3, 3)
    assert lx.is_full_rank(op)
    assert not lx.is_full_rank(_mat((6, 3)))


@pytest.mark.parametrize("shape", ((4, 4), (5, 3), (3, 5)))
def test_full_rank_tag_resolves_to_full_rank(shape):
    full = min(shape)
    op = _mat(shape, lx.full_rank_tag)
    assert lx.rank_range(op) == (full, full)
    assert lx.is_full_rank(op)
    assert lx.rank_range(op.T) == (full, full)
    assert lx.rank_range(lx.TaggedLinearOperator(_mat(shape), lx.full_rank_tag)) == (
        full,
        full,
    )


def test_full_rank_tag_through_inverse_and_products():
    op = lx.MatrixLinearOperator(jnp.eye(4), lx.full_rank_tag)
    assert lx.rank_range(lx.invert(op)) == (4, 4)
    assert lx.rank_range(op @ op) == (4, 4)
    assert lx.rank_range(op @ op.T @ lx.invert(op)) == (4, 4)
    # Sylvester: a full-rank tall factor and a full-rank wide factor.
    tall = _mat((5, 3), lx.full_rank_tag)
    wide = _mat((3, 5), lx.full_rank_tag)
    assert lx.rank_range(tall @ wide) == (3, 3)
    assert lx.rank_range(wide @ tall) == (1, 3)


def _full_rank_operators(shape):
    m, n = shape
    matrix = jnp.ones(shape)
    struct = jax.ShapeDtypeStruct((n,), jnp.float64)
    yield lx.MatrixLinearOperator(matrix, lx.full_rank_tag)
    yield lx.PyTreeLinearOperator(
        matrix, jax.ShapeDtypeStruct((m,), jnp.float64), lx.full_rank_tag
    )
    yield lx.FunctionLinearOperator(lambda x: matrix @ x, struct, lx.full_rank_tag)
    yield lx.JacobianLinearOperator(
        lambda x, _: matrix @ x, jnp.zeros(n), tags=lx.full_rank_tag
    )
    yield lx.TaggedLinearOperator(lx.MatrixLinearOperator(matrix), lx.full_rank_tag)


@pytest.mark.parametrize("shape", ((4, 4), (5, 3), (3, 5)))
def test_full_rank_tag_gives_int_within_size(shape):
    for op in _full_rank_operators(shape):
        lo = lx.min_rank(op)
        assert type(lo) is int
        assert lo == min(op.in_size(), op.out_size())
        assert lx.is_full_rank(op)


def test_rank_range_identity_full_rank():
    op = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((5,), jnp.float32))
    assert lx.rank_range(op) == (5, 5)
    assert lx.is_full_rank(op)


def test_docstring_example():
    k, n = 5, 100
    key1, key2, key3 = jax.random.split(jax.random.PRNGKey(0), 3)
    U = lx.MatrixLinearOperator(jax.random.normal(key1, (n, k)), lx.RankTag(k))
    Vt = lx.MatrixLinearOperator(jax.random.normal(key2, (k, n)), lx.MinRankTag(k))
    assert lx.rank_range(U @ Vt) == (k, k)
    assert lx.rank_range(U.T) == (k, k)
    partial = lx.MatrixLinearOperator(
        jax.random.normal(key3, (n, n)), lx.RankRangeTag(3, 7)
    )
    assert lx.rank_range(partial) == (3, 7)


def test_tags_from_checks_rank():
    assert lx.RankRangeTag(2, 4) in lx.tags_from_checks(
        _mat((6, 6), lx.RankRangeTag(2, 4))
    )
    assert lx.MinRankTag(2) not in lx.tags_from_checks(_mat((6, 6)))
    # A lower bound alone is reported, resolved against the shape.
    assert lx.RankRangeTag(2, 6) in lx.tags_from_checks(_mat((6, 6), lx.MinRankTag(2)))
    # The shape bound alone is redundant, so no rank tag is added.
    tags = lx.tags_from_checks(_mat((6, 6)))
    assert not any(isinstance(t, lx.RankRangeTag) for t in tags)


# ---------------------------------------------------------------------------
# Lower-bound composition rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tags1, tags2, expected",
    (
        # Sylvester: lo = max(0, lo1 + lo2 - inner); hi = min(hi1, hi2)
        ((lx.RankTag(4),), (lx.RankTag(4),), (4, 4)),  # 4 + 4 - 4
        ((lx.RankTag(3),), (lx.RankTag(3),), (2, 3)),  # 3 + 3 - 4
        ((lx.MinRankTag(1),), (lx.MinRankTag(2),), (0, 4)),  # 1 + 2 - 4 < 0 clamps
        ((lx.MinRankTag(4),), (lx.MaxRankTag(2),), (0, 2)),  # 4 + 0 - 4
        ((lx.MinRankTag(4),), (lx.RankTag(2),), (2, 2)),  # 4 + 2 - 4
    ),
)
def test_rank_range_composed(tags1, tags2, expected):
    op1 = _mat((6, 4), *tags1)
    op2 = _mat((4, 5), *tags2)
    assert lx.rank_range(op1 @ op2) == expected


def test_rank_range_composed_chain_full_rank():
    # Tall full-column-rank @ square full-rank is full rank...
    op = _mat((6, 3), lx.MinRankTag(3)) @ _mat((3, 3), lx.RankTag(3))
    assert lx.rank_range(op) == (3, 3)
    assert lx.is_full_rank(op)
    # ...and then @ wide full-row-rank has rank exactly 3, but is not full rank (6x7).
    op = op @ _mat((3, 7), lx.MinRankTag(3))
    assert lx.rank_range(op) == (3, 3)
    assert not lx.is_full_rank(op)


@pytest.mark.parametrize(
    "tags1, tags2, expected",
    (
        # lo = min(lo1, lo2, max(0, lo1 - hi2, lo2 - hi1)); hi = min(hi1 + hi2, dim)
        ((lx.RankTag(4),), (lx.RankTag(1),), (1, 5)),
        ((lx.RankTag(1),), (lx.RankTag(4),), (1, 5)),
        ((lx.MinRankTag(6),), (lx.RankTag(2),), (2, 6)),
        ((lx.RankTag(2),), (lx.RankTag(1),), (1, 3)),
        # The exact bound would be 4 here, but the rank-<=1 operand might dominate.
        ((lx.RankTag(5),), (lx.MaxRankTag(1),), (0, 6)),
        ((lx.MaxRankTag(1),), (lx.RankTag(5),), (0, 6)),
        ((lx.MinRankTag(6),), (lx.MaxRankTag(2),), (0, 6)),
        ((lx.RankTag(5),), (lx.RankTag(5),), (0, 6)),  # may cancel
        ((lx.MinRankTag(3),), (), (0, 6)),  # untagged operand may cancel it
    ),
)
def test_rank_range_add(tags1, tags2, expected):
    assert lx.rank_range(_mat((6, 6), *tags1) + _mat((6, 6), *tags2)) == expected


def test_add_swamped_full_rank_does_not_raise():
    # `I + U @ V^T` with a huge rank-1 `U @ V^T`: exactly full rank, but numerically
    # rank 1 at float32 precision. Every tag is true, so no inferred lower bound may
    # trip the solver's rank check; this must match the untagged masked solve.
    n = 6
    identity = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((n,), jnp.float32))
    u = lx.MatrixLinearOperator(1e6 * jnp.ones((n, 1), jnp.float32), lx.MaxRankTag(1))
    vt = lx.MatrixLinearOperator(jnp.ones((1, n), jnp.float32), lx.MaxRankTag(1))
    operator = identity + u @ vt
    assert lx.rank_range(operator) == (0, n)
    vector = jnp.arange(n, dtype=jnp.float32)
    plain = lx.MatrixLinearOperator(operator.as_matrix())
    sol = lx.linear_solve(operator, vector, lx.SVD())
    expected = lx.linear_solve(plain, vector, lx.SVD())
    assert sol.stats["rank"] == expected.stats["rank"] == 1
    assert jnp.allclose(sol.value, expected.value)


# ---------------------------------------------------------------------------
# Lower bounds through scalar operations and tangents
# ---------------------------------------------------------------------------


def test_rank_range_scalar_ops():
    op = _mat((5, 5), lx.RankRangeTag(2, 4))
    assert lx.rank_range(3.0 * op) == (2, 4)
    assert lx.rank_range(-2 * op) == (2, 4)
    assert lx.rank_range(0.0 * op) == (0, 0)
    assert lx.rank_range(-op) == (2, 4)
    assert lx.rank_range(op / 2.0) == (2, 4)


def test_rank_range_traced_scalar_drops_lower_bound():
    # A traced scalar could be zero at runtime, so only the upper bound survives.
    op = _mat((5, 5), lx.RankRangeTag(2, 4))

    @jax.jit
    def f(x):
        assert lx.rank_range(x * op) == (0, 4)
        assert lx.rank_range(op / x) == (2, 4)
        return x

    f(1.0)


def test_rank_range_tangent_has_no_lower_bound():
    op = _mat((6, 6), lx.RankRangeTag(2, 2))
    tangent = lx.TangentLinearOperator(op, op)
    assert lx.rank_range(tangent) == (0, 4)


# ---------------------------------------------------------------------------
# Transpose
# ---------------------------------------------------------------------------


def test_max_rank_transpose_preserves_tag():
    op = lx.MatrixLinearOperator(jnp.zeros((10, 3)), lx.MaxRankTag(3))
    assert lx.max_rank(op.T) == 3


def test_rank_range_transpose_preserves_tags():
    op = _mat((10, 3), lx.RankRangeTag(2, 3))
    assert lx.rank_range(op.T) == (2, 3)
    op = lx.TaggedLinearOperator(_mat((6, 4)), lx.MinRankTag(3))
    assert lx.rank_range(op.T) == (3, 4)


def test_max_rank_tagged_operator_transpose():
    inner = lx.MatrixLinearOperator(jnp.zeros((8, 8)))
    op = lx.TaggedLinearOperator(inner, lx.MaxRankTag(4))
    assert lx.max_rank(op.T) == 4


# ---------------------------------------------------------------------------
# Invert tags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fn", (invert_tags, lx.transpose_tags))
@pytest.mark.parametrize(
    "tag",
    (
        lx.MaxRankTag(3),
        lx.MinRankTag(3),
        lx.RankTag(3),
        lx.RankRangeTag(2, 4),
        lx.full_rank_tag,
    ),
)
def test_rank_tags_preserved_by_invert_and_transpose(fn, tag):
    assert tag in fn(frozenset({tag}))


@pytest.mark.parametrize("fn", (invert_tags, lx.transpose_tags))
def test_rank_tags_combined_by_invert_and_transpose(fn):
    tags = frozenset(
        {lx.MaxRankTag(5), lx.MaxRankTag(4), lx.MinRankTag(1), lx.MinRankTag(2)}
    )
    rank_tags = [t for t in fn(tags) if isinstance(t, lx.RankRangeTag)]
    assert rank_tags == [lx.RankRangeTag(2, 4)]
    # Only lower bounds: the upper bound stays unconstrained.
    tags = frozenset({lx.MinRankTag(1), lx.MinRankTag(2)})
    rank_tags = [t for t in fn(tags) if isinstance(t, lx.RankRangeTag)]
    assert rank_tags == [lx.MinRankTag(2)]


@pytest.mark.parametrize("fn", (invert_tags, lx.transpose_tags))
def test_rank_tags_contradictory_raise_in_invert_and_transpose(fn):
    with pytest.raises(ValueError, match="contradict"):
        fn(frozenset({lx.MaxRankTag(2), lx.MinRankTag(4)}))
    # Whether full rank fits under an upper bound depends on the operator's size, which
    # isn't known here.
    tags = fn(frozenset({lx.full_rank_tag, lx.MaxRankTag(2)}))
    rank_tags = [t for t in tags if isinstance(t, lx.RankRangeTag)]
    assert rank_tags == [lx.RankRangeTag(None, 2)]
    tags = fn(frozenset({lx.full_rank_tag, lx.MinRankTag(2)}))
    rank_tags = [t for t in tags if isinstance(t, lx.RankRangeTag)]
    assert rank_tags == [lx.full_rank_tag]


@pytest.mark.parametrize("fn", (invert_tags, lx.transpose_tags))
def test_rank_tags_absent_when_no_rank_tag(fn):
    result = fn(frozenset({lx.lower_triangular_tag}))
    assert not any(isinstance(t, lx.RankRangeTag) for t in result)


# ---------------------------------------------------------------------------
# SVD truncation
# ---------------------------------------------------------------------------


def test_svd_truncates_to_max_rank():
    # A genuinely rank-2 matrix, declared rank 2: SVD truncates to 2 components, and
    # the solution matches the untruncated solve. The state keeps the full
    # decomposition, so the trailing components (the null space) remain recoverable.
    u = jax.random.normal(jax.random.PRNGKey(0), (10, 2))
    v = jax.random.normal(jax.random.PRNGKey(1), (10, 2))
    matrix = u @ v.T
    solver = lx.SVD()

    plain = lx.MatrixLinearOperator(matrix)
    (u_full, s_full, vt_full), ranks, _ = solver.init(plain, {})
    assert s_full.shape == (10,)
    assert ranks.value == (0, 10)

    tagged = lx.MatrixLinearOperator(matrix, lx.MaxRankTag(2))
    (u_t, s_t, vt_t), ranks, _ = solver.init(tagged, {})
    assert ranks.value == (0, 2)
    assert u_t.shape == (10, 10)
    assert s_t.shape == (10,)
    assert vt_t.shape == (10, 10)
    assert jnp.allclose(matrix @ vt_t[2:].T, 0, atol=1e-10)
    assert jnp.allclose(u_t[:, 2:].T @ matrix, 0, atol=1e-10)

    vector = jnp.arange(10.0) + 0.5
    x_plain = lx.linear_solve(plain, vector, solver).value
    x_tagged = lx.linear_solve(tagged, vector, solver).value
    assert jnp.allclose(x_plain, x_tagged)


def test_svd_raises_when_max_rank_too_small():
    # A genuinely rank-3 matrix declared rank 2: truncation would discard a
    # singular value above the rcond threshold, so the solve must raise.
    u = jax.random.normal(jax.random.PRNGKey(0), (10, 3))
    v = jax.random.normal(jax.random.PRNGKey(1), (10, 3))
    matrix = u @ v.T
    operator = lx.MatrixLinearOperator(matrix, lx.MaxRankTag(2))
    vector = jnp.arange(10.0) + 0.5
    with pytest.raises(eqx.EquinoxRuntimeError):
        lx.linear_solve(operator, vector, lx.SVD())


# ---------------------------------------------------------------------------
# HEVD truncation
# ---------------------------------------------------------------------------


def _hermitian_with_spectrum(key, eigvals):
    # `Q diag(eigvals) Q^T` with `Q` orthogonal: a (real-)Hermitian matrix with the
    # given eigenvalues. Zeros placed between nonzero eigenvalues of both signs land
    # in the interior of eigh's ascending order, exercising the fact that HEVD must
    # truncate by *magnitude* (unlike SVD, where the small values are a contiguous
    # tail).
    size = len(eigvals)
    q, _ = jnp.linalg.qr(jax.random.normal(key, (size, size)))
    d = jnp.asarray(eigvals, dtype=q.dtype)
    return (q * d[None, :]) @ q.T


def test_hevd_truncates_to_max_rank():
    # A genuinely rank-2 indefinite Hermitian matrix, declared rank 2: HEVD truncates
    # to 2 (eigenvalue, eigenvector) pairs and the solution is unchanged.
    matrix = _hermitian_with_spectrum(jax.random.PRNGKey(0), [3.0, -2.0, 0.0, 0.0, 0.0])
    solver = lx.HEVD()

    plain = lx.MatrixLinearOperator(matrix, lx.hermitian_tag)
    (w_full, v_full), ranks, _ = solver.init(plain, {})
    assert w_full.shape == (5,)
    assert v_full.shape == (5, 5)
    assert ranks.value == (0, 5)

    tagged = lx.MatrixLinearOperator(matrix, (lx.hermitian_tag, lx.MaxRankTag(2)))
    (w_t, v_t), ranks, _ = solver.init(tagged, {})
    assert ranks.value == (0, 2)
    assert w_t.shape == (5,)
    assert v_t.shape == (5, 5)

    vector = jnp.arange(5.0) + 0.5
    x_plain = lx.linear_solve(plain, vector, solver).value
    x_tagged = lx.linear_solve(tagged, vector, solver).value
    assert jnp.allclose(x_plain, x_tagged)


# PSD (eigenvalues >= 0) and NSD (<= 0) operators have their near-zero eigenvalues at
# a contiguous *end* of eigh's ascending order, so truncation is a slice rather than a
# reorder. `semidefinite_tag` is also a slice, but at an offset chosen at runtime from
# the sign of the spectrum. Indefinite operators need the reordering gather. Cover all
# four branches, and both signs of the runtime-resolved one.
@pytest.mark.parametrize("solver", (lx.HEVD(), lx.RandomisedHEVD(), lx.NystromHEVD()))
@pytest.mark.parametrize(
    "tag, eigvals",
    (
        (lx.hermitian_tag, [3.0, -2.0, 0.0, 0.0, 0.0]),  # indefinite -> reorder
        (lx.positive_semidefinite_tag, [3.0, 2.0, 0.0, 0.0, 0.0]),  # PSD -> slice tail
        (lx.negative_semidefinite_tag, [-3.0, -2.0, 0.0, 0.0, 0.0]),  # NSD -> head
        (lx.semidefinite_tag, [3.0, 2.0, 0.0, 0.0, 0.0]),  # +ve -> dynamic slice tail
        (lx.semidefinite_tag, [-3.0, -2.0, 0.0, 0.0, 0.0]),  # -ve -> dynamic slice head
    ),
)
def test_hevd_truncation_branches(tag, eigvals, solver):
    if isinstance(solver, lx.NystromHEVD) and tag is lx.hermitian_tag:
        pytest.skip("`NystromHEVD` needs a semidefinite operator.")
    matrix = _hermitian_with_spectrum(jax.random.PRNGKey(0), eigvals)
    plain = lx.MatrixLinearOperator(matrix, tag)
    tagged = lx.MatrixLinearOperator(matrix, (tag, lx.MaxRankTag(2)))

    (w_t, v_t), ranks, _ = solver.init(tagged, {})
    assert ranks.value == (0, 2)
    # The state keeps every eigenpair, ordered by descending magnitude: the retained
    # pairs lead, and the trailing ones span the null space.
    assert w_t.shape == (5,)
    assert v_t.shape == (5, 5)
    expected = sorted(eigvals, key=abs, reverse=True)
    assert jnp.allclose(w_t, jnp.array(expected), atol=1e-10)
    assert jnp.allclose(matrix @ v_t[:, 2:], 0, atol=1e-10)
    assert jnp.allclose(matrix @ v_t[:, :2], v_t[:, :2] * w_t[None, :2], atol=1e-10)

    vector = jnp.arange(5.0) + 0.5
    x_plain = lx.linear_solve(plain, vector, solver).value
    x_tagged = lx.linear_solve(tagged, vector, solver).value
    assert jnp.allclose(x_plain, x_tagged)


@pytest.mark.parametrize("solver", (lx.HEVD(), lx.RandomisedHEVD(), lx.NystromHEVD()))
@pytest.mark.parametrize(
    "tag, eigvals",
    (
        (lx.hermitian_tag, [3.0, -2.0, 1.5, 0.0, 0.0]),
        (lx.positive_semidefinite_tag, [3.0, 2.0, 1.5, 0.0, 0.0]),
        (lx.negative_semidefinite_tag, [-3.0, -2.0, -1.5, 0.0, 0.0]),
        (lx.semidefinite_tag, [3.0, 2.0, 1.5, 0.0, 0.0]),
        (lx.semidefinite_tag, [-3.0, -2.0, -1.5, 0.0, 0.0]),
    ),
)
def test_hevd_raises_when_max_rank_too_small(tag, eigvals, solver):
    if isinstance(solver, lx.NystromHEVD) and tag is lx.hermitian_tag:
        pytest.skip("`NystromHEVD` needs a semidefinite operator.")
    # A genuinely rank-3 Hermitian matrix declared rank 2: truncation would discard an
    # eigenvalue above the rcond threshold, so the solve must raise.
    matrix = _hermitian_with_spectrum(jax.random.PRNGKey(0), eigvals)
    operator = lx.MatrixLinearOperator(matrix, (tag, lx.MaxRankTag(2)))
    vector = jnp.arange(5.0) + 0.5
    with pytest.raises(eqx.EquinoxRuntimeError):
        lx.linear_solve(operator, vector, solver)


# ---------------------------------------------------------------------------
# Lower-bound verification and the exact-rank fast path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", (lx.SVD(), lx.HEVD()))
@pytest.mark.parametrize("tag", (lx.MinRankTag(6), lx.RankTag(6), lx.full_rank_tag))
def test_full_rank_tag_solves(solver, tag, getkey):
    matrix = jax.random.normal(getkey(), (6, 6))
    if isinstance(solver, lx.HEVD):
        matrix = matrix @ matrix.T + jnp.eye(6)
        tags = (lx.hermitian_tag, tag)
    else:
        tags = (tag,)
    tagged = lx.MatrixLinearOperator(matrix, tags)
    assert lx.is_full_rank(tagged)
    _, ranks, _ = solver.init(tagged, {})
    assert ranks.value == (6, 6)
    vector = jax.random.normal(getkey(), (6,))
    sol = lx.linear_solve(tagged, vector, solver)
    assert jnp.allclose(sol.value, jnp.linalg.solve(matrix, vector))
    assert sol.stats["rank"] == 6


@pytest.mark.parametrize("solver", (lx.SVD(), lx.HEVD()))
def test_exact_rank_tag_truncates_and_skips_mask(solver, getkey):
    # A genuinely rank-2 matrix tagged `RankTag(2)`: truncated to 2 components, all
    # certified nonzero, and matching the untagged solve.
    u = jax.random.normal(getkey(), (6, 2))
    if isinstance(solver, lx.HEVD):
        matrix = u @ u.T
        base_tags = (lx.positive_semidefinite_tag,)
    else:
        matrix = u @ jax.random.normal(getkey(), (2, 6))
        base_tags = ()
    plain = lx.MatrixLinearOperator(matrix, base_tags)
    tagged = lx.MatrixLinearOperator(matrix, (*base_tags, lx.RankTag(2)))
    _, ranks, _ = solver.init(tagged, {})
    assert ranks.value == (2, 2)
    _, ranks, _ = solver.init(plain, {})
    assert ranks.value == (0, 6)
    vector = jax.random.normal(getkey(), (6,))
    sol = lx.linear_solve(tagged, vector, solver)
    assert jnp.allclose(sol.value, lx.linear_solve(plain, vector, solver).value)
    assert sol.stats["rank"] == 2


@pytest.mark.parametrize("solver", (lx.SVD(), lx.HEVD()))
@pytest.mark.parametrize(
    "tag", (lx.MinRankTag(3), lx.RankTag(3), lx.RankRangeTag(3, 5), lx.MinRankTag(6))
)
def test_raises_when_min_rank_too_large(solver, tag, getkey):
    # A genuinely rank-2 matrix claimed to have rank at least 3.
    u = jax.random.normal(getkey(), (6, 2))
    if isinstance(solver, lx.HEVD):
        matrix = u @ u.T
        tags = (lx.hermitian_tag, tag)
    else:
        matrix = u @ jax.random.normal(getkey(), (2, 6))
        tags = (tag,)
    operator = lx.MatrixLinearOperator(matrix, tags)
    vector = jax.random.normal(getkey(), (6,))
    with pytest.raises(eqx.EquinoxRuntimeError):
        lx.linear_solve(operator, vector, solver)


@pytest.mark.parametrize("solver", (lx.SVD(), lx.HEVD()))
def test_ill_conditioned_full_rank_tag_raises(solver, getkey):
    # Structurally full rank but numerically singular (a singular value below rcond).
    # Untagged, the solver silently truncates it, like `scipy.linalg.lstsq`. Tagged as
    # full rank, this is an intentional hard error instead.
    q, _ = jnp.linalg.qr(jax.random.normal(getkey(), (5, 5)))
    matrix = (q * jnp.array([3.0, 2.0, 1.0, 0.5, 1e-20])[None, :]) @ q.T
    base_tags = (lx.hermitian_tag,) if isinstance(solver, lx.HEVD) else ()
    vector = jax.random.normal(getkey(), (5,))

    plain = lx.MatrixLinearOperator(matrix, base_tags)
    sol = lx.linear_solve(plain, vector, solver)
    assert sol.stats["rank"] == 4

    tagged = lx.MatrixLinearOperator(matrix, (*base_tags, lx.MinRankTag(5)))
    with pytest.raises(eqx.EquinoxRuntimeError):
        lx.linear_solve(tagged, vector, solver)


def test_full_rank_svd_jvp_and_gram(getkey):
    # The exact-rank flag survives the transpose/gram shortcuts used by the JVP.
    matrix = jax.random.normal(getkey(), (7, 4))
    vector = jax.random.normal(getkey(), (7,))
    t_matrix = jax.random.normal(getkey(), (7, 4))

    def solve(m, tags):
        op = lx.MatrixLinearOperator(m, tags)
        return lx.linear_solve(op, vector, lx.SVD()).value

    expected = jax.jvp(lambda m: solve(m, ()), (matrix,), (t_matrix,))
    got = jax.jvp(lambda m: solve(m, lx.MinRankTag(4)), (matrix,), (t_matrix,))
    assert jnp.allclose(expected[0], got[0])
    assert jnp.allclose(expected[1], got[1])


def _count_solves(jaxpr):
    count = 0
    for eqn in jaxpr.eqns:
        count += eqn.primitive.name == "linear_solve"
        for param in eqn.params.values():
            for sub in param if isinstance(param, (list, tuple)) else (param,):
                # A `ClosedJaxpr` is matched by its `.jaxpr`, as newer JAX no longer
                # exports it from `jax.extend.core`.
                if isinstance(sub, jax_core.Jaxpr):
                    count += _count_solves(sub)
                elif isinstance(getattr(sub, "jaxpr", None), jax_core.Jaxpr):
                    count += _count_solves(sub.jaxpr)
    return count


@pytest.mark.parametrize("solver", (lx.SVD(), lx.HEVD()))
@pytest.mark.parametrize("tag", (lx.RankTag(5), lx.full_rank_tag))
def test_full_rank_tag_skips_pseudoinverse_jvp_terms(solver, tag, getkey):
    # A rank-deficient-capable solver on an operator declared full rank: the
    # pseudoinverse terms of the JVP are exactly zero, so their solves are skipped.
    matrix = jax.random.normal(getkey(), (5, 5))
    matrix = matrix @ matrix.T + jnp.eye(5)
    t_matrix = jax.random.normal(getkey(), (5, 5))
    t_matrix = t_matrix + t_matrix.T
    vector = jax.random.normal(getkey(), (5,))

    def jvp(tags):
        def solve(m):
            op = lx.MatrixLinearOperator(m, (lx.hermitian_tag, *tags))
            return lx.linear_solve(op, vector, solver).value

        return lambda m, t: jax.jvp(solve, (m,), (t,))

    plain, tagged = jvp(()), jvp((tag,))
    expected, got = plain(matrix, t_matrix), tagged(matrix, t_matrix)
    assert jnp.allclose(expected[0], got[0])
    assert jnp.allclose(expected[1], got[1])
    num_plain = _count_solves(jax.make_jaxpr(plain)(matrix, t_matrix).jaxpr)
    num_tagged = _count_solves(jax.make_jaxpr(tagged)(matrix, t_matrix).jaxpr)
    # Primal and `A⁺(-A'x)` only, against the primal, both adjoint terms and the `A⁺`.
    assert num_tagged == 2
    assert num_plain > num_tagged


# ---------------------------------------------------------------------------
# Diagonal and Circulant: verification of the bounds and skipping the mask
# ---------------------------------------------------------------------------


def _circulant_with_spectrum(eigvals):
    # A real circulant operator needs a conjugate-symmetric spectrum; `eigvals` is the
    # `rfft` half of it.
    n = 2 * (len(eigvals) - 1)
    column = jnp.fft.irfft(jnp.asarray(eigvals, dtype=jnp.complex128), n=n)
    return lx.CirculantLinearOperator(column)


def _rank_deficient(solver_type, tags=()):
    # Rank 3 out of 6, for each of Diagonal and Circulant.
    if solver_type is lx.Diagonal:
        diag = jnp.array([3.0, 2.0, 1.0, 0.0, 0.0, 0.0])
        return lx.DiagonalLinearOperator(diag), lx.MatrixLinearOperator(
            jnp.diag(diag), (lx.diagonal_tag, *tags)
        )
    # `rfft` half of a length-6 spectrum: DC, two conjugate pairs, Nyquist. Zeroing one
    # pair and the Nyquist term leaves rank 1 + 2 = 3.
    op = _circulant_with_spectrum([3.0, 2.0, 0.0, 0.0])
    return op, lx.TaggedLinearOperator(op, tags)


@pytest.mark.parametrize("solver_type", (lx.Diagonal, lx.Circulant))
def test_diagonal_circulant_full_rank_skips_mask(solver_type, getkey):
    if solver_type is lx.Diagonal:
        matrix = jnp.diag(jax.random.uniform(getkey(), (6,)) + 1)
        tagged = lx.MatrixLinearOperator(matrix, (lx.diagonal_tag, lx.RankTag(6)))
    else:
        op = _circulant_with_spectrum([4.0, 3.0, 2.0, 1.0])
        matrix = op.as_matrix()
        tagged = lx.TaggedLinearOperator(op, lx.MinRankTag(6))
    solver = solver_type()
    if solver_type is lx.Diagonal:
        _, ranks, _ = lx.Diagonal().init(tagged, {})
    else:
        (_, _, ranks), _ = lx.Circulant().init(tagged, {})
    assert ranks.value == (6, 6)
    vector = jax.random.normal(getkey(), (6,))
    sol = lx.linear_solve(tagged, vector, solver)
    assert jnp.allclose(sol.value, jnp.linalg.solve(matrix, vector))
    sign, logabsdet = lx.slogdet(tagged, solver)
    expected_sign, expected_logabsdet = jnp.linalg.slogdet(matrix)
    assert jnp.allclose(sign, expected_sign)
    assert jnp.allclose(logabsdet, expected_logabsdet)


@pytest.mark.parametrize("solver_type", (lx.Diagonal, lx.Circulant))
@pytest.mark.parametrize(
    "tag", (lx.MinRankTag(3), lx.MaxRankTag(3), lx.MaxRankTag(4), lx.RankTag(3))
)
def test_diagonal_circulant_correct_rank_solves(solver_type, tag, getkey):
    # A genuinely rank-3 operator with a correct bound: no error, and the usual masked
    # pseudoinverse solve.
    plain, tagged = _rank_deficient(solver_type, (tag,))
    vector = jax.random.normal(getkey(), (6,))
    x_plain = lx.linear_solve(plain, vector, solver_type()).value
    x_tagged = lx.linear_solve(tagged, vector, solver_type()).value
    assert jnp.allclose(x_plain, x_tagged)


@pytest.mark.parametrize("solver_type", (lx.Diagonal, lx.Circulant))
@pytest.mark.parametrize("tag", (lx.MinRankTag(4), lx.RankTag(6)))
def test_diagonal_circulant_raises_when_min_rank_too_large(solver_type, tag, getkey):
    _, tagged = _rank_deficient(solver_type, (tag,))
    vector = jax.random.normal(getkey(), (6,))
    with pytest.raises(eqx.EquinoxRuntimeError):
        lx.linear_solve(tagged, vector, solver_type())


@pytest.mark.parametrize("solver_type", (lx.Diagonal, lx.Circulant))
@pytest.mark.parametrize("tag", (lx.MaxRankTag(0), lx.MaxRankTag(2), lx.RankTag(2)))
@pytest.mark.parametrize("auto", (False, True))
def test_diagonal_circulant_raises_when_max_rank_too_small(
    solver_type, tag, auto, getkey
):
    # For the circulant, 2 also splits a pair of conjugate eigenvalues.
    _, tagged = _rank_deficient(solver_type, (tag,))
    solver = lx.AutoLinearSolver(well_posed=False) if auto else solver_type()
    vector = jax.random.normal(getkey(), (6,))
    with pytest.raises(eqx.EquinoxRuntimeError, match="rank at most"):
        lx.linear_solve(tagged, vector, solver)


@pytest.mark.parametrize("solver_type", (lx.Diagonal, lx.Circulant))
def test_diagonal_circulant_zero_operator_max_rank(solver_type):
    op_type = {
        lx.Diagonal: lx.DiagonalLinearOperator,
        lx.Circulant: lx.CirculantLinearOperator,
    }[solver_type]
    op = lx.TaggedLinearOperator(op_type(jnp.zeros(4)), lx.MaxRankTag(0))
    sol = lx.linear_solve(op, jnp.ones(4), solver_type())
    assert jnp.array_equal(sol.value, jnp.zeros(4))


def test_circulant_complex_max_rank(getkey):
    eigvals = jnp.array([3.0, 2.0j, 0.0, 1.0 - 1.0j], dtype=jnp.complex128)
    op = lx.CirculantLinearOperator(jnp.fft.ifft(eigvals))
    lx.Circulant().init(lx.TaggedLinearOperator(op, lx.MaxRankTag(3)), {})
    with pytest.raises(eqx.EquinoxRuntimeError, match="rank at most 2"):
        lx.Circulant().init(lx.TaggedLinearOperator(op, lx.MaxRankTag(2)), {})


@pytest.mark.parametrize("is_complex", (False, True))
def test_circulant_singular_tagged_full_rank_raises(is_complex):
    # A full-rank tag on a singular circulant is checked in `init`, so `slogdet` raises
    # rather than returning the exact-zero `(0, -inf)` of an untagged `well_posed`
    # solver.
    if is_complex:
        eigvals = jnp.array([3.0, 2.0j, 0.0, 1.0 - 1.0j], dtype=jnp.complex128)
        op = lx.CirculantLinearOperator(jnp.fft.ifft(eigvals))
    else:
        op = _circulant_with_spectrum([3.0, 2.0, 0.0, 1.0])
    tagged = lx.TaggedLinearOperator(op, lx.RankTag(op.in_size()))
    solver = lx.Circulant(well_posed=False)
    with pytest.raises(eqx.EquinoxRuntimeError, match="rank"):
        solver.init(tagged, {})
    with pytest.raises(eqx.EquinoxRuntimeError, match="rank"):
        lx.slogdet(tagged, solver)


@pytest.mark.parametrize("solver_type", (lx.Diagonal, lx.Circulant))
def test_diagonal_circulant_well_posed_ignores_min_rank(solver_type, getkey):
    # `well_posed=True` never masks, so there is no rcond cutoff to check against: an
    # entry below the default cutoff (~5e-15 here) does not trip the rank check.
    if solver_type is lx.Diagonal:
        op = lx.MatrixLinearOperator(
            jnp.diag(jnp.array([3.0, 2.0, 1e-15])), (lx.diagonal_tag, lx.RankTag(3))
        )
    else:
        op = lx.TaggedLinearOperator(
            _circulant_with_spectrum([3.0, 2.0, 1e-15]), lx.RankTag(4)
        )
    vector = jax.random.normal(getkey(), (op.in_size(),))
    sol = lx.linear_solve(op, vector, solver_type(well_posed=True))
    assert jnp.all(jnp.isfinite(sol.value))


@pytest.mark.parametrize(
    "solver, tags",
    [
        (lx.AutoLinearSolver(well_posed=True), ()),
        (lx.AutoLinearSolver(well_posed=None), ()),
        (lx.LU(), ()),
        (lx.QR(), ()),
        (lx.Cholesky(), lx.positive_semidefinite_tag),
        (lx.Triangular(), lx.lower_triangular_tag),
        (lx.Tridiagonal(), lx.tridiagonal_tag),
        (lx.Diagonal(well_posed=True), lx.diagonal_tag),
        (lx.Circulant(well_posed=True), lx.circulant_tag),
        (lx.CG(rtol=1e-6, atol=1e-6), lx.positive_semidefinite_tag),
        (lx.BiCGStab(rtol=1e-6, atol=1e-6), ()),
        (lx.GMRES(rtol=1e-6, atol=1e-6), ()),
        (lx.Normal(lx.Cholesky()), ()),
    ],
)
def test_full_rank_solver_init_rejects_low_rank(solver, tags):
    # Checking in `init` means that a rank-deficient operator cannot bypass the check by
    # passing `linear_solve(..., state=solver.init(...))`.
    operator = lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(jnp.eye(4), tags), lx.MaxRankTag(2)
    )
    # The error should name the solver that the user passed, not one that it wraps.
    match = rf"rank at most 2, .*\({type(solver).__name__}\)"
    with pytest.raises(ValueError, match=match):
        solver.init(operator, {})


class _AttainsMaxRank(lx.AbstractLinearSolver):
    """Assumes operators attain their maximum rank based on their tags and structure,
    but does not require that to be full rank."""

    solver: lx.AbstractLinearSolver = lx.SVD()

    def init(self, operator, options):
        return self.solver.init(operator, options)

    def compute(self, state, vector, options):
        return self.solver.compute(state, vector, options)

    def transpose(self, state, options):
        return self.solver.transpose(state, options)

    def conj(self, state, options):
        return self.solver.conj(state, options)

    def assume_full_rank(self):
        return True


def test_assume_full_rank_low_rank_jvp(getkey):
    # `assume_full_rank` means "attains `max_rank`", so the pseudoinverse terms of the
    # JVP are still needed if the operator could not be full rank based on its tags or
    # structure.
    a, t_a = jr.normal(getkey(), (2, 5, 2))
    b, t_b = jr.normal(getkey(), (2, 2, 4))
    vector = jr.normal(getkey(), (5,))

    def solve(a, b, solver):
        operator = lx.MatrixLinearOperator(a) @ lx.MatrixLinearOperator(b)
        return lx.linear_solve(operator, vector, solver).value

    def jvp(solver):
        return jax.jvp(lambda a, b: solve(a, b, solver), (a, b), (t_a, t_b))

    assert tree_allclose(jvp(_AttainsMaxRank()), jvp(lx.SVD()))


@pytest.mark.parametrize("rank_tag", (lx.RankTag(2), lx.MaxRankTag(2)))
def test_assume_full_rank_low_rank_semidefinite_partial_isometry(rank_tag, getkey):
    # A low-rank projector is a valid operator for a solver that assumes `max_rank`,
    # unlike one assumed to be full rank, which can only be the identity.
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (5, 2)))
    projector = lx.MatrixLinearOperator(
        q @ q.T, (lx.partial_isometry_tag, lx.positive_semidefinite_tag, rank_tag)
    )
    vector = jr.normal(getkey(), (5,))
    solution = lx.linear_solve(projector, vector, _AttainsMaxRank())
    assert tree_allclose(solution.value, q @ (q.T @ vector))
    assert solution.stats == {}  # The solver, which returns the rank, was not used.


@pytest.mark.parametrize(
    "shape, tags, expected",
    [
        ((4, 4), lx.full_rank_tag, lx.LU),
        ((6, 4), lx.full_rank_tag, lx.QR),
        ((4, 6), lx.full_rank_tag, lx.QR),
        ((4, 4), (lx.full_rank_tag, lx.positive_semidefinite_tag), lx.Cholesky),
        ((4, 4), (lx.full_rank_tag, lx.lower_triangular_tag), lx.Triangular),
        ((4, 4), (lx.full_rank_tag, lx.tridiagonal_tag), lx.Tridiagonal),
        # These check the claim cheaply.
        ((4, 4), (lx.full_rank_tag, lx.diagonal_tag), lx.Diagonal(well_posed=False)),
        ((4, 4), (lx.full_rank_tag, lx.circulant_tag), lx.Circulant(well_posed=False)),
        # Not known to be full rank.
        ((4, 4), lx.MinRankTag(3), lx.SVD),
        ((4, 4), lx.hermitian_tag, lx.HEVD),
        ((6, 4), (), lx.SVD),
    ],
)
def test_auto_well_posed_false_full_rank(shape, tags, expected, getkey):
    solver = lx.AutoLinearSolver(well_posed=False)
    # Has every structure above.
    operator = lx.MatrixLinearOperator(2 * jnp.eye(*shape), tags)
    selected = solver.select_solver(operator)
    if isinstance(expected, type):
        assert isinstance(selected, expected)
    else:
        assert selected == expected
    vector = jr.normal(getkey(), shape[:1])
    solution = lx.linear_solve(operator, vector, solver).value
    assert tree_allclose(solution, operator.as_matrix().T @ vector / 4)
