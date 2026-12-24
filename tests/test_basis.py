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

import re
from typing import Any

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import jax.random as jr
import jaxtyping
import lineax as lx
import numpy as np
import pytest
from lineax._solve import partial_isometry_fast_path
from lineax._solver.ormqr import ormqr

from .helpers import _zero_circulant_modes, finite_difference_jvp


_dtypes = (jnp.float64, jnp.complex128)
_spaces = ("row", "null")
_basis_fns = {"row": lx.row_space, "null": lx.null_space}


def _low_rank(getkey, m, n, rank, dtype):
    """A random `m x n` matrix of the given rank, whose nonzero singular values lie in
    `[1, 2]`, so that the rank is unambiguous and derivatives are well-conditioned."""
    left, _ = jnp.linalg.qr(jr.normal(getkey(), (m, rank), dtype))
    right, _ = jnp.linalg.qr(jr.normal(getkey(), (n, rank), dtype))
    s = jr.uniform(getkey(), (rank,), minval=1.0, maxval=2.0).astype(dtype)
    return left @ jnp.diag(s) @ right.conj().T


def _projector(matrix, space):
    """The reference orthogonal projector onto the row space or null space, from the
    materialised pseudoinverse."""
    p_row = jnp.linalg.pinv(matrix, hermitian=False) @ matrix
    if space == "row":
        return p_row
    return jnp.eye(matrix.shape[1], dtype=matrix.dtype) - p_row


def _cases(getkey, dtype):
    """`(matrix, operator, solver, rank)`, covering each solver's branches."""
    wide = jr.normal(getkey(), (3, 6), dtype)
    tall = jr.normal(getkey(), (6, 3), dtype)
    square = jr.normal(getkey(), (4, 4), dtype)
    low = _low_rank(getkey, 6, 4, 2, dtype)
    hpsd = jr.normal(getkey(), (5, 3), dtype)
    hpsd = hpsd @ hpsd.conj().T
    hindef = _low_rank(getkey, 5, 3, 3, dtype)
    hindef = hindef @ jnp.diag(jnp.array([2.0, -1.0, 3.0], dtype)) @ hindef.conj().T
    diag = jnp.array([2.0, 0.0, -1.0, 0.0, 3.0], dtype)
    column = _zero_circulant_modes(jr.normal(getkey(), (6,), dtype))
    matrix = lambda x, *tags: lx.MatrixLinearOperator(x, tags)
    return [
        (wide, matrix(wide), lx.QR(), 3),
        (wide, matrix(wide), lx.AutoLinearSolver(well_posed=None), 3),
        (tall, matrix(tall), lx.QR(), 3),
        (square, matrix(square), lx.LU(), 4),
        (low, matrix(low), lx.SVD(), 2),
        (low, matrix(low, lx.RankTag(2)), lx.SVD(), 2),
        (low, matrix(low, lx.MaxRankTag(3)), lx.SVD(), 2),
        (low, matrix(low, lx.MinRankTag(1)), lx.SVD(), 2),
        (tall, matrix(tall), lx.SVD(), 3),
        (hpsd, matrix(hpsd, lx.positive_semidefinite_tag), lx.HEVD(), 3),
        (
            hpsd,
            matrix(hpsd, lx.positive_semidefinite_tag, lx.RankTag(3)),
            lx.HEVD(),
            3,
        ),
        (hindef, matrix(hindef, lx.hermitian_tag, lx.MaxRankTag(4)), lx.HEVD(), 3),
        (hindef, matrix(hindef, lx.hermitian_tag), lx.HEVD(), 3),
        # A sketch as large as the operator, so it holds the null space too.
        (
            hindef,
            matrix(hindef, lx.hermitian_tag, lx.MaxRankTag(4)),
            lx.RandomisedHEVD(),
            3,
        ),
        (hindef, matrix(hindef, lx.MaxRankTag(4)), lx.RandomisedSVD(), 3),
        (jnp.diag(diag), lx.DiagonalLinearOperator(diag), lx.Diagonal(), 3),
        (
            lx.CirculantLinearOperator(column).as_matrix(),
            lx.CirculantLinearOperator(column),
            lx.Circulant(),
            None,
        ),
    ]


def _case_ids():
    return [
        "qr-wide",
        "auto-wide",
        "qr-tall",
        "lu",
        "svd-untagged",
        "svd-rank",
        "svd-max-rank",
        "svd-min-rank",
        "svd-full",
        "hevd-psd",
        "hevd-psd-rank",
        "hevd-indefinite-max-rank",
        "hevd-indefinite",
        "randomised-hevd",
        "randomised-svd",
        "diagonal",
        "circulant",
    ]


@pytest.mark.parametrize("case", range(len(_case_ids())), ids=_case_ids())
@pytest.mark.parametrize("space", _spaces)
@pytest.mark.parametrize("dtype", _dtypes)
def test_eager_oracle(case, space, dtype, getkey):
    matrix, operator, solver, rank = _cases(getkey, dtype)[case]
    basis = _basis_fns[space](operator, solver)
    z = basis.as_matrix()
    n = matrix.shape[1]
    assert z.shape[0] == n
    assert lx.is_partial_isometry(basis) or isinstance(basis, lx.IdentityLinearOperator)
    # The basis spans exactly the subspace: `ZZᴴ` is its orthogonal projector.
    np.testing.assert_allclose(
        z @ z.conj().T, _projector(matrix, space), rtol=1e-8, atol=1e-8
    )
    # The columns are orthonormal, except for zero columns where the mask falls.
    ztz = z.conj().T @ z
    is_kept = jnp.diag(ztz).real > 0.5
    np.testing.assert_allclose(ztz, jnp.diag(is_kept.astype(dtype)), atol=1e-8)
    # A basis declared full rank (`unitary_tag`) has orthonormal columns.
    if lx.is_full_rank(basis):
        np.testing.assert_allclose(ztz, np.eye(z.shape[1]), atol=1e-8)
    if space == "null":
        np.testing.assert_allclose(matrix @ z, 0, atol=1e-8)
    # The lazy transposes agree with the materialised ones (including the complex
    # conjugation convention of the `ormqr` transpose rule).
    if z.shape[1] > 0:
        np.testing.assert_allclose(basis.T.as_matrix(), z.T, atol=1e-12)
        np.testing.assert_allclose(basis.H.as_matrix(), z.conj().T, atol=1e-12)
    # Adjoint identity `⟨Zv, u⟩ = ⟨v, Zᴴu⟩`.
    if z.shape[1] > 0:
        v = jr.normal(getkey(), (z.shape[1],), dtype)
        u = jr.normal(getkey(), (n,), dtype)
        lhs = jnp.vdot(basis.mv(v), u)
        rhs = jnp.vdot(v, basis.H.mv(u))
        np.testing.assert_allclose(lhs, rhs, rtol=1e-10)
    del rank


@pytest.mark.parametrize("dtype", _dtypes)
def test_rank_bounds(dtype, getkey):
    """The row space takes `max_rank` columns and the null space everything from
    `min_rank`: each errs on the side of too many columns, which masking recovers."""
    matrix = _low_rank(getkey, 6, 5, 2, dtype)
    for tags, lo, hi in [
        ((), 0, 5),
        ((lx.MaxRankTag(3),), 0, 3),
        ((lx.MinRankTag(1),), 1, 5),
        ((lx.RankRangeTag(lo=1, hi=4),), 1, 4),
        ((lx.RankTag(2),), 2, 2),
    ]:
        operator = lx.MatrixLinearOperator(matrix, tags)
        row = lx.row_space(operator, lx.SVD())
        null = lx.null_space(operator, lx.SVD())
        assert row.in_size() == hi
        assert null.in_size() == 5 - lo
        # However many columns, the spans are right.
        z_row, z_null = row.as_matrix(), null.as_matrix()
        np.testing.assert_allclose(
            z_row @ z_row.conj().T, _projector(matrix, "row"), atol=1e-8
        )
        np.testing.assert_allclose(
            z_null @ z_null.conj().T, _projector(matrix, "null"), atol=1e-8
        )


def test_exact_rank_skips_mask(getkey):
    """`min_rank == max_rank` takes the no-mask path, whose columns are orthonormal,
    and agrees with the masked path."""
    matrix = _low_rank(getkey, 6, 5, 2, jnp.float64)
    for space in _spaces:
        exact = _basis_fns[space](
            lx.MatrixLinearOperator(matrix, lx.RankTag(2)), lx.SVD()
        )
        masked = _basis_fns[space](lx.MatrixLinearOperator(matrix), lx.SVD())
        z_exact, z_masked = exact.as_matrix(), masked.as_matrix()
        # Only the unmasked basis is known to have orthonormal columns.
        assert lx.is_full_rank(exact) and lx.is_partial_isometry(exact)
        assert not lx.is_full_rank(masked) and lx.is_partial_isometry(masked)
        # So a full-rank solver takes the fast path `Zᴴ` only for the unmasked one.
        assert partial_isometry_fast_path(lx.QR(), exact, {})
        assert not partial_isometry_fast_path(lx.QR(), masked, {})
        k = 2 if space == "row" else 3
        assert z_exact.shape == (5, k)
        np.testing.assert_allclose(z_exact.T @ z_exact, np.eye(k), atol=1e-10)
        np.testing.assert_allclose(
            z_exact @ z_exact.T, z_masked @ z_masked.T, atol=1e-8
        )


def test_min_rank_overshoot_raises(getkey):
    """Overshooting `min_rank` would silently drop null directions, as no mask can add
    columns back. It must be caught instead."""
    matrix = _low_rank(getkey, 6, 5, 2, jnp.float64)
    operator = lx.MatrixLinearOperator(matrix, lx.MinRankTag(3))
    with pytest.raises(Exception, match="rank at least 3"):
        jax.block_until_ready(lx.null_space(operator, lx.SVD()).as_matrix())


def test_max_rank_undershoot_raises(getkey):
    matrix = _low_rank(getkey, 6, 5, 3, jnp.float64)
    operator = lx.MatrixLinearOperator(matrix, lx.MaxRankTag(2))
    with pytest.raises(Exception, match="rank at most 2"):
        jax.block_until_ready(lx.row_space(operator, lx.SVD()).as_matrix())


def test_economy_svd_null_space_raises(getkey):
    matrix = _low_rank(getkey, 3, 6, 2, jnp.float64)
    operator = lx.MatrixLinearOperator(matrix)
    with pytest.raises(ValueError, match="economy SVD"):
        lx.null_space(operator, lx.SVD())
    # ...but its row space is available.
    z = lx.row_space(operator, lx.SVD()).as_matrix()
    np.testing.assert_allclose(z @ z.T, _projector(matrix, "row"), atol=1e-8)


@pytest.mark.parametrize("solver_cls", (lx.RandomisedHEVD, lx.RandomisedSVD))
def test_randomised_sketch(solver_cls, getkey):
    # A sketch smaller than the operator still holds its range, but not its null space.
    factor = jr.normal(getkey(), (5, 3))
    matrix = factor @ jnp.diag(jnp.array([2.0, -1.0, 3.0])) @ factor.T
    operator = lx.MatrixLinearOperator(matrix, (lx.hermitian_tag, lx.MaxRankTag(3)))
    solver = solver_cls(oversample=0)
    z = lx.row_space(operator, solver).as_matrix()
    assert z.shape == (5, 3)
    np.testing.assert_allclose(z @ z.T, _projector(matrix, "row"), atol=1e-8)
    with pytest.raises(ValueError, match="sketch"):
        lx.null_space(operator, solver)


def test_trivial_subspaces(getkey):
    """Full column rank: the row space is the whole domain and the null space is
    trivial. Neither needs the primitive."""
    for matrix, solver in [
        (jr.normal(getkey(), (6, 3)), lx.QR()),
        (jr.normal(getkey(), (4, 4)), lx.LU()),
        (jr.normal(getkey(), (4, 4)), lx.AutoLinearSolver(well_posed=True)),
    ]:
        operator = lx.MatrixLinearOperator(matrix)
        assert isinstance(lx.row_space(operator, solver), lx.IdentityLinearOperator)
        null = lx.null_space(operator, solver)
        assert null.as_matrix().shape == (matrix.shape[1], 0)
    spd = jr.normal(getkey(), (4, 4))
    spd = lx.MatrixLinearOperator(spd @ spd.T, lx.positive_semidefinite_tag)
    assert isinstance(lx.row_space(spd, lx.Cholesky()), lx.IdentityLinearOperator)
    assert lx.null_space(spd, lx.Cholesky()).in_size() == 0


def test_unavailable_raises(getkey):
    """`solver.basis` may return `None`. That is never taken to mean that the columns
    are independent, which is only concluded from the solver and the operator."""

    class NoBasis(lx.SVD):
        def basis(self, state, options, space):
            return None

    square = lx.MatrixLinearOperator(jr.normal(getkey(), (4, 4)))
    for fn in _basis_fns.values():
        with pytest.raises(NotImplementedError, match="NoBasis"):
            fn(square, NoBasis())
    full_rank = lx.TaggedLinearOperator(square, lx.full_rank_tag)
    assert lx.null_space(full_rank, NoBasis()).in_size() == 0
    assert isinstance(lx.row_space(full_rank, NoBasis()), lx.IdentityLinearOperator)


@pytest.mark.parametrize("dtype", _dtypes)
def test_transposed_state(dtype, getkey):
    """The basis for `Aᴴ` can be read off a state for `A`."""
    for shape in ((6, 3), (4, 4), (3, 6)):
        operator = lx.MatrixLinearOperator(jr.normal(getkey(), shape, dtype))
        solvers: tuple[Any, ...] = (lx.QR(), lx.SVD())
        for solver in solvers:
            state = solver.init(operator, {})
            state, options = solver.conj(*solver.transpose(state, {}))
            z = lx.row_space(operator.H, solver, state=state, options=options)
            z = z.as_matrix()
            np.testing.assert_allclose(
                z @ z.conj().T, _projector(operator.H.as_matrix(), "row"), atol=1e-8
            )


@pytest.mark.parametrize("well_posed", (None, False))
def test_zero_dimensions(well_posed, getkey):
    solver = lx.AutoLinearSolver(well_posed=well_posed)
    for m, n in ((0, 0), (3, 0), (0, 3)):
        # Every vector is in the null space, and only zero is in the row space.
        operator = lx.MatrixLinearOperator(jnp.zeros((m, n)))
        for space, expected in (("null", jnp.eye(n)), ("row", jnp.zeros((n, n)))):
            z = _basis_fns[space](operator, solver).as_matrix()
            np.testing.assert_allclose(z @ z.T, expected, atol=1e-12)
    # So that these can be composed.
    square = lx.MatrixLinearOperator(jr.normal(getkey(), (4, 4)), lx.full_rank_tag)
    null = lx.null_space(square, solver)
    assert lx.row_space(null, solver).in_size() == 0
    z = lx.null_space(null.H, lx.QR()).as_matrix()
    np.testing.assert_allclose(z @ z.T, jnp.eye(4), atol=1e-12)


def test_constrained_least_squares(getkey):
    """The example in the documentation, against the KKT conditions."""
    a, c = jr.normal(getkey(), (8, 5)), jr.normal(getkey(), (2, 5))
    b, d = jr.normal(getkey(), (8,)), jr.normal(getkey(), (2,))

    def solve(a, c):
        A, C = lx.MatrixLinearOperator(a), lx.MatrixLinearOperator(c)
        x0 = lx.linear_solve(C, d, lx.QR()).value
        Z = lx.null_space(C)
        z = lx.linear_solve(A @ Z, b - A.mv(x0), lx.QR()).value
        return x0 + Z.mv(z)

    def solve_kkt(a, c):
        kkt = jnp.block([[a.T @ a, c.T], [c, jnp.zeros((2, 2))]])
        return jnp.linalg.solve(kkt, jnp.concatenate([a.T @ b, d]))[:5]

    np.testing.assert_allclose(solve(a, c), solve_kkt(a, c), atol=1e-8)
    for argnum in (0, 1):
        np.testing.assert_allclose(
            jax.jacrev(solve, argnum)(a, c),
            jax.jacrev(solve_kkt, argnum)(a, c),
            atol=1e-7,
        )


@pytest.mark.parametrize("space", _spaces)
def test_zero_operator(space, getkey):
    fn = _functional(space, (lx.MaxRankTag(0),), lx.SVD(), jnp.arange(3.0), jnp.ones(3))
    # `ZZᴴ` is zero for the row space, and the identity for the null space.
    expected = 0.0 if space == "row" else 6.0
    np.testing.assert_allclose(fn(jnp.zeros((4, 3))), expected, atol=1e-12)
    # The rank is constant within the tagged family, so only the zero tangent is valid.
    grad = jax.grad(fn)(jnp.zeros((4, 3)))
    assert jnp.all(jnp.isfinite(grad))


@pytest.mark.parametrize("dtype", _dtypes)
def test_unitary_skips_solver(dtype, getkey):
    """A `unitary_tag`ged operator's own rows are a basis of its row space."""

    class NoFactorise(lx.QR):
        def init(self, operator, options):
            leaves = jax.tree_util.tree_leaves(operator)
            # An abstract trace, to run the solver's checks, is fine.
            assert all(isinstance(x, jax.core.Tracer) for x in leaves)
            return super().init(operator, options)

    q, _ = jnp.linalg.qr(jr.normal(getkey(), (6, 3), dtype))
    tall = lx.MatrixLinearOperator(q, lx.unitary_tag)
    row = lx.row_space(tall.H, NoFactorise())
    assert lx.is_unitary(row)
    np.testing.assert_allclose(row.as_matrix(), q)
    row = lx.row_space(tall, NoFactorise())
    assert isinstance(row, lx.IdentityLinearOperator)
    assert lx.null_space(tall, NoFactorise()).in_size() == 0
    # The null space of a wide one still needs the solver.
    null = lx.null_space(tall.H, lx.QR()).as_matrix()
    np.testing.assert_allclose(
        null @ null.conj().T, _projector(q.conj().T, "null"), atol=1e-10
    )

    # Within the family of matrices with orthonormal rows, the projector has the same
    # derivatives with and without the tag.
    v = jr.normal(getkey(), (6,), dtype)
    x, t_x = jr.normal(getkey(), (6, 3), dtype), jr.normal(getkey(), (6, 3), dtype)

    def projected(x, tags):
        q, _ = jnp.linalg.qr(x)
        z = lx.row_space(lx.MatrixLinearOperator(q.conj().T, tags), lx.QR())
        return z.mv(z.H.mv(v))

    out, t_out = jax.jvp(lambda x: projected(x, lx.unitary_tag), (x,), (t_x,))
    ref, t_ref = jax.jvp(lambda x: projected(x, ()), (x,), (t_x,))
    np.testing.assert_allclose(out, ref, atol=1e-10)
    np.testing.assert_allclose(t_out, t_ref, atol=1e-10)


@pytest.mark.parametrize("space", _spaces)
def test_truncated_derivative_raises(space, getkey):
    """As for `linear_solve`: the rules hold for the row and null space of the operator
    itself, not for those of a lower-rank approximation of it."""
    matrix = jr.normal(getkey(), (5, 5))
    v = jr.normal(getkey(), (5,))
    solver = lx.RandomisedSVD(target_rank=2)
    # The approximation is rank-deficient, even if the operator is not.
    full_rank = lx.MatrixLinearOperator(matrix, lx.full_rank_tag)
    assert lx.row_space(full_rank, solver).in_size() == 2

    def fn(matrix, v):
        z = _basis_fns[space](lx.MatrixLinearOperator(matrix), solver)
        return z.mv(z.H.mv(v))

    with pytest.raises(NotImplementedError, match="target_rank"):
        jax.jvp(lambda matrix: fn(matrix, v), (matrix,), (matrix,))
    # The basis is still linear in the vector.
    _, t_out = jax.jvp(lambda v: fn(matrix, v), (v,), (v,))
    np.testing.assert_allclose(t_out, fn(matrix, v), atol=1e-12)


def test_pytree_domain(getkey):
    matrix = jr.normal(getkey(), (2, 5))
    struct = {
        "a": jax.ShapeDtypeStruct((2,), jnp.float64),
        "b": (jax.ShapeDtypeStruct((3,), jnp.float64)),
    }

    def fn(x):
        return matrix @ jnp.concatenate([x["a"], x["b"]])

    operator = lx.FunctionLinearOperator(fn, struct)
    null = lx.null_space(operator, lx.QR())
    assert eqx.tree_equal(null.out_structure(), struct) is True
    c = jr.normal(getkey(), (3,))
    np.testing.assert_allclose(operator.mv(null.mv(c)), 0, atol=1e-12)
    # Trivial subspaces keep the structure too.
    square = lx.FunctionLinearOperator(lambda x: {"a": x["a"], "b": 2 * x["b"]}, struct)
    row = lx.row_space(square, lx.LU())
    assert isinstance(row, lx.IdentityLinearOperator)
    assert eqx.tree_equal(row.out_structure(), struct) is True
    null = lx.null_space(square, lx.LU())
    assert null.in_size() == 0
    assert eqx.tree_equal(null.out_structure(), struct) is True


def test_invalid_inputs(getkey):
    matrix = jr.normal(getkey(), (3, 6))
    # Under the test suite's runtime typechecking this is caught by the annotation.
    with pytest.raises((ValueError, jaxtyping.TypeCheckError)):
        lx.null_space(matrix)  # pyright: ignore
    with pytest.raises(ValueError, match="AbstractDirectLinearSolver"):
        lx.null_space(lx.MatrixLinearOperator(matrix), lx.GMRES(1e-5, 1e-5))
    # The solver's own checks are made even when it is not needed for the basis.
    with pytest.raises(ValueError, match="square"):
        lx.null_space(lx.MatrixLinearOperator(matrix.T), lx.LU())
    low = lx.MatrixLinearOperator(_low_rank(getkey, 4, 4, 2, jnp.float64))
    with pytest.raises(ValueError, match="assumes the operator is full rank"):
        lx.null_space(lx.TaggedLinearOperator(low, lx.MaxRankTag(2)), lx.LU())


@pytest.mark.parametrize("dtype", _dtypes)
def test_ormqr_transpose_rule(dtype, getkey):
    """`jax.linear_transpose` of `ormqr` wants `Qᵀ` (not `Qᴴ`), in every mode."""
    h, taus = jnp.linalg.qr(jr.normal(getkey(), (5, 3), dtype), mode="raw")
    a = h.mT
    q = ormqr(a, taus, jnp.eye(5, dtype=dtype), left=True, transpose=False)
    for left in (True, False):
        for transpose in (False, True):
            shape = (5, 2) if left else (2, 5)
            c = jr.normal(getkey(), shape, dtype)
            ct = jr.normal(getkey(), shape, dtype)
            fn = lambda c: ormqr(a, taus, c, left=left, transpose=transpose)
            (out,) = jax.linear_transpose(fn, c)(ct)
            op_q = q.conj().T if transpose else q
            expected = op_q.T @ ct if left else ct @ op_q.T
            np.testing.assert_allclose(out, expected, atol=1e-12)


@pytest.mark.parametrize("space", _spaces)
def test_qr_batched(space, getkey):
    """Batching the vectors a QR basis is applied to does not copy the factorisation."""
    operator = lx.MatrixLinearOperator(jr.normal(getkey(), (3, 8)))
    basis = _basis_fns[space](operator, solver=lx.QR())
    size = basis.in_size()
    for op, in_size in ((basis, size), (basis.T, 8), (basis.H, 8)):
        vectors = jr.normal(getkey(), (7, 2, in_size))
        mvs = jax.vmap(jax.vmap(op.mv))
        # Not the jaxpr, in which the basis is a single opaque primitive.
        lowered = jax.jit(mvs).lower(vectors).as_text()
        assert "tensor<8x3xf64>" in lowered
        assert re.search(r"tensor<(\d+x)+8x3xf64>", lowered) is None
        matrix = op.as_matrix()
        np.testing.assert_allclose(mvs(vectors), vectors @ matrix.T, atol=1e-12)


#
# Derivatives
#


def _ad_cases(getkey, dtype):
    """`(matrix, tags, solver)` where the reference pseudoinverse is differentiable."""
    wide = jr.normal(getkey(), (3, 6), dtype)
    low = _low_rank(getkey, 6, 4, 2, dtype)
    # Not `_low_rank`, whose extra random factor would square its conditioning.
    hpsd = jr.normal(getkey(), (5, 3), dtype)
    hpsd = hpsd @ hpsd.conj().T
    return [
        (wide, (), lx.QR()),
        (low, (), lx.SVD()),
        (low, (lx.RankTag(2),), lx.SVD()),
        (hpsd, (lx.positive_semidefinite_tag,), lx.HEVD()),
    ]


_ad_ids = ["qr-wide", "svd-masked", "svd-exact", "hevd"]


def _functional(space, tags, solver, u, v):
    """A gauge-invariant real functional of `A` using both `Z` and `Zᴴ`."""

    def fn(matrix):
        operator = lx.MatrixLinearOperator(matrix, tags)
        basis = _basis_fns[space](operator, solver)
        coeffs = basis.H.mv(v)
        projected = basis.mv(coeffs)
        return jnp.sum(jnp.abs(coeffs) ** 2) + jnp.real(jnp.vdot(u, projected))

    return fn


def _reference_functional(space, u, v):
    def fn(matrix):
        projected = _projector(matrix, space) @ v
        return jnp.real(jnp.vdot(v, projected)) + jnp.real(jnp.vdot(u, projected))

    return fn


def _within_family(tags, fn):
    """Restrict `fn` to Hermitian matrices, if `tags` says the operator is one. A
    tangent operator carries the tags of its primal, so derivatives are only defined
    within the tagged family."""
    if lx.positive_semidefinite_tag in tags or lx.hermitian_tag in tags:
        return lambda x: fn((x + x.conj().T) / 2)
    return fn


@pytest.mark.parametrize("case", range(len(_ad_ids)), ids=_ad_ids)
@pytest.mark.parametrize("space", _spaces)
@pytest.mark.parametrize("dtype", _dtypes)
def test_jvp_and_grad(case, space, dtype, getkey):
    matrix, tags, solver = _ad_cases(getkey, dtype)[case]
    n = matrix.shape[1]
    u, v = jr.normal(getkey(), (n,), dtype), jr.normal(getkey(), (n,), dtype)
    fn = _within_family(tags, _functional(space, tags, solver, u, v))
    ref = _within_family(tags, _reference_functional(space, u, v))
    np.testing.assert_allclose(fn(matrix), ref(matrix), rtol=1e-8)
    tangent = jr.normal(getkey(), matrix.shape, dtype)
    _, t_out = jax.jvp(fn, (matrix,), (tangent,))
    _, t_ref = jax.jvp(ref, (matrix,), (tangent,))
    np.testing.assert_allclose(t_out, t_ref, rtol=1e-7, atol=1e-10)
    grad = jax.grad(fn)(matrix)
    grad_ref = jax.grad(ref)(matrix)
    np.testing.assert_allclose(grad, grad_ref, rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("space", _spaces)
def test_finite_differences(space, getkey):
    matrix = jr.normal(getkey(), (3, 6))
    u, v = jr.normal(getkey(), (6,)), jr.normal(getkey(), (6,))
    fn = _functional(space, (), lx.QR(), u, v)
    tangent = jr.normal(getkey(), matrix.shape)
    _, t_out = jax.jvp(fn, (matrix,), (tangent,))
    _, t_fd = finite_difference_jvp(fn, (matrix,), (tangent,))
    np.testing.assert_allclose(t_out, t_fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", _dtypes)
def test_gauge(dtype, getkey):
    """The tangent of the basis itself is the horizontal lift, `ZᴴŻ = 0`, and solves
    the linearised defining equation."""
    matrix = jr.normal(getkey(), (3, 6), dtype)
    tangent = jr.normal(getkey(), (3, 6), dtype)
    for space, k in (("null", 3), ("row", 3)):
        c = jr.normal(getkey(), (k,), dtype)
        synth = lambda m: _basis_fns[space](lx.MatrixLinearOperator(m), lx.QR()).mv(c)
        zc, t_zc = jax.jvp(synth, (matrix,), (tangent,))
        z = lx.null_space(lx.MatrixLinearOperator(matrix), lx.QR()).as_matrix()
        basis = _basis_fns[space](lx.MatrixLinearOperator(matrix), lx.QR())
        np.testing.assert_allclose(basis.H.mv(t_zc), 0, atol=1e-10)
        if space == "null":
            # d(AZ) = 0
            np.testing.assert_allclose(
                matrix @ t_zc, -(tangent @ zc), rtol=1e-8, atol=1e-10
            )
        else:
            # The tangent lies in the null space.
            np.testing.assert_allclose(
                z @ (z.conj().T @ t_zc), t_zc, rtol=1e-8, atol=1e-10
            )


@pytest.mark.parametrize("space", _spaces)
def test_higher_order(space, getkey):
    """A rule that calls the impl instead of re-binding passes first-order tests and
    fails these, with `Differentiation rule for 'lineax_ormqr' not implemented`."""
    matrix = jr.normal(getkey(), (3, 6))
    u, v = jr.normal(getkey(), (6,)), jr.normal(getkey(), (6,))
    fn = _functional(space, (), lx.QR(), u, v)
    ref = _reference_functional(space, u, v)
    hessian_ref = jax.hessian(ref)(matrix)
    np.testing.assert_allclose(
        jax.hessian(fn)(matrix), hessian_ref, rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        jax.jit(jax.hessian(fn))(matrix), hessian_ref, rtol=1e-6, atol=1e-8
    )
    w = jr.normal(getkey(), matrix.shape)
    grad_of_grad = jax.grad(lambda m: jnp.sum(jax.grad(fn)(m) * w))(matrix)
    grad_of_grad_ref = jax.grad(lambda m: jnp.sum(jax.grad(ref)(m) * w))(matrix)
    np.testing.assert_allclose(grad_of_grad, grad_of_grad_ref, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("case", range(1, len(_ad_ids)), ids=_ad_ids[1:])
@pytest.mark.parametrize("space", _spaces)
def test_higher_order_rank_deficient(case, space, getkey):
    """At a rank-deficient point the second derivative is only defined along
    directions that keep the rank (off them, the subspaces jump), so differentiate
    along a curve of fixed rank."""
    matrix, tags, solver = _ad_cases(getkey, jnp.float64)[case]
    n = matrix.shape[1]
    u, v = jr.normal(getkey(), (n,)), jr.normal(getkey(), (n,))
    fn = _functional(space, tags, solver, u, v)
    ref = _reference_functional(space, u, v)
    # Perturb the factors of the (compact) SVD, which keeps the rank.
    rank = 3 if lx.positive_semidefinite_tag in tags else 2
    left, s, right = jnp.linalg.svd(matrix)
    left, s, right = left[:, :rank], s[:rank], right[:rank]
    t_left = jr.normal(getkey(), left.shape)
    hermitian = lx.positive_semidefinite_tag in tags
    t_right = t_left.T if hermitian else jr.normal(getkey(), right.shape)

    def curve(t):
        return (left + t * t_left) @ jnp.diag(s) @ (right + t * t_right)

    def second(f):
        return jax.jvp(jax.grad(lambda t: f(curve(t))), (0.0,), (1.0,))[1]

    expected = second(ref)
    np.testing.assert_allclose(second(fn), expected, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(jax.jit(lambda: second(fn))(), expected, rtol=1e-6)
    eps = 1e-4
    fd = (ref(curve(eps)) - 2 * ref(curve(0.0)) + ref(curve(-eps))) / eps**2
    np.testing.assert_allclose(second(fn), fd, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("space", _spaces)
def test_vmap(space, getkey):
    matrices = jr.normal(getkey(), (4, 3, 6))
    u, v = jr.normal(getkey(), (6,)), jr.normal(getkey(), (6,))
    fn = _functional(space, (), lx.QR(), u, v)
    ref = _reference_functional(space, u, v)
    np.testing.assert_allclose(
        jax.vmap(jax.grad(fn))(matrices),
        jax.vmap(jax.grad(ref))(matrices),
        rtol=1e-7,
        atol=1e-10,
    )
    c = jr.normal(getkey(), (5, 3))
    basis = _basis_fns[space](lx.MatrixLinearOperator(matrices[0]), lx.QR())
    np.testing.assert_allclose(
        jax.vmap(basis.mv)(c), c @ basis.as_matrix().T, atol=1e-12
    )


@pytest.mark.parametrize("space", _spaces)
@pytest.mark.parametrize("dtype", _dtypes)
def test_circulant_repeated_singular_values(space, dtype, getkey):
    """A real circulant's eigenvalues come in conjugate pairs, so its singular values
    repeat. Differentiating through an SVD would divide by their zero gaps; the gauge
    here never forms that term. Checked through both the FFT-based and the dense SVD
    solvers."""
    column = _zero_circulant_modes(jr.normal(getkey(), (8,), dtype))
    matrix = lx.CirculantLinearOperator(column).as_matrix()
    u, v = jr.normal(getkey(), (8,), dtype), jr.normal(getkey(), (8,), dtype)
    ref = _reference_functional(space, u, v)
    t_column = jr.normal(getkey(), (8,), dtype)
    t_matrix = lx.CirculantLinearOperator(t_column).as_matrix()
    _, t_ref = jax.jvp(ref, (matrix,), (t_matrix,))

    circulant = _functional(space, (), lx.SVD(), u, v)
    _, t_svd = jax.jvp(circulant, (matrix,), (t_matrix,))
    assert jnp.isfinite(t_svd)
    np.testing.assert_allclose(t_svd, t_ref, rtol=1e-7, atol=1e-10)

    def fft_fn(column):
        basis = _basis_fns[space](lx.CirculantLinearOperator(column), lx.Circulant())
        coeffs = basis.H.mv(v)
        projected = basis.mv(coeffs)
        return jnp.sum(jnp.abs(coeffs) ** 2) + jnp.real(jnp.vdot(u, projected))

    _, t_fft = jax.jvp(fft_fn, (column,), (t_column,))
    assert jnp.isfinite(t_fft)
    np.testing.assert_allclose(t_fft, t_ref, rtol=1e-7, atol=1e-10)
