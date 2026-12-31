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
import jax.random as jr
import lineax as lx
import pytest

from .helpers import (
    construct_singular_matrix,
    finite_difference_jvp,
    ops,
    params,
    solvers_tags_pseudoinverse,
    tol,
    tree_allclose,
)


@pytest.mark.parametrize("make_operator,solver,tags", params(only_pseudo=True))
@pytest.mark.parametrize("ops", ops)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_small_singular(make_operator, solver, tags, ops, getkey, dtype):
    if jax.config.jax_enable_x64:  # pyright: ignore
        tol = 1e-10
    else:
        tol = 1e-4
    (matrix,) = construct_singular_matrix(getkey, solver, tags, dtype=dtype)
    operator = make_operator(getkey, matrix, tags)
    operator, matrix = ops(operator, matrix)
    assert tree_allclose(operator.as_matrix(), matrix, rtol=tol, atol=tol)
    out_size, in_size = matrix.shape
    true_x = jr.normal(getkey(), (in_size,), dtype=dtype)
    b = matrix @ true_x
    x = lx.linear_solve(operator, b, solver=solver, throw=False).value
    jax_x, *_ = jnp.linalg.lstsq(matrix, b)  # pyright: ignore
    assert tree_allclose(x, jax_x, atol=tol, rtol=tol)


# `construct_singular_matrix` builds singular circulants by zeroing the smallest FFT
# mode, so the parametrised singular tests above cover `Circulant` too. This test
# predates that and is kept for its explicit check of the pseudoinverse JVP, with a
# hand-picked (rather than smallest) zeroed eigenvalue.
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_circulant_singular_jvp(getkey, dtype):
    size = 6
    column = jr.normal(getkey(), (size,), dtype=dtype)
    # Zero eigenvalue 2, so that the operator is singular but still circulant.
    if jnp.iscomplexobj(column):
        eigenvalues = jnp.fft.fft(column).at[2].set(0)
        column = jnp.fft.ifft(eigenvalues)
    else:
        # `rfft`/`irfft` keep the spectrum conjugate-symmetric, so the column stays
        # real.
        eigenvalues = jnp.fft.rfft(column).at[2].set(0)
        column = jnp.fft.irfft(eigenvalues, n=size)

    def circulant(column, vector):
        operator = lx.CirculantLinearOperator(column)
        return lx.linear_solve(operator, vector, solver=lx.Circulant()).value

    def dense(column, vector):
        # The pseudoinverse solution, via a solver with no circulant structure to
        # exploit (and, in particular, no gram partner of its own to shortcut the JVP).
        matrix = lx.CirculantLinearOperator(column).as_matrix()
        return lx.linear_solve(
            lx.MatrixLinearOperator(matrix), vector, solver=lx.SVD()
        ).value

    vector = jr.normal(getkey(), (size,), dtype=dtype)
    t_column = jr.normal(getkey(), (size,), dtype=dtype)
    t_vector = jr.normal(getkey(), (size,), dtype=dtype)

    x, t_x = eqx.filter_jvp(circulant, (column, vector), (t_column, t_vector))
    true_x, true_t_x = eqx.filter_jvp(dense, (column, vector), (t_column, t_vector))
    assert tree_allclose(x, true_x, atol=tol, rtol=tol)
    # `Circulant.assume_full_rank()` is `False`, so the JVP includes the pseudoinverse
    # terms.
    assert tree_allclose(t_x, true_t_x, atol=tol, rtol=tol)

    # `AutoLinearSolver(well_posed=False)` dispatches to the same pseudo-solve.
    operator = lx.CirculantLinearOperator(column)
    auto = lx.AutoLinearSolver(well_posed=False)
    assert tree_allclose(lx.linear_solve(operator, vector, auto).value, x)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_circulant_singular_well_posed_raises(getkey, dtype):
    # `well_posed=True` promises nonsingularity, so a zero eigenvalue is not filtered
    # and the solve is reported as failing rather than silently returning a
    # pseudoinverse solution. Failure detection is division-based, so it fires on
    # *exactly* zero eigenvalues -- which is what the common user-constructed
    # singular circulants have: any column summing to zero (difference and Laplacian
    # kernels) cancels exactly in the zero-frequency bin.
    operator = lx.CirculantLinearOperator(
        jnp.array([1.0, -1.0, 2.0, -2.0, 3.0, -3.0], dtype=dtype)
    )
    vector = jr.normal(getkey(), (6,), dtype=dtype)
    for solver in (lx.Circulant(well_posed=True), lx.AutoLinearSolver(well_posed=True)):
        sol = lx.linear_solve(operator, vector, solver, throw=False)
        assert sol.result != lx.RESULTS.successful
        with pytest.raises(Exception):
            lx.linear_solve(operator, vector, solver)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_bicgstab_breakdown(getkey, dtype):
    if jax.config.jax_enable_x64:  # pyright: ignore
        tol = 1e-10
    else:
        tol = 1e-4
    solver = lx.GMRES(atol=tol, rtol=tol, restart=2)

    matrix = jr.normal(jr.PRNGKey(0), (100, 100), dtype=dtype)
    true_x = jr.normal(jr.PRNGKey(0), (100,), dtype=dtype)
    b = matrix @ true_x
    operator = lx.MatrixLinearOperator(matrix)

    # result != 0 implies lineax reported failure
    lx_soln = lx.linear_solve(operator, b, solver, throw=False)

    assert jnp.all(lx_soln.result != lx.RESULTS.successful)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_gmres_stagnation_or_breakdown(getkey, dtype):
    if jax.config.jax_enable_x64:  # pyright: ignore
        tol = 1e-10
    else:
        tol = 1e-4
    solver = lx.GMRES(atol=tol, rtol=tol, restart=2)

    matrix = jnp.array(
        [
            [0.15892892, 0.05884365, -0.60427412, 0.1891916],
            [-1.5484863, 0.93608822, 1.94888868, 1.37069667],
            [0.62687318, -0.13996738, -0.6824359, 0.30975754],
            [-0.67428635, 1.52372255, -0.88277754, 0.69633816],
        ],
        dtype=dtype,
    )
    true_x = jnp.array([0.51383273, 1.72983427, -0.43251078, -1.11764668], dtype=dtype)
    b = matrix @ true_x
    operator = lx.MatrixLinearOperator(matrix)

    # result != 0 implies lineax reported failure
    lx_soln = lx.linear_solve(operator, b, solver, throw=False)

    assert jnp.all(lx_soln.result != lx.RESULTS.successful)


@pytest.mark.parametrize(
    "solver",
    (
        lx.AutoLinearSolver(well_posed=None),
        lx.QR(),
        lx.SVD(),
        lx.RandomisedSVD(),
        lx.LSMR(atol=tol, rtol=tol),
        lx.Normal(lx.Cholesky()),
        lx.Normal(lx.SVD()),
    ),
)
def test_nonsquare_pytree_operator1(solver):
    x = [[1, 5.0, jnp.array(-1.0)], [jnp.array(-2), jnp.array(-2.0), 3.0]]
    y = [3.0, 4]
    struct = jax.eval_shape(lambda: y)
    operator = lx.PyTreeLinearOperator(x, struct)
    out = lx.linear_solve(operator, y, solver=solver).value
    matrix = jnp.array([[1.0, 5.0, -1.0], [-2.0, -2.0, 3.0]])
    true_out, _, _, _ = jnp.linalg.lstsq(matrix, jnp.array(y))  # pyright: ignore
    true_out = [true_out[0], true_out[1], true_out[2]]
    assert tree_allclose(out, true_out)


@pytest.mark.parametrize(
    "solver",
    (
        lx.AutoLinearSolver(well_posed=None),
        lx.QR(),
        lx.SVD(),
        lx.RandomisedSVD(),
        lx.LSMR(atol=tol, rtol=tol),
        lx.Normal(lx.Cholesky()),
        lx.Normal(lx.SVD()),
    ),
)
def test_nonsquare_pytree_operator2(solver):
    x = [[1, jnp.array(-2)], [5.0, jnp.array(-2.0)], [jnp.array(-1.0), 3.0]]
    y = [3.0, 4, 5.0]
    struct = jax.eval_shape(lambda: y)
    operator = lx.PyTreeLinearOperator(x, struct)
    out = lx.linear_solve(operator, y, solver=solver).value
    matrix = jnp.array([[1.0, -2.0], [5.0, -2.0], [-1.0, 3.0]])
    true_out, _, _, _ = jnp.linalg.lstsq(matrix, jnp.array(y))  # pyright: ignore
    true_out = [true_out[0], true_out[1]]
    assert tree_allclose(out, true_out)


@pytest.mark.parametrize(
    "solver",
    (
        lx.AutoLinearSolver(well_posed=None),
        lx.QR(),
        lx.SVD(),
        lx.RandomisedSVD(),
        lx.Normal(lx.Cholesky()),
        lx.Normal(lx.SVD()),
    ),
)
@pytest.mark.parametrize("full_rank", (True, False))
@pytest.mark.parametrize("jvp", (False, True))
@pytest.mark.parametrize("wide", (False, True))
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_nonsquare_mat_vec(solver, full_rank, jvp, wide, dtype, getkey):
    if wide:
        out_size = 3
        in_size = 6
    else:
        out_size = 6
        in_size = 3
    matrix = jr.normal(getkey(), (out_size, in_size), dtype=dtype)
    if not full_rank:
        if solver.assume_full_rank():
            # There is nothing to test.
            return
        # nontrivial rank 2 sparsity pattern
        matrix = matrix.at[1:, 1:].set(0)
    vector = jr.normal(getkey(), (out_size,), dtype=dtype)
    lx_solve = lambda mat, vec: (
        lx.linear_solve(lx.MatrixLinearOperator(mat), vec, solver).value
    )
    jnp_solve = lambda mat, vec: jnp.linalg.lstsq(mat, vec)[0]  # pyright: ignore
    if jvp:
        lx_solve = eqx.filter_jit(ft.partial(eqx.filter_jvp, lx_solve))
        jnp_solve = eqx.filter_jit(ft.partial(finite_difference_jvp, jnp_solve))
        t_matrix = jr.normal(getkey(), (out_size, in_size), dtype=dtype)
        if not full_rank:
            # t_matrix must be chosen tangent to the manifold of rank 2
            # matrices at matrix. A simple way to achieve this is to make the
            # same restriction as we did to matrix
            t_matrix = t_matrix.at[1:, 1:].set(0)
        t_vector = jr.normal(getkey(), (out_size,), dtype=dtype)
        args = ((matrix, vector), (t_matrix, t_vector))
    else:
        args = (matrix, vector)
    x = lx_solve(*args)  # pyright: ignore
    true_x = jnp_solve(*args)
    assert tree_allclose(x, true_x, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "solver",
    (
        lx.AutoLinearSolver(well_posed=None),
        lx.QR(),
        lx.SVD(),
        lx.RandomisedSVD(),
        lx.Normal(lx.Cholesky()),
        lx.Normal(lx.SVD()),
    ),
)
@pytest.mark.parametrize("full_rank", (True, False))
@pytest.mark.parametrize("jvp", (False, True))
@pytest.mark.parametrize("wide", (False, True))
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_nonsquare_vec(solver, full_rank, jvp, wide, dtype, getkey):
    if wide:
        out_size = 3
        in_size = 6
    else:
        out_size = 6
        in_size = 3
    matrix = jr.normal(getkey(), (out_size, in_size), dtype=dtype)
    if not full_rank:
        if solver.assume_full_rank():
            # There is nothing to test.
            return
        # nontrivial rank 2 sparsity pattern
        matrix = matrix.at[1:, 1:].set(0)
    vector = jr.normal(getkey(), (out_size,), dtype=dtype)
    lx_solve = lambda vec: (
        lx.linear_solve(lx.MatrixLinearOperator(matrix), vec, solver).value
    )
    jnp_solve = lambda vec: jnp.linalg.lstsq(matrix, vec)[0]  # pyright: ignore
    if jvp:
        lx_solve = eqx.filter_jit(ft.partial(eqx.filter_jvp, lx_solve))
        jnp_solve = eqx.filter_jit(ft.partial(finite_difference_jvp, jnp_solve))
        t_vector = jr.normal(getkey(), (out_size,), dtype=dtype)
        args = ((vector,), (t_vector,))
    else:
        args = (vector,)
    x = lx_solve(*args)  # pyright: ignore
    true_x = jnp_solve(*args)
    assert tree_allclose(x, true_x, atol=1e-4, rtol=1e-4)


def test_circulant_singular_rcond_size():
    # `rfft` returns `size // 2 + 1` eigenvalues, but `rcond` resolves from the size of
    # the matrix. Real dtypes only, as `fft` returns all `size` of them.
    size = 8
    # The zero and Nyquist bins must be real for `irfft` to round-trip.
    tail = jnp.array(
        [1.0 + 2.0j, -0.5 + 0.3j, 0.7 - 1.1j, 2.0 + 0.0j], dtype=jnp.complex128
    )
    eps = jnp.finfo(jnp.float64).eps
    max_abs = jnp.max(jnp.abs(tail))
    # Midway between the two thresholds, so only the correct one filters it.
    tiny = 13 * eps * max_abs
    eigenvalues = jnp.concatenate([tiny.astype(jnp.complex128)[None], tail])

    column = jnp.fft.irfft(eigenvalues, n=size)
    assert tree_allclose(jnp.fft.rfft(column), eigenvalues)
    # Bracket the round-tripped eigenvalue rather than the ideal `tiny`: `irfft`/`rfft`
    # perturbs it by ~`eps * max_abs`, and the `tree_allclose` above is far too loose to
    # notice at this magnitude. These are the two candidate thresholds, so the assert
    # pins the test's discriminating power rather than assuming it.
    realised = jnp.abs(jnp.fft.rfft(column))
    max_realised = jnp.max(realised)
    assert 2 * eps * realised.size * max_realised < realised[0]
    assert realised[0] < 2 * eps * size * max_realised
    operator = lx.CirculantLinearOperator(column)
    # A nonzero mean gives a component along the near-null zero-frequency eigenvector.
    vec = jnp.linspace(0.5, 2.0, size, dtype=jnp.float64)

    # Filtering `tiny` matches zeroing it, and for a zero the pseudoinverse is exact.
    zeroed = jnp.concatenate([jnp.zeros((1,), jnp.complex128), tail])
    matrix = lx.CirculantLinearOperator(jnp.fft.irfft(zeroed, n=size)).as_matrix()
    expected = jnp.linalg.pinv(matrix) @ vec

    solution = lx.linear_solve(operator, vec, lx.Circulant(well_posed=False)).value
    assert tree_allclose(solution, expected)
    # Keeping `tiny` would blow the solution up by fourteen orders of magnitude.
    assert jnp.max(jnp.abs(solution)) < 1e3


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_circulant_auto_dispatch(dtype):
    column = jnp.array([1.0, -1.0, 2.0, -2.0], dtype=dtype)
    operator = lx.CirculantLinearOperator(column)
    for well_posed in (True, False, None):
        solver = lx.AutoLinearSolver(well_posed=well_posed).select_solver(operator)
        assert isinstance(solver, lx.Circulant), (well_posed, solver)
        assert solver.well_posed is (well_posed is not False)


# No test for iterative solvers on singular operators: Krylov methods have no rank
# detection and no defined behaviour on rank-deficient systems, so there is nothing to
# assert (their failure reporting is covered by test_bicgstab_breakdown and
# test_gmres_stagnation_or_breakdown above).


# Iterative solvers that return the pseudoinverse solution: the ones that could
# accept a preconditioner on a rank-deficient problem.
_iterative_pseudosolvers = [
    solver
    for solver, _, pseudo in solvers_tags_pseudoinverse
    if pseudo
    and not isinstance(
        solver.inner_solver if isinstance(solver, lx.Normal) else solver,
        lx.AbstractDirectLinearSolver | lx.AutoLinearSolver,
    )
]


@pytest.mark.parametrize("solver", _iterative_pseudosolvers)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_preconditioner_keeps_pseudoinverse_solution(solver, dtype, getkey):
    """A preconditioner may only change how fast a solver converges, not which
    solution it returns (see `AbstractLinearSolver.compute`). On a rank-deficient,
    inconsistent system a preconditioned solve must still return `A^+ b`, and not
    e.g. a solution of minimum preconditioner-weighted norm. `linear_solve` stops
    gradients through the preconditioner on that basis."""
    n, rank = 5, 3
    left = jr.normal(getkey(), (n, rank), dtype=dtype)
    right = jr.normal(getkey(), (rank, n), dtype=dtype)
    operator = lx.MatrixLinearOperator(left @ right)
    vector = jr.normal(getkey(), (n,), dtype=dtype)
    # Positive definite and far from a multiple of the identity.
    root = jr.normal(getkey(), (n, n), dtype=dtype)
    preconditioner = lx.MatrixLinearOperator(
        root @ root.conj().T + jnp.eye(n, dtype=dtype), lx.positive_semidefinite_tag
    )

    solution = lx.linear_solve(
        operator, vector, solver, options={"preconditioner": preconditioner}
    ).value
    expected = jnp.linalg.pinv(operator.matrix) @ vector
    assert tree_allclose(solution, expected, atol=tol, rtol=tol)


_small = 1e-3
# Eigenvalues `(2, small, small)`, which are real as `column` is real and symmetric.
_circulant_column = jnp.fft.ifft(jnp.array([2.0, _small, _small])).real
_dynamic_rcond_cases = (
    (
        lx.SVD,
        lambda p: lx.MatrixLinearOperator(p * jnp.diag(jnp.array([2.0, 1.0, _small]))),
    ),
    (
        lx.HEVD,
        lambda p: lx.MatrixLinearOperator(
            p * jnp.diag(jnp.array([2.0, -1.0, _small])), lx.hermitian_tag
        ),
    ),
    (
        ft.partial(lx.Diagonal, well_posed=False),
        lambda p: lx.DiagonalLinearOperator(p * jnp.array([2.0, -1.0, _small])),
    ),
    (
        ft.partial(lx.Circulant, well_posed=False),
        lambda p: lx.CirculantLinearOperator(p * _circulant_column),
    ),
)


@pytest.mark.parametrize("solver_cls,make_operator", _dynamic_rcond_cases)
def test_dynamic_rcond(solver_cls, make_operator):
    # `rcond` may be an array as well as a Python float, including a tracer: here it is
    # batched over by `vmap`, under a gradient (and so the solve's JVP and transpose).
    vector = jnp.array([1.0, 2.0, 3.0])

    def solve(rcond, p):
        solver = solver_cls(rcond=rcond)
        solution = lx.linear_solve(make_operator(p), vector, solver).value
        # Not `.sum()`: that only sees the circulant's constant eigenvector.
        return jnp.dot(jnp.array([1.0, -2.0, 0.5]), solution)

    # One cutoff keeps the small eigenvalue/singular value and one drops it, so that
    # the test notices if the traced `rcond` is ignored.
    rconds = (1e-6, 1e-2)
    p = jnp.array(1.5)
    static = [(solve(r, p), jax.grad(solve, argnums=1)(r, p)) for r in rconds]
    assert not tree_allclose(static[0], static[1])
    batched = eqx.filter_jit(
        jax.vmap(jax.value_and_grad(solve, argnums=1), in_axes=(0, None))
    )(jnp.array(rconds), p)
    for i, expected in enumerate(static):
        assert tree_allclose((batched[0][i], batched[1][i]), expected)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize(
    "make_operator, vector",
    (
        (lx.DiagonalLinearOperator, [2.0, 0.0, 4.0]),
        # The eigenvalues of a circulant operator are the FFT of its first column, so
        # one of these is zero.
        (lx.CirculantLinearOperator, [1.0, -1.0, 0.0]),
    ),
)
def test_auto_rank_deficient_structured(make_operator, vector, dtype):
    """`well_posed=None` differs from `well_posed=True` only in allowing non-square
    operators: neither handles rank deficiency, even if doing so would be cheap."""
    operator = make_operator(jnp.array(vector, dtype))
    b = jnp.array([1.0, 2.0, 3.0], dtype)
    for well_posed in (True, None):
        solver = lx.AutoLinearSolver(well_posed=well_posed)
        assert solver.select_solver(operator).assume_full_rank()
        solution = lx.linear_solve(operator, b, solver, throw=False)
        assert solution.result != lx.RESULTS.successful
        assert lx.slogdet(operator, solver)[1] == -jnp.inf
    solution = lx.linear_solve(operator, b, lx.AutoLinearSolver(well_posed=False))
    true_solution = jnp.linalg.pinv(operator.as_matrix()) @ b
    assert tree_allclose(solution.value, true_solution)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize(
    "tag",
    (None, lx.MinRankTag(2), lx.MaxRankTag(3), lx.RankTag(3), lx.full_rank_tag),
)
@pytest.mark.parametrize("solver", (lx.Diagonal(), lx.Circulant(), lx.SVD(), lx.HEVD()))
def test_nan_operator(solver, tag, dtype):
    """A `nan` should propagate, rather than being masked out as if it were a small
    singular value, or being reported as an incorrect rank tag."""
    vector = jnp.array([3.0, 2.0, jnp.nan, 1.0], dtype)
    if isinstance(solver, lx.Diagonal):
        operator = lx.DiagonalLinearOperator(vector)
    elif isinstance(solver, lx.Circulant):
        operator = lx.CirculantLinearOperator(vector)
    else:
        operator = lx.MatrixLinearOperator(jnp.diag(vector), lx.hermitian_tag)
    if tag is not None:
        operator = lx.TaggedLinearOperator(operator, tag)
    b = jnp.ones(4, dtype)
    solution = lx.linear_solve(operator, b, solver, throw=False)
    assert solution.result != lx.RESULTS.successful
    assert jnp.isnan(solution.value[2])
    _, logabsdet = lx.slogdet(operator, solver)
    assert jnp.isnan(logabsdet)
