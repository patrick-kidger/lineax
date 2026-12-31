"""Operators with no rows or no columns, e.g. the reduced system `Z^H A Z` when the
null space basis `Z` has no columns."""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import pytest

from .helpers import solvers_tags_pseudoinverse


_dtypes = (jnp.float32, jnp.complex128)
_solvers_tags = [(solver, tags) for solver, tags, _ in solvers_tags_pseudoinverse]
_direct = [
    (solver, tags)
    for solver, tags in _solvers_tags
    if isinstance(solver, lx.AbstractDirectLinearSolver | lx.Normal)
    and not (
        isinstance(solver, lx.Normal)
        and not isinstance(solver.inner_solver, lx.AbstractDirectLinearSolver)
    )
]


def _check(value, dtype):
    assert value.shape == (0,)
    assert value.dtype == dtype


@pytest.mark.parametrize("dtype", _dtypes)
@pytest.mark.parametrize("solver, tags", _solvers_tags)
def test_solve(solver, tags, dtype):
    matrix = jnp.zeros((0, 0), dtype)
    vector = jnp.zeros((0,), dtype)

    def solve(matrix, vector):
        operator = lx.MatrixLinearOperator(matrix, tags)
        return lx.linear_solve(operator, vector, solver)

    solution = solve(matrix, vector)
    _check(solution.value, dtype)
    assert solution.result == lx.RESULTS.successful

    fn = lambda m, v: solve(m, v).value
    _, tangent = eqx.filter_jvp(fn, (matrix, vector), (matrix, vector))
    _check(tangent, dtype)
    _, vjp = jax.vjp(fn, matrix, vector)
    assert [x.shape for x in vjp(vector)] == [(0, 0), (0,)]
    assert jax.vmap(fn)(matrix[None], vector[None]).shape == (1, 0)

    operator = lx.MatrixLinearOperator(matrix, tags)
    _check(lx.invert(operator, solver).mv(vector), dtype)
    # A `state` built by the user works too.
    state = solver.init(operator, {})
    _check(lx.linear_solve(operator, vector, solver, state=state).value, dtype)


@pytest.mark.parametrize("dtype", _dtypes)
@pytest.mark.parametrize("solver, tags", _direct)
def test_slogdet(solver, tags, dtype):
    matrix = jnp.zeros((0, 0), dtype)
    fn = lambda m: lx.slogdet(lx.MatrixLinearOperator(m, tags), solver)
    sign, logabsdet = fn(matrix)
    # The empty product.
    assert sign == 1 and sign.dtype == dtype
    assert logabsdet == 0 and logabsdet.dtype == jnp.finfo(dtype).dtype
    assert jax.grad(lambda m: fn(m)[1])(matrix).shape == (0, 0)


@pytest.mark.parametrize("dtype", _dtypes)
@pytest.mark.parametrize("solver, tags", _solvers_tags)
def test_inv_quad(solver, tags, dtype):
    operator = lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(jnp.zeros((0, 0), dtype), tags), lx.hermitian_tag
    )
    out = lx.inv_quad(operator, jnp.zeros((0,), dtype), solver)
    assert out == 0 and out.dtype == jnp.finfo(dtype).dtype
    out = lx.inv_quad(operator, jnp.zeros((0, 2), dtype), solver)
    assert out.shape == (2, 2) and jnp.all(out == 0)


@pytest.mark.parametrize("dtype", _dtypes)
def test_structured_operators(dtype):
    vector = jnp.zeros((0,), dtype)
    structure = jax.ShapeDtypeStruct((0,), dtype)
    for operator, solver in [
        (lx.DiagonalLinearOperator(vector), lx.Diagonal()),
        (lx.DiagonalLinearOperator(vector), lx.Tridiagonal()),
        (lx.IdentityLinearOperator(structure), lx.Tridiagonal()),
        (lx.TridiagonalLinearOperator(vector, vector, vector), lx.Tridiagonal()),
        (lx.CirculantLinearOperator(vector), lx.Circulant()),
        (lx.FunctionLinearOperator(lambda x: x, structure), lx.LU()),
    ]:
        for diagonal in lx.tridiagonal(operator):
            _check(diagonal, dtype)
        for s in (solver, lx.AutoLinearSolver(well_posed=None)):
            _check(lx.linear_solve(operator, vector, s).value, dtype)


@pytest.mark.parametrize("shape", ((3, 0), (0, 3)))
def test_rectangular(shape):
    operator = lx.MatrixLinearOperator(jnp.zeros(shape))
    vector = jnp.ones(shape[0])
    for solver in (lx.QR(), lx.SVD(), lx.AutoLinearSolver(well_posed=None)):
        value = lx.linear_solve(operator, vector, solver).value
        assert value.shape == (shape[1],) and jnp.all(value == 0)
    # Solvers still make their own static checks.
    for solver in (lx.LU(), lx.Circulant(), lx.AutoLinearSolver(well_posed=True)):
        with pytest.raises(ValueError):
            lx.linear_solve(operator, vector, solver)


def test_solver_checks_tags():
    operator = lx.MatrixLinearOperator(jnp.zeros((0, 0)))
    for solver in (lx.Cholesky(), lx.Tridiagonal(), lx.Circulant()):
        with pytest.raises(ValueError):
            lx.linear_solve(operator, jnp.zeros(0), solver)
