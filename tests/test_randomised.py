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

"""Tests for the randomised solvers on operators that are larger than their sketch.

The suites that are parametrised by the solvers in `helpers.py` also run these solvers,
but only on tiny operators that the sketch covers completely.
"""

import equinox as eqx
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lineax as lx
import lineax.internal as lxi
import pytest
from equinox.internal import ω

from .helpers import solve_tol, tree_allclose


def _make_matrix(getkey, m=20, n=20, dtype=jnp.float64):
    # Rank 3, with singular values 3, 2 and 1. If square then this is also Hermitian,
    # with eigenvalues 3, -2 and 1.
    u, _ = jnp.linalg.qr(jr.normal(getkey(), (m, 3), dtype=dtype))
    if m == n:
        v = u
    else:
        v, _ = jnp.linalg.qr(jr.normal(getkey(), (n, 3), dtype=dtype))
    return (u * jnp.array([3, -2, 1], dtype=dtype)[None, :]) @ v.conj().T


def _make_operator(matrix, max_rank=3):
    m, n = matrix.shape
    tags = (lx.MaxRankTag(max_rank),)
    if m == n:
        tags += (lx.hermitian_tag,)
    return lx.MatrixLinearOperator(matrix, tags)


@pytest.mark.parametrize(
    "solver, dense_solver, m, n",
    (
        (lx.RandomisedHEVD(), lx.HEVD(), 20, 20),
        (lx.RandomisedSVD(), lx.SVD(), 20, 20),
        (lx.RandomisedSVD(), lx.SVD(), 30, 20),
        (lx.RandomisedSVD(), lx.SVD(), 20, 30),
    ),
)
@pytest.mark.parametrize(
    "dtype", (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128)
)
def test_low_rank(solver, dense_solver, m, n, dtype, getkey):
    operator = _make_operator(_make_matrix(getkey, m, n, dtype))
    # Not in the range of the operator, so that there is only a least-squares solution.
    vector = jr.normal(getkey(), (m,), dtype=dtype)
    solution = lx.linear_solve(operator, vector, solver)
    expected = lx.linear_solve(operator, vector, dense_solver)
    tol = solve_tol(dtype)
    assert tree_allclose(solution.value, expected.value, rtol=tol, atol=tol)
    assert solution.stats["rank"] == expected.stats["rank"] == 3


@pytest.mark.parametrize(
    "oversample, max_rank, sketch_size",
    (
        (10, 3, 13),
        (1, 3, 4),
        (0, 3, 3),
        (100, 3, 20),  # No more than the size of the operator.
        (10, 20, 20),  # Not declared to be low-rank.
    ),
)
def test_oversample(oversample, max_rank, sketch_size, getkey):
    def check_solution(operator, solver, dense_solver):
        vector = jr.normal(getkey(), (operator.out_size(),))
        out = lx.linear_solve(operator, vector, solver).value
        expected = lx.linear_solve(operator, vector, dense_solver).value
        assert tree_allclose(out, expected, rtol=1e-10, atol=1e-10)

    operator = _make_operator(_make_matrix(getkey), max_rank)
    solver = lx.RandomisedHEVD(oversample=oversample)
    (w, v), rank_bound, _ = solver.init(operator, {})
    assert w.shape == (sketch_size,)
    assert v.shape == (20, sketch_size)
    assert rank_bound.value == max_rank
    check_solution(operator, solver, lx.HEVD())

    for m, n in ((30, 20), (20, 30)):
        operator = _make_operator(_make_matrix(getkey, m, n), max_rank)
        solver = lx.RandomisedSVD(oversample=oversample)
        (u, s, vt), rank_bound, _ = solver.init(operator, {})
        assert u.shape == (m, sketch_size)
        assert s.shape == (sketch_size,)
        assert vt.shape == (sketch_size, n)
        assert rank_bound.value == max_rank
        check_solution(operator, solver, lx.SVD())


@pytest.mark.parametrize("solver_cls", (lx.RandomisedHEVD, lx.RandomisedSVD))
def test_declared_rank_too_small(solver_cls, getkey):
    operator = _make_operator(_make_matrix(getkey), max_rank=2)
    vector = jr.normal(getkey(), (20,))
    match = f"{solver_cls.__name__}: .* rank at most 2"
    with pytest.raises(eqx.EquinoxRuntimeError, match=match):
        lx.linear_solve(operator, vector, solver_cls())
    # Without oversampling there is nothing to check.
    lx.linear_solve(operator, vector, solver_cls(oversample=0))


@pytest.mark.parametrize("solver_cls", (lx.RandomisedHEVD, lx.RandomisedSVD))
def test_invalid_oversample(solver_cls):
    with pytest.raises(ValueError, match="must be non-negative"):
        solver_cls(oversample=-1)


def test_tall(getkey):
    # The default sketch is larger than the input here, with 30 random vectors. Only 20
    # would be almost linearly dependent for this key, and give an inaccurate solution.
    solver = lx.RandomisedSVD(key=jr.PRNGKey(2310))
    matrix = jr.normal(getkey(), (40, 20), dtype=jnp.float32)
    vector = jr.normal(getkey(), (40,), dtype=jnp.float32)
    operator = lx.MatrixLinearOperator(matrix)
    out = lx.linear_solve(operator, vector, solver).value
    expected = lx.linear_solve(operator, vector, lx.SVD()).value
    assert tree_allclose(out, expected, rtol=1e-5, atol=1e-5)


def test_not_hermitian():
    operator = lx.MatrixLinearOperator(jnp.eye(5))
    with pytest.raises(ValueError, match="Hermitian"):
        lx.linear_solve(operator, jnp.ones(5), lx.RandomisedHEVD())


@pytest.mark.parametrize("solver_cls", (lx.RandomisedHEVD, lx.RandomisedSVD))
@pytest.mark.parametrize("dtype", (jnp.float32, jnp.complex128))
def test_mixed_dtypes(solver_cls, dtype):
    vector = (jnp.ones(5, dtype=jnp.float64), jnp.ones(5, dtype=dtype))
    # With strict promotion (as in these tests) the operator already raises an error.
    with jax.numpy_dtype_promotion("standard"):
        operator = lx.FunctionLinearOperator(
            lambda x: x, jax.eval_shape(lambda: vector), lx.positive_semidefinite_tag
        )
        with pytest.raises(ValueError, match="same dtype"):
            lx.linear_solve(operator, vector, solver_cls())


def test_mixed_dtypes_input_output():
    in_structure = jax.ShapeDtypeStruct((5,), jnp.float32)
    operator = lx.FunctionLinearOperator(lambda x: x.astype(jnp.float64), in_structure)
    with pytest.raises(ValueError, match="same dtype"):
        lx.linear_solve(operator, jnp.ones(5), lx.RandomisedSVD())

    # This operator also raises an error when it is transposed, which is less helpful.
    pytree = (jnp.ones((5, 2), dtype=jnp.float32), jnp.ones((5, 3), dtype=jnp.float64))
    out_structure = jax.ShapeDtypeStruct((5,), jnp.float64)
    operator = lx.PyTreeLinearOperator(pytree, out_structure)
    with pytest.raises(ValueError, match="same dtype"):
        lx.linear_solve(operator, jnp.ones(5), lx.RandomisedSVD())


@pytest.mark.parametrize(
    "solver_cls, expected_sign",
    ((lx.RandomisedHEVD, -1), (lx.RandomisedSVD, jnp.nan)),
)
def test_rcond(solver_cls, expected_sign, getkey):
    # Eigenvalues 6, -4 and 2. This `rcond` treats the last one as zero.
    matrix = 2 * _make_matrix(getkey)
    vector = jr.normal(getkey(), (20,))
    solver = solver_cls(rcond=0.5)
    for max_rank in (2, 3):
        operator = _make_operator(matrix, max_rank)
        solution = lx.linear_solve(operator, vector, solver)
        assert solution.stats["rank"] == 2
        sign, logabsdet = lx.slogdet(operator, solver)
        assert jnp.array_equal(sign, expected_sign, equal_nan=True)
        assert jnp.allclose(logabsdet, jnp.log(6 * 4))

        def solve(matrix):
            operator = _make_operator(matrix, max_rank)
            return lx.linear_solve(operator, vector, solver).value

        # Scaling the operator up scales the solution down. The derivative must not
        # bring the last eigenvalue back.
        _, tangent = jax.jvp(solve, (matrix,), (matrix,))
        assert tree_allclose(tangent, -solution.value, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "solver", (lx.HEVD(), lx.RandomisedHEVD(), lx.SVD(), lx.RandomisedSVD())
)
@pytest.mark.parametrize("max_rank", (1, 2))
def test_default_rcond(solver, max_rank):
    # By default these solvers use the same cutoff. It depends on the size of the
    # operator, and not on the size of the sketch. Here these would give 2e-4 and 3e-6,
    # and the ratio of the eigenvalues is in between.
    eigenvalues = jnp.array([2, 1e-4], dtype=jnp.float32)
    diagonal = jnp.zeros(1000, dtype=jnp.float32).at[:2].set(eigenvalues)
    vector = jnp.ones_like(diagonal)

    def fn(diagonal):
        operator = lx.TaggedLinearOperator(
            lx.DiagonalLinearOperator(diagonal), lx.MaxRankTag(max_rank)
        )
        _, logabsdet = lx.slogdet(operator, solver)
        return logabsdet, lx.linear_solve(operator, vector, solver).value

    (logabsdet, value), (_, tangent) = jax.jvp(fn, (diagonal,), (vector,))
    assert jnp.allclose(logabsdet, jnp.log(2))
    # With the smaller eigenvalue, these would be 1e4 and 1e8 instead of 1/2 and 1/4.
    assert jnp.max(jnp.abs(value)) < 1
    assert jnp.max(jnp.abs(tangent)) < 1


@pytest.mark.parametrize(
    "solver, dense_solver, m, n",
    (
        (lx.RandomisedHEVD(), lx.HEVD(), 20, 20),
        (lx.RandomisedSVD(), lx.SVD(), 30, 20),
        (lx.RandomisedSVD(), lx.SVD(), 20, 30),
    ),
)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_vmap(solver, dense_solver, m, n, dtype, getkey):
    matrix, t_matrix = jnp.stack(
        [_make_matrix(getkey, m, n, dtype) for _ in range(8)]
    ).reshape(2, 4, m, n)
    vector, t_vector = jr.normal(getkey(), (2, 4, m), dtype=dtype)

    def solve_and_derivatives(solver):
        def solve(matrix, vector):
            return lx.linear_solve(_make_operator(matrix), vector, solver).value

        def fn(primals, tangents):
            out, t_out = jax.jvp(solve, primals, tangents)
            _, vjp_fn = jax.vjp(solve, *primals)
            return out, t_out, vjp_fn(out)

        return jax.jit(jax.vmap(fn))((matrix, vector), (t_matrix, t_vector))

    out = solve_and_derivatives(solver)
    expected = solve_and_derivatives(dense_solver)
    assert tree_allclose(out, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "solver_cls, dense_solver",
    ((lx.RandomisedHEVD, lx.HEVD()), (lx.RandomisedSVD, lx.SVD())),
)
@pytest.mark.parametrize("make_key", (jr.PRNGKey, jr.key))
def test_key(solver_cls, dense_solver, make_key, getkey):
    matrix = _make_matrix(getkey)
    vector = jr.normal(getkey(), (20,))

    def loss(matrix, vector, solver):
        solution = lx.linear_solve(_make_operator(matrix), vector, solver)
        return jnp.sum(solution.value**2)

    value_and_grad = jax.value_and_grad(loss, argnums=(0, 1))

    @jax.jit
    @jax.vmap
    def fn(key):
        solver = solver_cls(key=key)
        (*_, v), _, _ = solver.init(_make_operator(matrix), {})
        return v, value_and_grad(matrix, vector, solver)

    v, out = fn(jr.split(make_key(0), 2))
    # Different random vectors, but the same solution and derivatives.
    assert not jnp.allclose(v[0], v[1])
    expected = value_and_grad(matrix, vector, dense_solver)
    for i in range(2):
        out_i = jtu.tree_map(lambda x: x[i], out)
        assert tree_allclose(out_i, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "solver, dense_solver",
    ((lx.RandomisedHEVD(), lx.HEVD()), (lx.RandomisedSVD(), lx.SVD())),
)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_slogdet(solver, dense_solver, dtype, getkey):
    matrix = _make_matrix(getkey, dtype=dtype)

    @eqx.filter_jit
    def fn(matrix, solver):
        sign, logabsdet = lx.slogdet(_make_operator(matrix), solver)
        return logabsdet, sign

    value_and_grad = jax.value_and_grad(fn, has_aux=True)
    (out, sign), grad = value_and_grad(matrix, solver)
    (expected, expected_sign), expected_grad = value_and_grad(matrix, dense_solver)
    assert tree_allclose((out, grad), (expected, expected_grad), rtol=1e-10, atol=1e-10)
    # This is NaN for both SVD solvers.
    assert jnp.allclose(sign, expected_sign, equal_nan=True)


@pytest.mark.parametrize("solver_cls", (lx.RandomisedHEVD, lx.RandomisedSVD))
def test_pytree(solver_cls, getkey):
    u = {"a": jr.normal(getkey(), (2, 4)), "b": [jr.normal(getkey(), (3,))]}
    vector = {"a": jr.normal(getkey(), (2, 4)), "b": [jr.normal(getkey(), (3,))]}
    tags = (lx.MaxRankTag(1),)
    if solver_cls is lx.RandomisedHEVD:
        v = u
        tags += (lx.positive_semidefinite_tag,)
    else:
        v = (jr.normal(getkey(), (5,)), jr.normal(getkey(), ()))
    # The rank one operator `u v^T`, whose pseudoinverse is `v u^T / (u^T u * v^T v)`.
    operator = lx.FunctionLinearOperator(
        lambda x: (ω(u) * lxi.tree_dot(v, x)).ω, jax.eval_shape(lambda: v), tags
    )
    out = lx.linear_solve(operator, vector, solver_cls(oversample=3)).value
    scale = lxi.tree_dot(u, vector) / (lxi.tree_dot(u, u) * lxi.tree_dot(v, v))
    assert tree_allclose(out, (ω(v) * scale).ω, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "solver, dense_solver, m, n",
    (
        (lx.RandomisedHEVD(), lx.HEVD(), 101, 101),
        (lx.Normal(lx.RandomisedHEVD()), lx.Normal(lx.HEVD()), 123, 101),
        (lx.Normal(lx.RandomisedHEVD()), lx.Normal(lx.HEVD()), 101, 123),
        (lx.Normal(lx.Normal(lx.RandomisedHEVD())), lx.Normal(lx.HEVD()), 123, 101),
        (lx.RandomisedSVD(), lx.SVD(), 123, 101),
        (lx.RandomisedSVD(), lx.SVD(), 101, 123),
        (lx.Normal(lx.RandomisedSVD()), lx.Normal(lx.SVD()), 123, 101),
    ),
)
def test_matrix_free(solver, dense_solver, m, n, getkey):
    # Neither the solve nor its derivatives materialise the operator or (for `Normal`)
    # its gram matrix. The dense solver does, which checks that we would notice.
    left = jr.normal(getkey(), (m, 3))
    right = jr.normal(getkey(), (3, n))
    vector = jr.normal(getkey(), (m,))
    hermitian = m == n
    tags = (lx.MaxRankTag(3),)
    if hermitian:
        tags += (lx.positive_semidefinite_tag,)

    def make_value_and_grad(solver):
        def loss(left, right, vector):
            if hermitian:
                right = left.T
            operator = lx.FunctionLinearOperator(
                lambda x: left @ (right @ x), jax.eval_shape(lambda: right[0]), tags
            )
            return jnp.sum(lx.linear_solve(operator, vector, solver).value ** 2)

        return jax.value_and_grad(loss, argnums=(0, 1, 2))

    def materialises(fn):
        jaxpr = str(jax.make_jaxpr(fn)(left, right, vector))
        return any(f"[{i},{j}]" in jaxpr for i in (m, n) for j in (m, n))

    fn = make_value_and_grad(solver)
    dense_fn = make_value_and_grad(dense_solver)
    assert not materialises(fn)
    assert materialises(dense_fn)
    out = fn(left, right, vector)
    expected = dense_fn(left, right, vector)
    assert tree_allclose(out, expected, rtol=1e-10, atol=1e-10)


def test_fft(getkey):
    # A low-pass filter. Depending on how its output is used, it fails on the CPU:
    # https://github.com/jax-ml/jax/issues/42548
    def fn(x):
        return jnp.fft.irfft(jnp.fft.rfft(x)[:3], n=20)

    vector = jr.normal(getkey(), (20,))
    operator = lx.FunctionLinearOperator(
        fn, jax.eval_shape(lambda: vector), lx.MaxRankTag(5)
    )
    # This is a projection, and so its own pseudoinverse.
    out = lx.linear_solve(operator, vector, lx.RandomisedSVD()).value
    assert tree_allclose(out, fn(vector), rtol=1e-10, atol=1e-10)


def _while_loop(x):
    cond_fn = lambda val: val[0] < 1
    body_fn = lambda val: (val[0] + 1, 2 * val[1])
    _, out = lax.while_loop(cond_fn, body_fn, (0, x))
    return out


def _input_dependent_check(x):
    return eqx.error_if(2 * x, x[0] > 1e6, "Too large.")


_custom_vjp = jax.custom_vjp(lambda x: 2 * x)
_custom_vjp.defvjp(lambda x: (2 * x, None), lambda _, g: (2 * g,))


@pytest.mark.parametrize("fn", (_while_loop, _input_dependent_check, _custom_vjp))
def test_no_adjoint(fn):
    # These raise different types of error when JAX transposes them.
    x = jnp.arange(5.0)
    operator = lx.FunctionLinearOperator(fn, jax.eval_shape(lambda: x))
    solver = lx.RandomisedSVD()
    with pytest.raises(ValueError, match="products with the adjoint"):
        lx.linear_solve(operator, 2 * x, solver)
    # What the error message suggests.
    assert jnp.allclose(lx.linear_solve(operator, 2 * x, lx.SVD()).value, x)
    if fn is _custom_vjp:
        operator = lx.JacobianLinearOperator(lambda x, _: fn(x), x, jac="bwd")
        assert jnp.allclose(lx.linear_solve(operator, 2 * x, solver).value, x)
