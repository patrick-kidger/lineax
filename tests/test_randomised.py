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
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lineax as lx
import lineax.internal as lxi
import pytest
from equinox.internal import ω

from .helpers import solve_tol, tree_allclose


def _make_matrix(getkey, dtype=jnp.float64):
    # Hermitian, with eigenvalues 3, -2 and 1, and zero for the other 17.
    v, _ = jnp.linalg.qr(jr.normal(getkey(), (20, 3), dtype=dtype))
    return (v * jnp.array([3, -2, 1], dtype=dtype)[None, :]) @ v.conj().T


def _make_operator(matrix, max_rank=3):
    return lx.MatrixLinearOperator(matrix, (lx.hermitian_tag, lx.MaxRankTag(max_rank)))


@pytest.mark.parametrize(
    "dtype", (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128)
)
def test_low_rank(dtype, getkey):
    operator = _make_operator(_make_matrix(getkey, dtype))
    # Not in the range of the operator, so that there is only a least-squares solution.
    vector = jr.normal(getkey(), (20,), dtype=dtype)
    solution = lx.linear_solve(operator, vector, lx.RandomisedHEVD())
    expected = lx.linear_solve(operator, vector, lx.HEVD())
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
    operator = _make_operator(_make_matrix(getkey), max_rank)
    solver = lx.RandomisedHEVD(oversample=oversample)
    (w, v), rank_bound, _ = solver.init(operator, {})
    assert w.shape == (sketch_size,)
    assert v.shape == (20, sketch_size)
    assert rank_bound.value == max_rank
    vector = jr.normal(getkey(), (20,))
    out = lx.linear_solve(operator, vector, solver).value
    expected = lx.linear_solve(operator, vector, lx.HEVD()).value
    assert tree_allclose(out, expected, rtol=1e-10, atol=1e-10)


def test_declared_rank_too_small(getkey):
    operator = _make_operator(_make_matrix(getkey), max_rank=2)
    vector = jr.normal(getkey(), (20,))
    with pytest.raises(eqx.EquinoxRuntimeError, match="rank at most 2"):
        lx.linear_solve(operator, vector, lx.RandomisedHEVD())
    # Without oversampling there is nothing to check.
    lx.linear_solve(operator, vector, lx.RandomisedHEVD(oversample=0))


def test_invalid():
    not_hermitian = lx.MatrixLinearOperator(jnp.eye(5))
    with pytest.raises(ValueError, match="Hermitian"):
        lx.linear_solve(not_hermitian, jnp.ones(5), lx.RandomisedHEVD())
    with pytest.raises(ValueError, match="must be non-negative"):
        lx.RandomisedHEVD(oversample=-1)


@pytest.mark.parametrize("dtype", (jnp.float32, jnp.complex128))
def test_mixed_dtypes(dtype):
    vector = (jnp.ones(5, dtype=jnp.float64), jnp.ones(5, dtype=dtype))
    # With strict promotion (as in these tests) the operator already raises an error.
    with jax.numpy_dtype_promotion("standard"):
        operator = lx.FunctionLinearOperator(
            lambda x: x, jax.eval_shape(lambda: vector), lx.positive_semidefinite_tag
        )
        with pytest.raises(ValueError, match="same dtype"):
            lx.linear_solve(operator, vector, lx.RandomisedHEVD())


def test_rcond(getkey):
    # Eigenvalues 6, -4 and 2. This `rcond` treats the last one as zero.
    matrix = 2 * _make_matrix(getkey)
    vector = jr.normal(getkey(), (20,))
    solver = lx.RandomisedHEVD(rcond=0.5)
    for max_rank in (2, 3):
        operator = _make_operator(matrix, max_rank)
        solution = lx.linear_solve(operator, vector, solver)
        assert solution.stats["rank"] == 2
        sign, logabsdet = lx.slogdet(operator, solver)
        assert sign == -1
        assert jnp.allclose(logabsdet, jnp.log(6 * 4))


@pytest.mark.parametrize("solver", (lx.HEVD(), lx.RandomisedHEVD()))
@pytest.mark.parametrize("max_rank", (1, 2))
def test_default_rcond(solver, max_rank):
    # By default both solvers use the same cutoff. It depends on the size of the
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


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_vmap(dtype, getkey):
    matrix, t_matrix = jnp.stack(
        [_make_matrix(getkey, dtype) for _ in range(8)]
    ).reshape(2, 4, 20, 20)
    vector, t_vector = jr.normal(getkey(), (2, 4, 20), dtype=dtype)

    def solve_and_derivatives(solver):
        def solve(matrix, vector):
            return lx.linear_solve(_make_operator(matrix), vector, solver).value

        def fn(primals, tangents):
            out, t_out = jax.jvp(solve, primals, tangents)
            _, vjp_fn = jax.vjp(solve, *primals)
            return out, t_out, vjp_fn(out)

        return jax.jit(jax.vmap(fn))((matrix, vector), (t_matrix, t_vector))

    out = solve_and_derivatives(lx.RandomisedHEVD())
    expected = solve_and_derivatives(lx.HEVD())
    assert tree_allclose(out, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("make_key", (jr.PRNGKey, jr.key))
def test_key(make_key, getkey):
    matrix = _make_matrix(getkey)
    vector = jr.normal(getkey(), (20,))

    def loss(matrix, vector, solver):
        solution = lx.linear_solve(_make_operator(matrix), vector, solver)
        return jnp.sum(solution.value**2)

    value_and_grad = jax.value_and_grad(loss, argnums=(0, 1))

    @jax.jit
    @jax.vmap
    def fn(key):
        solver = lx.RandomisedHEVD(key=key)
        (_, v), _, _ = solver.init(_make_operator(matrix), {})
        return v, value_and_grad(matrix, vector, solver)

    v, out = fn(jr.split(make_key(0), 2))
    # Different random vectors, but the same solution and derivatives.
    assert not jnp.allclose(v[0], v[1])
    expected = value_and_grad(matrix, vector, lx.HEVD())
    for i in range(2):
        out_i = jtu.tree_map(lambda x: x[i], out)
        assert tree_allclose(out_i, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_slogdet(dtype, getkey):
    matrix = _make_matrix(getkey, dtype)

    def fn(matrix, solver):
        sign, logabsdet = lx.slogdet(_make_operator(matrix), solver)
        return logabsdet, sign

    value_and_grad = jax.value_and_grad(fn, has_aux=True)
    out = value_and_grad(matrix, lx.RandomisedHEVD())
    expected = value_and_grad(matrix, lx.HEVD())
    assert tree_allclose(out, expected, rtol=1e-10, atol=1e-10)


def test_pytree(getkey):
    u = {"a": jr.normal(getkey(), (2, 4)), "b": [jr.normal(getkey(), (3,))]}
    vector = {"a": jr.normal(getkey(), (2, 4)), "b": [jr.normal(getkey(), (3,))]}
    # The rank one operator `u u^T`, whose pseudoinverse is `u u^T / (u^T u)^2`.
    operator = lx.FunctionLinearOperator(
        lambda x: (ω(u) * lxi.tree_dot(u, x)).ω,
        jax.eval_shape(lambda: u),
        (lx.positive_semidefinite_tag, lx.MaxRankTag(1)),
    )
    out = lx.linear_solve(operator, vector, lx.RandomisedHEVD(oversample=3)).value
    expected = (ω(u) * lxi.tree_dot(u, vector) / lxi.tree_dot(u, u) ** 2).ω
    assert tree_allclose(out, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "wrap, m, n",
    (
        (lambda solver: solver, 101, 101),
        (lx.Normal, 123, 101),
        (lx.Normal, 101, 123),
        (lambda solver: lx.Normal(lx.Normal(solver)), 123, 101),
    ),
    ids=("hermitian", "normal_tall", "normal_wide", "normal_nested"),
)
def test_matrix_free(wrap, m, n, getkey):
    # Neither the solve nor its derivatives materialise the operator or (for `Normal`)
    # its gram matrix. `HEVD` materialises both, which checks that we would notice.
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
            return jnp.sum(lx.linear_solve(operator, vector, wrap(solver)).value ** 2)

        return jax.value_and_grad(loss, argnums=(0, 1, 2))

    def materialises(fn):
        jaxpr = str(jax.make_jaxpr(fn)(left, right, vector))
        return any(f"[{i},{j}]" in jaxpr for i in (m, n) for j in (m, n))

    fn = make_value_and_grad(lx.RandomisedHEVD())
    dense_fn = make_value_and_grad(lx.HEVD())
    assert not materialises(fn)
    assert materialises(dense_fn)
    out = fn(left, right, vector)
    expected = dense_fn(left, right, vector)
    assert tree_allclose(out, expected, rtol=1e-10, atol=1e-10)
