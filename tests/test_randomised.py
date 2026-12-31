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

import dataclasses

import equinox as eqx
import jax
import jax.flatten_util as jfu
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lineax as lx
import lineax.internal as lxi
import pytest
from equinox.internal import ω

from .helpers import solve_tol, tree_allclose


def _make_matrix(getkey, m=20, n=20, dtype=jnp.float64, semidefinite=False):
    # Rank 3, with singular values 3, 2 and 1. If square then this is also Hermitian,
    # with eigenvalues 3, -2 and 1, or 3, 2 and 1 if `semidefinite`.
    u, _ = jnp.linalg.qr(jr.normal(getkey(), (m, 3), dtype=dtype))
    if m == n:
        v = u
    else:
        v, _ = jnp.linalg.qr(jr.normal(getkey(), (n, 3), dtype=dtype))
    values = [3, 2, 1] if semidefinite else [3, -2, 1]
    return (u * jnp.array(values, dtype=dtype)[None, :]) @ v.conj().T


def _make_operator(matrix, max_rank=3, semidefinite=False):
    m, n = matrix.shape
    tags = (lx.MaxRankTag(max_rank),)
    if semidefinite:
        tags += (lx.positive_semidefinite_tag,)
    elif m == n:
        tags += (lx.hermitian_tag,)
    return lx.MatrixLinearOperator(matrix, tags)


def _is_nystrom(solver):
    # `NystromHEVD` needs a semidefinite operator.
    return solver is lx.NystromHEVD or isinstance(solver, lx.NystromHEVD)


@pytest.mark.parametrize(
    "solver, dense_solver, m, n",
    (
        (lx.RandomisedHEVD(), lx.HEVD(), 20, 20),
        (lx.RandomisedSVD(), lx.SVD(), 20, 20),
        (lx.RandomisedSVD(), lx.SVD(), 30, 20),
        (lx.RandomisedSVD(), lx.SVD(), 20, 30),
        (lx.RandomisedHEVD(power_iterations=1), lx.HEVD(), 20, 20),
        (lx.RandomisedSVD(power_iterations=1), lx.SVD(), 30, 20),
        (lx.RandomisedSVD(power_iterations=1), lx.SVD(), 20, 30),
        (lx.NystromHEVD(), lx.HEVD(), 20, 20),
        (lx.NystromHEVD(power_iterations=1), lx.HEVD(), 20, 20),
    ),
)
@pytest.mark.parametrize(
    "dtype", (jnp.float32, jnp.float64, jnp.complex64, jnp.complex128)
)
def test_low_rank(solver, dense_solver, m, n, dtype, getkey):
    semidefinite = _is_nystrom(solver)
    matrix = _make_matrix(getkey, m, n, dtype, semidefinite)
    operator = _make_operator(matrix, semidefinite=semidefinite)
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
        (None, 3, 13),  # The default.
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
    (w, v), ranks, _ = solver.init(operator, {})
    assert w.shape == (sketch_size,)
    assert v.shape == (20, sketch_size)
    assert ranks.value == (0, max_rank)
    check_solution(operator, solver, lx.HEVD())

    for m, n in ((30, 20), (20, 30)):
        operator = _make_operator(_make_matrix(getkey, m, n), max_rank)
        solver = lx.RandomisedSVD(oversample=oversample)
        (u, s, vt), ranks, _ = solver.init(operator, {})
        assert u.shape == (m, sketch_size)
        assert s.shape == (sketch_size,)
        assert vt.shape == (sketch_size, n)
        assert ranks.value == (0, max_rank)
        check_solution(operator, solver, lx.SVD())


@pytest.mark.parametrize(
    "solver_cls", (lx.RandomisedHEVD, lx.RandomisedSVD, lx.NystromHEVD)
)
def test_declared_rank_too_small(solver_cls, getkey):
    semidefinite = _is_nystrom(solver_cls)
    matrix = _make_matrix(getkey, semidefinite=semidefinite)
    operator = _make_operator(matrix, max_rank=2, semidefinite=semidefinite)
    vector = jr.normal(getkey(), (20,))
    match = f"{solver_cls.__name__}: .* rank at most 2"
    with pytest.raises(eqx.EquinoxRuntimeError, match=match):
        lx.linear_solve(operator, vector, solver_cls())
    # Without oversampling there is nothing to check.
    lx.linear_solve(operator, vector, solver_cls(oversample=0))


@pytest.mark.parametrize(
    "solver_cls", (lx.RandomisedHEVD, lx.RandomisedSVD, lx.NystromHEVD)
)
def test_invalid_field(solver_cls):
    with pytest.raises(ValueError, match="`oversample` must be non-negative"):
        solver_cls(oversample=-1)
    with pytest.raises(ValueError, match="`target_rank` must be at least 1"):
        solver_cls(target_rank=0)
    with pytest.raises(ValueError, match="`power_iterations` must be non-negative"):
        solver_cls(power_iterations=-1)
    probes = jnp.zeros((20, 3))
    with pytest.raises(ValueError, match="`key` cannot be passed with `probes`"):
        solver_cls(key=jr.key(0), probes=probes)
    with pytest.raises(ValueError, match="`oversample` cannot be passed with `probes`"):
        solver_cls(oversample=10, probes=probes)


@pytest.mark.parametrize(
    "solver_cls", (lx.RandomisedHEVD, lx.RandomisedSVD, lx.NystromHEVD)
)
def test_field_order(solver_cls):
    names = [field.name for field in dataclasses.fields(solver_cls)]
    assert names == [
        "rcond",
        "target_rank",
        "oversample",
        "power_iterations",
        "key",
        "probes",
    ]


def test_tall(getkey):
    # A tall operator gets the oversampling too: 20 + 10 random vectors for 20 inputs.
    # Only the sketch shows this: the decomposition has at most 20 components either
    # way.
    operator = lx.MatrixLinearOperator(jr.normal(getkey(), (40, 20)))
    assert lx.RandomisedSVD()._test_matrix(operator).shape == (20, 30)


def test_not_hermitian():
    operator = lx.MatrixLinearOperator(jnp.eye(5))
    with pytest.raises(ValueError, match="Hermitian"):
        lx.linear_solve(operator, jnp.ones(5), lx.RandomisedHEVD())


def test_not_semidefinite():
    operator = lx.MatrixLinearOperator(jnp.eye(5), lx.hermitian_tag)
    with pytest.raises(ValueError, match="semidefinite"):
        lx.linear_solve(operator, jnp.ones(5), lx.NystromHEVD())


@pytest.mark.parametrize(
    "sign, tag",
    (
        (-1, lx.negative_semidefinite_tag),
        (1, lx.semidefinite_tag),
        (-1, lx.semidefinite_tag),
    ),
)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_nystrom_sign(sign, tag, dtype, getkey):
    # A negative semidefinite operator, or one whose sign the tags don't say.
    matrix = sign * _make_matrix(getkey, dtype=dtype, semidefinite=True)
    operator = lx.MatrixLinearOperator(matrix, (lx.MaxRankTag(3), tag))
    vector = jr.normal(getkey(), (20,), dtype=dtype)
    solution = lx.linear_solve(operator, vector, lx.NystromHEVD())
    expected = lx.linear_solve(operator, vector, lx.HEVD())
    assert tree_allclose(solution.value, expected.value, rtol=1e-10, atol=1e-10)
    assert solution.stats["rank"] == 3
    sign_out, logabsdet = lx.slogdet(operator, lx.NystromHEVD())
    assert sign_out == sign**3
    assert jnp.allclose(logabsdet, jnp.log(6))


@pytest.mark.parametrize("tag", (lx.positive_semidefinite_tag, lx.semidefinite_tag))
def test_nystrom_zero(tag):
    # The sketch is zero. Its eigenvalues must be too, not rounding errors that the
    # relative cutoff of `rcond` would keep.
    operator = lx.MatrixLinearOperator(jnp.zeros((20, 20)), (lx.MaxRankTag(3), tag))
    solution = lx.linear_solve(operator, jnp.ones(20), lx.NystromHEVD())
    assert jnp.array_equal(solution.value, jnp.zeros(20))
    assert solution.stats["rank"] == 0


def test_nystrom_singular():
    # For some of these small singular operators, rounding errors leave an eigenvalue of
    # the shifted core below zero, or just above it. A Cholesky factorisation would then
    # fail, or (by dividing by that eigenvalue) give a wrong solution.
    def solve(key, rcond):
        matrix_key, solver_key = jr.split(key)
        matrix = jr.normal(matrix_key, (3, 3), dtype=jnp.complex128)
        u, s, _ = jnp.linalg.svd(matrix @ matrix.conj().T)
        s = s.at[-1].set(0).astype(u.dtype)
        matrix = (u * s[None, :]) @ u.conj().T
        operator = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        solver = lx.NystromHEVD(rcond=rcond, key=solver_key)
        vector = jnp.ones(3, dtype=jnp.complex128)
        solution = lx.linear_solve(operator, vector, solver, throw=False).value
        expected = jnp.linalg.pinv(matrix, rtol=1e-12, hermitian=True) @ vector
        return solution, expected

    keys = jr.split(jr.key(0), 5000)
    solution, expected = jax.jit(jax.vmap(lambda key: solve(key, None)))(keys)
    assert tree_allclose(solution, expected, rtol=1e-10, atol=1e-10)
    # Nor must those eigenvalues below zero be taken for a wrong sign, even if `rcond`
    # is zero. (Then the solution keeps rounding errors, so it isn't checked.)
    jax.block_until_ready(jax.jit(jax.vmap(lambda key: solve(key, 0.0)))(keys))


@pytest.mark.parametrize(
    "semidefinite, sign, tag",
    (
        (True, -1, lx.positive_semidefinite_tag),
        (True, 1, lx.negative_semidefinite_tag),
        (False, 1, lx.positive_semidefinite_tag),
        (False, 1, lx.semidefinite_tag),
    ),
)
def test_nystrom_wrong_sign(semidefinite, sign, tag, getkey):
    # The eigenvalues (-3, -2 and -1; 3, 2 and 1; or 3, -2 and 1) don't have the sign
    # that the tags declare.
    matrix = sign * _make_matrix(getkey, semidefinite=semidefinite)
    operator = lx.MatrixLinearOperator(matrix, (lx.MaxRankTag(3), tag))
    with pytest.raises(eqx.EquinoxRuntimeError, match="wrong sign"):
        lx.linear_solve(operator, jnp.ones(20), lx.NystromHEVD())


def test_nystrom_wrong_sign_rcond():
    # The check uses `rcond`. In single precision with N = 100000, the default is about
    # 0.024, so an eigenvalue of -1e-3 (relative to the largest) is taken for a zero.
    # With `rcond=1e-5` it is a wrong sign.
    eigenvalues = jnp.array([1, 0.5, -1e-3], dtype=jnp.float32)
    diagonal = jnp.zeros(100_000, dtype=jnp.float32).at[:3].set(eigenvalues)
    tags = (lx.MaxRankTag(3), lx.positive_semidefinite_tag)
    operator = lx.TaggedLinearOperator(lx.DiagonalLinearOperator(diagonal), tags)
    vector = jnp.ones_like(diagonal)
    lx.linear_solve(operator, vector, lx.NystromHEVD())
    with pytest.raises(eqx.EquinoxRuntimeError, match="wrong sign"):
        lx.linear_solve(operator, vector, lx.NystromHEVD(rcond=1e-5))


def test_nystrom_noisy_products():
    # The matrix-vector products have errors of 1e-8 relative to the norm of the
    # operator, and `rcond` is well above that. Errors this large leave eigenvalues of
    # the shifted core well below `nu`, and others just above it, which must not be
    # divided by.
    def relative_error(key):
        matrix_key, noise_key, solver_key, vector_key = jr.split(key, 4)
        u, _ = jnp.linalg.qr(jr.normal(matrix_key, (100, 10)))
        values = jnp.logspace(0, -3, 10)
        noise = jr.normal(noise_key, (100, 100))
        noise = 1e-8 * noise / jnp.linalg.norm(noise, ord=2)
        matrix = (u * values[None, :]) @ u.T + noise
        tags = (lx.MaxRankTag(10), lx.positive_semidefinite_tag)
        operator = lx.MatrixLinearOperator(matrix, tags)
        vector = u @ jr.normal(vector_key, (10,))
        solver = lx.NystromHEVD(rcond=1e-4, key=solver_key)
        solution = lx.linear_solve(operator, vector, solver).value
        expected = u @ ((u.T @ vector) / values)
        return jnp.linalg.norm(solution - expected) / jnp.linalg.norm(expected)

    errors = jax.jit(jax.vmap(relative_error))(jr.split(jr.key(0), 200))
    assert jnp.max(errors) < 1e-4


def test_nystrom_products(getkey):
    # One product with the operator per vector: half as many as `RandomisedHEVD`.
    matrix = _make_matrix(getkey, semidefinite=True)

    def num_products(jaxpr):
        num = 0
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "dot_general":
                num += any(v.aval.shape == matrix.shape for v in eqn.invars)
            for param in eqn.params.values():
                for sub in param if isinstance(param, (tuple, list)) else (param,):
                    # A sub-jaxpr, e.g. of `jit` or `custom_jvp`, or a closed one.
                    sub = getattr(sub, "jaxpr", sub)
                    if hasattr(sub, "eqns"):
                        num += num_products(sub)
        return num

    def products(solver):
        init = lambda m: solver.init(_make_operator(m, semidefinite=True), {})
        return num_products(jax.make_jaxpr(init)(matrix).jaxpr)

    assert products(lx.NystromHEVD()) == 1
    assert products(lx.RandomisedHEVD()) == 2


@pytest.mark.parametrize(
    "solver_cls", (lx.RandomisedHEVD, lx.RandomisedSVD, lx.NystromHEVD)
)
@pytest.mark.parametrize("dtype", (jnp.float32, jnp.complex128))
def test_mixed_dtypes(solver_cls, dtype):
    vector = (jnp.ones(5, dtype=jnp.float64), jnp.ones(5, dtype=dtype))
    # With strict promotion (as in these tests) the operator already raises an error.
    with jax.numpy_dtype_promotion("standard"):
        operator = lx.FunctionLinearOperator(
            lambda x: x, jax.eval_shape(lambda: vector), lx.positive_semidefinite_tag
        )
        match = "same dtype" if dtype == jnp.float32 else "all real or all complex"
        with pytest.raises(ValueError, match=match):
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
    ((lx.RandomisedHEVD, -1), (lx.RandomisedSVD, jnp.nan), (lx.NystromHEVD, 1)),
)
def test_rcond(solver_cls, expected_sign, getkey):
    # Eigenvalues 6, -4 and 2 (6, 4 and 2 for `NystromHEVD`). This `rcond` treats the
    # last one as zero.
    semidefinite = _is_nystrom(solver_cls)
    matrix = 2 * _make_matrix(getkey, semidefinite=semidefinite)
    vector = jr.normal(getkey(), (20,))
    solver = solver_cls(rcond=0.5)
    for max_rank in (2, 3):
        operator = _make_operator(matrix, max_rank, semidefinite)
        solution = lx.linear_solve(operator, vector, solver)
        assert solution.stats["rank"] == 2
        sign, logabsdet = lx.slogdet(operator, solver)
        assert jnp.array_equal(sign, expected_sign, equal_nan=True)
        assert jnp.allclose(logabsdet, jnp.log(6 * 4))

        def solve(matrix):
            operator = _make_operator(matrix, max_rank, semidefinite)
            return lx.linear_solve(operator, vector, solver).value

        # Scaling the operator up scales the solution down. The derivative must not
        # bring the last eigenvalue back.
        _, tangent = jax.jvp(solve, (matrix,), (matrix,))
        assert tree_allclose(tangent, -solution.value, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "solver_cls, dense_solver, expected_sign",
    (
        (lx.RandomisedHEVD, lx.HEVD(rcond=0.5), -1),
        (lx.RandomisedSVD, lx.SVD(rcond=0.5), jnp.nan),
        (lx.NystromHEVD, lx.HEVD(rcond=0.5), 1),
    ),
)
def test_target_rank(solver_cls, dense_solver, expected_sign, getkey):
    # Eigenvalues 6, -4 and 2 (6, 4 and 2 for `NystromHEVD`). This `target_rank` leaves
    # out the last one, as the `rcond` of the dense solver does.
    semidefinite = _is_nystrom(solver_cls)
    matrix = 2 * _make_matrix(getkey, semidefinite=semidefinite)
    vector = jr.normal(getkey(), (20,))
    solver = solver_cls(target_rank=2)
    # Declared rank 3, or not declared to be low-rank.
    for max_rank in (3, 20):
        operator = _make_operator(matrix, max_rank, semidefinite)
        solution = lx.linear_solve(operator, vector, solver)
        expected = lx.linear_solve(operator, vector, dense_solver)
        assert tree_allclose(solution.value, expected.value, rtol=1e-10, atol=1e-10)
        assert solution.stats["rank"] == 2
        sign, logabsdet = lx.slogdet(operator, solver)
        assert jnp.array_equal(sign, expected_sign, equal_nan=True)
        assert jnp.allclose(logabsdet, jnp.log(6 * 4))

        def solve(matrix):
            operator = _make_operator(matrix, max_rank, semidefinite)
            return lx.linear_solve(operator, vector, solver).value

        def log_abs_det(matrix):
            return lx.slogdet(_make_operator(matrix, max_rank, semidefinite), solver)[1]

        # Derivatives with respect to the operator are not supported.
        for fn in (solve, log_abs_det):
            with pytest.raises(NotImplementedError, match="target_rank"):
                jax.jvp(fn, (matrix,), (matrix,))

        def jacobian(jac, solver):
            return jac(lambda v: lx.linear_solve(operator, v, solver).value)(vector)

        # Derivatives with respect to the vector are supported, in both modes.
        for jac in (jax.jacfwd, jax.jacrev):
            assert tree_allclose(
                jacobian(jac, solver),
                jacobian(jac, dense_solver),
                rtol=1e-10,
                atol=1e-10,
            )


@pytest.mark.parametrize(
    "solver_cls, dense_solver, m, n, dtype",
    (
        (lx.RandomisedHEVD, lx.HEVD(rcond=0.1), 100, 100, jnp.float64),
        (lx.RandomisedHEVD, lx.HEVD(rcond=0.1), 100, 100, jnp.complex128),
        (lx.RandomisedSVD, lx.SVD(rcond=0.1), 100, 100, jnp.float64),
        # Complex and not Hermitian, so that only the conjugate transpose works.
        (lx.RandomisedSVD, lx.SVD(rcond=0.1), 100, 80, jnp.complex128),
        (lx.RandomisedSVD, lx.SVD(rcond=0.1), 80, 100, jnp.complex128),
        (lx.NystromHEVD, lx.HEVD(rcond=0.1), 100, 100, jnp.float64),
        (lx.NystromHEVD, lx.HEVD(rcond=0.1), 100, 100, jnp.complex128),
    ),
)
def test_power_iterations(solver_cls, dense_solver, m, n, dtype, getkey):
    # Singular values 3, 2 and 1, and the rest equal to 0.01; when Hermitian, the
    # eigenvalues are 3, -2, 1 and 0.01 (3, 2, 1 and 0.01 for `NystromHEVD`). This
    # `target_rank` leaves out the 0.01s, as the `rcond` of the dense solver does. They
    # blur the sketch, but each power iteration shrinks their effect by a factor of
    # about 0.01**2.
    size = min(m, n)
    semidefinite = _is_nystrom(solver_cls)
    second = 2 if semidefinite else -2
    values = jnp.array([3, second, 1] + [0.01] * (size - 3), dtype=dtype)
    u, _ = jnp.linalg.qr(jr.normal(getkey(), (m, size), dtype=dtype))
    hermitian = solver_cls is not lx.RandomisedSVD
    if hermitian:
        v = u
    else:
        v, _ = jnp.linalg.qr(jr.normal(getkey(), (n, size), dtype=dtype))
    matrix = (u * values[None, :]) @ v.conj().T
    if semidefinite:
        tags = lx.positive_semidefinite_tag
    else:
        tags = lx.hermitian_tag if hermitian else ()
    operator = lx.MatrixLinearOperator(matrix, tags)
    vector = jr.normal(getkey(), (m,), dtype=dtype)
    expected = lx.linear_solve(operator, vector, dense_solver).value
    for power_iterations, close in ((0, False), (2, True)):
        solver = solver_cls(target_rank=3, power_iterations=power_iterations)
        out = lx.linear_solve(operator, vector, solver).value
        assert tree_allclose(out, expected, rtol=1e-7, atol=1e-7) == close


@pytest.mark.parametrize(
    "solver_cls, m, n",
    (
        (lx.RandomisedHEVD, 8, 8),
        (lx.RandomisedSVD, 8, 6),
        (lx.RandomisedSVD, 6, 8),
        (lx.NystromHEVD, 8, 8),
    ),
)
def test_power_iterations_limit(solver_cls, m, n, getkey):
    # With power iterations, there are at most `min(m, n)` vectors: no more random ones
    # are drawn, and more probes raise an error.
    matrix = jr.normal(getkey(), (m, n))
    tags = ()
    if solver_cls is lx.RandomisedHEVD:
        matrix = matrix + matrix.T
        tags = lx.hermitian_tag
    elif solver_cls is lx.NystromHEVD:
        matrix = matrix @ matrix.T
        tags = lx.positive_semidefinite_tag
    operator = lx.MatrixLinearOperator(matrix, tags)
    limit = min(m, n)
    assert solver_cls(power_iterations=1)._test_matrix(operator).shape == (n, limit)
    probes = jr.normal(getkey(), (n, limit + 1))
    solver = solver_cls(probes=probes, power_iterations=1)
    with pytest.raises(ValueError, match=f"there may be at most {limit}"):
        solver.init(operator, {})
    solver = solver_cls(probes=probes[:, :limit], power_iterations=1)
    assert solver._test_matrix(operator).shape == (n, limit)
    # Without power iterations, more probes are fine.
    solver = solver_cls(probes=probes)
    assert solver._test_matrix(operator).shape == (n, limit + 1)


@pytest.mark.parametrize(
    "solver_cls, tags",
    (
        (lx.RandomisedHEVD, lx.hermitian_tag),
        (lx.RandomisedSVD, ()),
        (lx.NystromHEVD, lx.positive_semidefinite_tag),
    ),
)
def test_power_iterations_loop(solver_cls, tags, getkey):
    # The passes are a loop, so the operator is traced as often however many there are.
    matrix = jr.normal(getkey(), (20, 20))
    matrix = matrix @ matrix.T

    def num_equations(power_iterations):
        solver = solver_cls(power_iterations=power_iterations)
        init = lambda m: solver.init(lx.MatrixLinearOperator(m, tags), {})
        return len(jax.make_jaxpr(init)(matrix).eqns)

    assert num_equations(1) == num_equations(3)


@pytest.mark.parametrize("solver_cls", (lx.RandomisedHEVD, lx.RandomisedSVD))
def test_target_rank_partial_isometry(solver_cls, getkey):
    # The tags that let `linear_solve` and `slogdet` skip a solver that would give the
    # pseudoinverse solution don't skip one that keeps fewer components. Nor does the
    # identity.
    u, _ = jnp.linalg.qr(jr.normal(getkey(), (20, 3)))
    # A reflection, with eigenvalues -1 (three times) and 1.
    reflection = jnp.eye(20) - 2 * u @ u.T
    identity = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((20,), jnp.float64))
    vector = jr.normal(getkey(), (20,))
    solver = solver_cls(target_rank=2)
    for matrix, operator in (
        (
            reflection,
            lx.MatrixLinearOperator(
                reflection, (lx.hermitian_tag, lx.partial_isometry_tag)
            ),
        ),
        (
            reflection,
            lx.MatrixLinearOperator(reflection, (lx.hermitian_tag, lx.unitary_tag)),
        ),
        (jnp.eye(20), identity),
    ):
        untagged = lx.MatrixLinearOperator(matrix, lx.hermitian_tag)
        solution = lx.linear_solve(operator, vector, solver)
        expected = lx.linear_solve(untagged, vector, solver)
        assert solution.stats["rank"] == 2
        assert tree_allclose(solution.value, expected.value, rtol=1e-10, atol=1e-10)
        sign, logabsdet = lx.slogdet(operator, solver)
        expected_sign, expected_logabsdet = lx.slogdet(untagged, solver)
        assert jnp.array_equal(sign, expected_sign, equal_nan=True)
        assert jnp.allclose(logabsdet, expected_logabsdet)


@pytest.mark.parametrize(
    "tags, target_rank, sketch_size, ranks",
    (
        ((lx.MaxRankTag(3),), 2, 12, (0, 2)),
        # Not more random vectors than for the declared rank.
        ((lx.MaxRankTag(3),), 5, 13, (0, 3)),
        ((), 2, 12, (0, 2)),
        # A lower bound is kept up to `target_rank`.
        ((lx.RankTag(3),), 3, 13, (3, 3)),
        ((lx.RankTag(3),), 2, 12, (2, 2)),
        ((lx.MinRankTag(2),), 3, 13, (2, 3)),
    ),
)
def test_target_rank_state(tags, target_rank, sketch_size, ranks, getkey):
    matrix = _make_matrix(getkey)
    operator = lx.MatrixLinearOperator(matrix, (lx.hermitian_tag, *tags))
    solver = lx.RandomisedHEVD(target_rank=target_rank)
    (w, v), state_ranks, _ = solver.init(operator, {})
    assert w.shape == (sketch_size,)
    assert v.shape == (20, sketch_size)
    assert state_ranks.value == ranks
    solver = lx.RandomisedSVD(target_rank=target_rank)
    (u, s, vt), state_ranks, _ = solver.init(operator, {})
    assert u.shape == (20, sketch_size)
    assert s.shape == (sketch_size,)
    assert vt.shape == (sketch_size, 20)
    assert state_ranks.value == ranks


@pytest.mark.parametrize("solver_cls", (lx.RandomisedHEVD, lx.RandomisedSVD))
def test_target_rank_checks(solver_cls, getkey):
    # Rank 3, so these tags are wrong.
    matrix = _make_matrix(getkey)
    vector = jr.normal(getkey(), (20,))
    max_rank_2 = lx.MatrixLinearOperator(matrix, (lx.hermitian_tag, lx.MaxRankTag(2)))
    min_rank_4 = lx.MatrixLinearOperator(matrix, (lx.hermitian_tag, lx.MinRankTag(4)))
    name = solver_cls.__name__
    # A bound is still checked if `target_rank` is not below it.
    with pytest.raises(eqx.EquinoxRuntimeError, match=f"{name}: .* rank at most 2"):
        lx.linear_solve(max_rank_2, vector, solver_cls(target_rank=2))
    with pytest.raises(eqx.EquinoxRuntimeError, match=f"{name}: .* rank at least 4"):
        lx.linear_solve(min_rank_4, vector, solver_cls(target_rank=4))
    # And not if it is, except that a lower bound is checked up to `target_rank`,
    # which holds here.
    lx.linear_solve(max_rank_2, vector, solver_cls(target_rank=1))
    lx.linear_solve(min_rank_4, vector, solver_cls(target_rank=3))
    # Nor PSD, which isn't checked, but the eigenvalues kept are still the largest in
    # magnitude, 3 and -2, as with this `rcond`.
    psd = lx.MatrixLinearOperator(
        matrix, (lx.hermitian_tag, lx.positive_semidefinite_tag)
    )
    hermitian = lx.MatrixLinearOperator(matrix, lx.hermitian_tag)
    solution = lx.linear_solve(psd, vector, solver_cls(target_rank=2))
    expected = lx.linear_solve(hermitian, vector, lx.HEVD(rcond=0.5))
    assert tree_allclose(solution.value, expected.value, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "solver_cls, dense_solver, m, n",
    (
        (lx.RandomisedHEVD, lx.HEVD(rcond=1e-3), 20, 20),
        (lx.RandomisedSVD, lx.SVD(rcond=1e-3), 20, 20),
        (lx.RandomisedSVD, lx.SVD(rcond=1e-3), 30, 20),
        (lx.RandomisedSVD, lx.SVD(rcond=1e-3), 20, 30),
    ),
)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_target_rank_full_rank(solver_cls, dense_solver, m, n, dtype, getkey):
    # Not low-rank: 5 large singular values (eigenvalues 5, -4, 3, -2, 1, if square),
    # and 15 between 1e-6 and 1e-8. The `rcond` of the dense solver leaves out the small
    # ones, as `target_rank` does.
    large = jnp.array([5, -4, 3, -2, 1], dtype=dtype)
    small = jnp.logspace(-6, -8, 15, dtype=dtype)
    values = jnp.concatenate([large, small])
    u, _ = jnp.linalg.qr(jr.normal(getkey(), (m, 20), dtype=dtype))
    if m == n:
        v = u
    else:
        v, _ = jnp.linalg.qr(jr.normal(getkey(), (n, 20), dtype=dtype))
    matrix = (u * values[None, :]) @ v.conj().T
    tags = lx.hermitian_tag if m == n else ()
    operator = lx.MatrixLinearOperator(matrix, tags)
    vector = jr.normal(getkey(), (m,), dtype=dtype)
    solution = lx.linear_solve(operator, vector, solver_cls(target_rank=5))
    expected = lx.linear_solve(operator, vector, dense_solver)
    assert tree_allclose(solution.value, expected.value, rtol=1e-5, atol=1e-5)
    assert solution.stats["rank"] == expected.stats["rank"] == 5


@pytest.mark.parametrize(
    "solver, dense_solver, m, n",
    (
        (lx.RandomisedHEVD(target_rank=3, oversample=17), lx.HEVD(rcond=0.25), 20, 20),
        (lx.RandomisedSVD(target_rank=3, oversample=17), lx.SVD(rcond=0.25), 20, 20),
        (lx.RandomisedSVD(target_rank=3, oversample=17), lx.SVD(rcond=0.25), 30, 20),
        (lx.RandomisedSVD(target_rank=3, oversample=17), lx.SVD(rcond=0.25), 20, 30),
        (
            lx.Normal(lx.RandomisedSVD(target_rank=3, oversample=17)),
            lx.SVD(rcond=0.25),
            30,
            20,
        ),
        (
            lx.Normal(lx.RandomisedSVD(target_rank=3, oversample=17)),
            lx.SVD(rcond=0.25),
            20,
            30,
        ),
        (
            lx.Normal(lx.Normal(lx.RandomisedSVD(target_rank=3, oversample=17))),
            lx.SVD(rcond=0.25),
            30,
            20,
        ),
        (
            lx.Normal(lx.Normal(lx.RandomisedHEVD(target_rank=3, oversample=17))),
            lx.SVD(rcond=0.25),
            20,
            30,
        ),
    ),
)
@pytest.mark.parametrize("full_rank", (False, True))
def test_target_rank_jvp(solver, dense_solver, m, n, full_rank, getkey):
    # Full rank, with singular values 6, 4 and 3 (eigenvalues 6, -4 and 3, if square)
    # and 17 between 0.1 and 0.5. The `rcond` of the dense solver leaves out the small
    # ones, as `target_rank` does, and this `oversample` covers the whole operator.
    values = jnp.concatenate([jnp.array([6.0, -4.0, 3.0]), jnp.linspace(0.1, 0.5, 17)])
    u, _ = jnp.linalg.qr(jr.normal(getkey(), (m, 20)))
    if m == n:
        v = u
        tags = (lx.hermitian_tag,)
        t_matrix = jr.normal(getkey(), (m, n))
        t_matrix = t_matrix + t_matrix.T
    else:
        v, _ = jnp.linalg.qr(jr.normal(getkey(), (n, 20)))
        tags = ()
        t_matrix = jr.normal(getkey(), (m, n))
    matrix = (u * values[None, :]) @ v.T
    vector = jr.normal(getkey(), (m,))

    def jvp(solver, tags):
        def solve(matrix):
            operator = lx.MatrixLinearOperator(matrix, tags)
            return lx.linear_solve(operator, vector, solver).value

        return jax.jvp(solve, (matrix,), (t_matrix,))

    # The solution is that of a lower-rank approximation, whose derivatives with
    # respect to the operator are not supported, also if it is declared full rank.
    solver_tags = (*tags, lx.full_rank_tag) if full_rank else tags
    with pytest.raises(NotImplementedError, match="target_rank"):
        jvp(solver, solver_tags)

    # Derivatives with respect to the vector are supported.
    t_vector = jr.normal(getkey(), (m,))

    def vector_jvp(solver, tags):
        def solve(vector):
            operator = lx.MatrixLinearOperator(matrix, tags)
            return lx.linear_solve(operator, vector, solver).value

        return jax.jvp(solve, (vector,), (t_vector,))

    expected = vector_jvp(dense_solver, tags)
    assert tree_allclose(
        vector_jvp(solver, solver_tags), expected, rtol=1e-10, atol=1e-10
    )


@pytest.mark.parametrize(
    "solver",
    (
        # Only here to check `Normal` with an inner solver whose pseudoinverse of the
        # Hermitian gram matrix isn't Hermitian: `Normal(RandomisedHEVD(...))` would
        # always be the better choice.
        lx.Normal(lx.RandomisedSVD(target_rank=3)),
        lx.Normal(lx.Normal(lx.RandomisedHEVD(target_rank=3))),
    ),
)
@pytest.mark.parametrize("m, n", ((30, 20), (20, 30)))
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_target_rank_normal_transpose(solver, m, n, dtype, getkey):
    # The gram matrix is Hermitian, but the inner solver's pseudoinverse of it isn't.
    operator = lx.MatrixLinearOperator(jr.normal(getkey(), (m, n), dtype))
    vector = jr.normal(getkey(), (m,), dtype)

    def solve(vector):
        return lx.linear_solve(operator, vector, solver).value

    holomorphic = dtype is jnp.complex128
    jac = jax.jacfwd(solve, holomorphic=holomorphic)(vector)
    assert tree_allclose(jax.jacrev(solve, holomorphic=holomorphic)(vector), jac)


@pytest.mark.parametrize(
    "solver",
    (lx.RandomisedSVD(target_rank=3), lx.Normal(lx.RandomisedHEVD(target_rank=3))),
)
def test_target_rank_invert_tags(solver, getkey):
    # The pseudoinverse of a lower-rank approximation is in general not symmetric or
    # triangular, even if the operator is.
    matrix = jr.normal(getkey(), (20, 20))
    symmetric = lx.MatrixLinearOperator(matrix + matrix.T, lx.symmetric_tag)
    inverse = lx.invert(symmetric, solver)
    assert tree_allclose(inverse.T.as_matrix(), inverse.as_matrix().T)
    # Its rank is at most `target_rank`.
    assert lx.rank_range(inverse) == (0, 3)

    lower = lx.MatrixLinearOperator(
        jnp.tril(matrix) + 5 * jnp.eye(20), lx.lower_triangular_tag
    )
    assert not lx.is_lower_triangular(lx.invert(lower, solver))


@pytest.mark.parametrize(
    "solver",
    (lx.RandomisedSVD(target_rank=3), lx.Normal(lx.RandomisedHEVD(target_rank=3))),
)
@pytest.mark.parametrize("lo, expected_lo", ((2, 2), (3, 3), (5, 3)))
def test_target_rank_invert_min_rank(solver, lo, expected_lo, getkey):
    # The pseudoinverse keeps a declared lower bound on the rank, or `target_rank` if
    # that is smaller (as `init` checks against the sketch).
    matrix = jr.normal(getkey(), (20, 20))
    operator = lx.MatrixLinearOperator(matrix, lx.MinRankTag(lo))
    inverse = lx.invert(operator, solver)
    assert lx.rank_range(inverse) == (expected_lo, 3)
    # A solve with it checks these bounds against its singular values (and raises if
    # they don't hold).
    vector = jr.normal(getkey(), (20,))
    solution = lx.linear_solve(inverse, vector, lx.SVD())
    assert jnp.all(jnp.isfinite(solution.value))


@pytest.mark.parametrize(
    "solver, name",
    (
        (lx.RandomisedSVD(target_rank=4), "RandomisedSVD"),
        (lx.RandomisedHEVD(target_rank=4), "RandomisedHEVD"),
    ),
)
def test_target_rank_checks_min_rank(solver, name, getkey):
    # A declared lower bound above `target_rank` is checked up to `target_rank`: an
    # operator of rank 3, wrongly declared to have rank at least 5, has a rank-3
    # approximation, not a rank-4 one.
    matrix = _make_matrix(getkey)
    operator = lx.MatrixLinearOperator(matrix, (lx.MinRankTag(5), lx.hermitian_tag))
    vector = jr.normal(getkey(), (20,))
    with pytest.raises(eqx.EquinoxRuntimeError, match=f"{name}: .* rank at least 4"):
        lx.linear_solve(operator, vector, solver)


def test_target_rank_invert_semidefinite(getkey):
    # With `RandomisedHEVD` the pseudoinverse is still semidefinite, as a preconditioner
    # has to be, but it isn't diagonal.
    diagonal = jr.uniform(getkey(), (20,), minval=1, maxval=10)
    operator = lx.TaggedLinearOperator(
        lx.DiagonalLinearOperator(diagonal), lx.positive_semidefinite_tag
    )
    inverse = lx.invert(operator, lx.RandomisedHEVD(target_rank=3))
    assert not lx.is_diagonal(inverse)
    assert lx.rank_range(inverse) == (0, 3)

    vector = jr.normal(getkey(), (20,))
    identity = lx.IdentityLinearOperator(operator.in_structure())
    solution = lx.linear_solve(
        operator,
        vector,
        lx.CG(rtol=1e-10, atol=1e-10),
        options={"preconditioner": identity + inverse},
    )
    assert tree_allclose(solution.value, vector / diagonal, rtol=1e-8, atol=1e-8)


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
        (lx.NystromHEVD(), lx.HEVD(), 20, 20),
    ),
)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_vmap(solver, dense_solver, m, n, dtype, getkey):
    semidefinite = _is_nystrom(solver)
    matrix, t_matrix = jnp.stack(
        [_make_matrix(getkey, m, n, dtype, semidefinite) for _ in range(8)]
    ).reshape(2, 4, m, n)
    vector, t_vector = jr.normal(getkey(), (2, 4, m), dtype=dtype)

    def solve_and_derivatives(solver):
        def solve(matrix, vector):
            return lx.linear_solve(
                _make_operator(matrix, semidefinite=semidefinite), vector, solver
            ).value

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
    (
        (lx.RandomisedHEVD, lx.HEVD()),
        (lx.RandomisedSVD, lx.SVD()),
        (lx.NystromHEVD, lx.HEVD()),
    ),
)
@pytest.mark.parametrize("make_key", (jr.PRNGKey, jr.key))
def test_key(solver_cls, dense_solver, make_key, getkey):
    semidefinite = _is_nystrom(solver_cls)
    matrix = _make_matrix(getkey, semidefinite=semidefinite)
    vector = jr.normal(getkey(), (20,))

    def loss(matrix, vector, solver):
        solution = lx.linear_solve(
            _make_operator(matrix, semidefinite=semidefinite), vector, solver
        )
        return jnp.sum(solution.value**2)

    value_and_grad = jax.value_and_grad(loss, argnums=(0, 1))

    @jax.jit
    @jax.vmap
    def fn(key):
        solver = solver_cls(key=key)
        (*_, v), _, _ = solver.init(
            _make_operator(matrix, semidefinite=semidefinite), {}
        )
        return v, value_and_grad(matrix, vector, solver)

    v, out = fn(jr.split(make_key(0), 2))
    # Different random vectors, but the same solution and derivatives.
    assert not jnp.allclose(v[0], v[1])
    expected = value_and_grad(matrix, vector, dense_solver)
    for i in range(2):
        out_i = jtu.tree_map(lambda x: x[i], out)
        assert tree_allclose(out_i, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "solver_cls, dense_solver",
    (
        (lx.RandomisedHEVD, lx.HEVD()),
        (lx.RandomisedSVD, lx.SVD()),
        (lx.NystromHEVD, lx.HEVD()),
    ),
)
def test_probes(solver_cls, dense_solver, getkey):
    semidefinite = _is_nystrom(solver_cls)
    tag = lx.positive_semidefinite_tag if semidefinite else lx.hermitian_tag
    matrix = _make_matrix(getkey, semidefinite=semidefinite)
    vector = {"a": jr.normal(getkey(), (2, 4)), "b": [jr.normal(getkey(), (3, 4))]}
    _, unravel = jfu.ravel_pytree(vector)
    operator = lx.FunctionLinearOperator(
        lambda x: unravel(matrix @ jfu.ravel_pytree(x)[0]),
        jax.eval_shape(lambda: vector),
        (lx.MaxRankTag(3), tag),
    )

    def make_probes(test_matrix):
        # The columns of `test_matrix`, in the structure of the operator's input, with
        # one extra trailing axis.
        return jax.vmap(unravel, in_axes=1, out_axes=-1)(test_matrix)

    # The 3 + 10 random vectors that are drawn by default.
    probes = make_probes(jr.normal(jr.key(0), (20, 13)))
    assert probes["a"].shape == (2, 4, 13)
    assert probes["b"][0].shape == (3, 4, 13)
    state = solver_cls().init(operator, {})
    assert eqx.tree_equal(solver_cls(probes=probes).init(operator, {}), state)

    # Fewer probes than the declared rank, but enough for a smaller `target_rank`.
    few = jtu.tree_map(lambda x: x[..., :2], probes)
    with pytest.raises(ValueError, match="There are 2 `probes`, fewer than the 3"):
        solver_cls(probes=few).init(operator, {})
    *_, ranks, _ = solver_cls(target_rank=2, probes=few).init(operator, {})
    assert ranks.value == (0, 2)

    layout = "`probes` should have the structure of"
    for wrong in (
        vector,  # No extra axis.
        jtu.tree_map(lambda x: jnp.moveaxis(x, -1, 0), probes),  # A leading one.
        {"a": probes["a"], "b": [probes["b"][0][..., :12]]},  # Of different sizes.
        (probes["a"], probes["b"][0]),  # A different structure.
    ):
        with pytest.raises(ValueError, match=layout):
            solver_cls(probes=wrong).init(operator, {})
    wrong = jtu.tree_map(lambda x: x.astype(jnp.float32), probes)
    with pytest.raises(ValueError, match="must have the dtype of the operator's input"):
        solver_cls(probes=wrong).init(operator, {})

    # An operator of rank zero needs no probes, as it needs no random vectors.
    tags = (lx.MaxRankTag(0), tag)
    zero = lx.MatrixLinearOperator(jnp.zeros((20, 20)), tags)
    out = lx.linear_solve(zero, jnp.ones(20), solver_cls(probes=jnp.zeros((20, 0))))
    assert jnp.array_equal(out.value, jnp.zeros(20))

    # Under `jit` and `vmap`, as with `key`: different probes, the same solution.
    @jax.jit
    @jax.vmap
    def solve(probes):
        return lx.linear_solve(operator, vector, solver_cls(probes=probes)).value

    test_matrices = jr.normal(getkey(), (2, 20, 13))
    out = solve(jax.vmap(make_probes)(test_matrices))
    expected = lx.linear_solve(operator, vector, dense_solver).value
    for i in range(2):
        out_i = jtu.tree_map(lambda x: x[i], out)
        assert tree_allclose(out_i, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize(
    "solver, dense_solver",
    (
        (lx.RandomisedHEVD(), lx.HEVD()),
        (lx.RandomisedSVD(), lx.SVD()),
        (lx.NystromHEVD(), lx.HEVD()),
    ),
)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_slogdet(solver, dense_solver, dtype, getkey):
    semidefinite = _is_nystrom(solver)
    matrix = _make_matrix(getkey, dtype=dtype, semidefinite=semidefinite)

    @eqx.filter_jit
    def fn(matrix, solver):
        sign, logabsdet = lx.slogdet(
            _make_operator(matrix, semidefinite=semidefinite), solver
        )
        return logabsdet, sign

    value_and_grad = jax.value_and_grad(fn, has_aux=True)
    (out, sign), grad = value_and_grad(matrix, solver)
    (expected, expected_sign), expected_grad = value_and_grad(matrix, dense_solver)
    assert tree_allclose((out, grad), (expected, expected_grad), rtol=1e-10, atol=1e-10)
    # This is NaN for both SVD solvers.
    assert jnp.allclose(sign, expected_sign, equal_nan=True)


@pytest.mark.parametrize(
    "solver_cls", (lx.RandomisedHEVD, lx.RandomisedSVD, lx.NystromHEVD)
)
def test_pytree(solver_cls, getkey):
    u = {"a": jr.normal(getkey(), (2, 4)), "b": [jr.normal(getkey(), (3,))]}
    vector = {"a": jr.normal(getkey(), (2, 4)), "b": [jr.normal(getkey(), (3,))]}
    tags = (lx.MaxRankTag(1),)
    if solver_cls is not lx.RandomisedSVD:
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
@pytest.mark.parametrize("power_iterations", (0, 1))
def test_no_adjoint(fn, power_iterations):
    # These raise different types of error when JAX transposes them.
    x = jnp.arange(5.0)
    operator = lx.FunctionLinearOperator(fn, jax.eval_shape(lambda: x))
    solver = lx.RandomisedSVD(power_iterations=power_iterations)
    with pytest.raises(Exception, match="products with the adjoint"):
        lx.linear_solve(operator, 2 * x, solver)
    # What the error message suggests.
    assert jnp.allclose(lx.linear_solve(operator, 2 * x, lx.SVD()).value, x)
    if fn is _custom_vjp:
        operator = lx.JacobianLinearOperator(lambda x, _: fn(x), x, jac="bwd")
        assert jnp.allclose(lx.linear_solve(operator, 2 * x, solver).value, x)
    # A Hermitian operator is its own adjoint, so this needs no transpose.
    struct = jax.eval_shape(lambda: x)
    operator = lx.FunctionLinearOperator(fn, struct, lx.symmetric_tag)
    solver = lx.RandomisedHEVD(power_iterations=power_iterations)
    assert jnp.allclose(lx.linear_solve(operator, 2 * x, solver).value, x)
