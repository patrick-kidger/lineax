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
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest

from .helpers import tree_allclose


psd = lx.positive_semidefinite_tag
helpers = (lx.nystrom_preconditioner, lx.normal_nystrom_preconditioner)


def _low_rank(getkey, n, rank, dtype=jnp.float64):
    # Hermitian positive semidefinite of rank `rank`, with eigenvalues from 10 to 0.1.
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (n, rank), dtype))
    values = jnp.logspace(1, -1, rank).astype(dtype)
    return (q * values[None, :]) @ q.conj().T


def _full_rank(getkey, n, dtype=jnp.float64):
    # Hermitian positive definite, with eigenvalues from 100 to 1e-4.
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (n, n), dtype))
    values = jnp.logspace(2, -4, n).astype(dtype)
    return (q * values[None, :]) @ q.conj().T


def _kernel(n, key):
    # A squared exponential kernel matrix on random points in 3 dimensions.
    points = jr.normal(key, (n, 3))
    squares = jnp.sum(points**2, axis=1)
    distances = squares[:, None] + squares[None, :] - 2 * points @ points.T
    return jnp.exp(-distances / jnp.median(distances))


def _materialise(helper, operator, solver, shift=None, state=None):
    kwargs = {} if state is None else dict(state=state)
    return helper(operator, solver, shift, **kwargs).as_matrix()


def _formula(matrix, diagonal, solver, sqrt):
    # `D^{-1/2} ((λ_r + 1) U (Λ + I)⁻¹ Uᴴ + (I - U Uᴴ)) D^{-1/2}`, or for `sqrt`, the
    # same with the square roots of the first coefficient and of `(Λ + I)⁻¹`, and
    # without the second `D^{-1/2}`, for the rank-`r` approximation `U Λ Uᴴ` that
    # `solver` computes of `D^{-1/2} A D^{-1/2}`.
    scaling = (1 / jnp.sqrt(diagonal)).astype(matrix.dtype)
    scaled = scaling[:, None] * matrix * scaling[None, :]
    state = solver.init(lx.MatrixLinearOperator(scaled, psd), {})
    (w, u), ranks, _ = state
    _, rank = ranks.value
    w, u = w[:rank], u[:, :rank]
    coefficients = (jnp.min(w) + 1) / (w + 1)
    if sqrt:
        coefficients = jnp.sqrt(coefficients)
    core = (u * coefficients.astype(u.dtype)[None, :]) @ u.conj().T
    core = core + jnp.eye(matrix.shape[0], dtype=u.dtype) - u @ u.conj().T
    out = scaling[:, None] * core
    return out if sqrt else out * scaling[None, :]


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize("sqrt", (False, True))
@pytest.mark.parametrize("full_rank", (False, True))
def test_formula(dtype, sqrt, full_rank, getkey):
    # With a rank below that of `A`. If `A` is tagged full rank, the state of
    # `NystromHEVD` has equal lower and upper rank bounds: the preconditioner must still
    # use a lower bound of 0, or `compute` divides by the zero it stores for `λ_r`.
    matrix = _full_rank(getkey, 50, dtype)
    diagonal = jr.uniform(getkey(), (50,), minval=0.1, maxval=1)
    solver = lx.NystromHEVD(target_rank=10, key=getkey())
    helper = lx.normal_nystrom_preconditioner if sqrt else lx.nystrom_preconditioner
    shift = lx.DiagonalLinearOperator(diagonal.astype(dtype))
    tags = (psd, lx.full_rank_tag) if full_rank else psd
    out = _materialise(helper, lx.MatrixLinearOperator(matrix, tags), solver, shift)
    expected = _formula(matrix, diagonal, solver, sqrt)
    assert tree_allclose(out, expected, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize("uniform", (False, True))
@pytest.mark.parametrize("convert", (False, True))
def test_exact_rank(dtype, uniform, convert, getkey):
    # For `A` of rank `r` and `target_rank=r`, the approximation is exact, so
    # `M (A + D)` has the eigenvalue `λ_r + 1` `r` times, where `λ_r` is the smallest
    # nonzero eigenvalue of `D^{-1/2} A D^{-1/2}`, and 1 otherwise. This holds for the
    # converted state of `A` too, as it is exact as well.
    n, rank = 40, 5
    matrix = _low_rank(getkey, n, rank, dtype)
    operator = lx.MatrixLinearOperator(matrix, psd)
    if uniform:
        diagonal = jnp.full(n, 0.5)
        shift = 0.5
    else:
        diagonal = jr.uniform(getkey(), (n,), minval=0.1, maxval=1)
        shift = lx.DiagonalLinearOperator(diagonal.astype(dtype))
    solver = lx.NystromHEVD(target_rank=rank, key=getkey())
    state = solver.init(operator, {}) if convert else None
    out = _materialise(lx.nystrom_preconditioner, operator, solver, shift, state)
    assert tree_allclose(out, out.conj().T)
    product = out @ (matrix + jnp.diag(diagonal.astype(dtype)))
    eigenvalues = jnp.sort(jnp.linalg.eigvals(product).real)
    scaling = (1 / jnp.sqrt(diagonal)).astype(dtype)
    scaled = scaling[:, None] * matrix * scaling[None, :]
    smallest = jnp.linalg.eigvalsh(scaled)[n - rank]
    expected = jnp.concatenate([jnp.ones(n - rank), jnp.full(rank, smallest + 1)])
    assert tree_allclose(eigenvalues, expected, rtol=1e-6)


@pytest.mark.parametrize("convert", (False, True))
def test_rank_above(convert, getkey):
    # With a rank above that of `A`, the smallest eigenvalue kept is zero, and `M` is
    # `(A + D)⁻¹`. The other eigenvalues kept beyond the rank of `A` are rounding
    # errors, which give `invert` huge values: a positive `rcond` such as the default
    # can then drop the directions with the largest eigenvalues. (With the default
    # `rcond`, this went wrong in 3 of 50 draws, and in 9 of 50 with a converted
    # state.) So check 30 draws.
    n = 40

    def product(key):
        key1, key2, key3 = jr.split(key, 3)
        q, _ = jnp.linalg.qr(jr.normal(key1, (n, 5)))
        matrix = (q * jnp.logspace(1, -1, 5)[None, :]) @ q.T
        diagonal = jr.uniform(key2, (n,), minval=0.1, maxval=1)
        solver = lx.NystromHEVD(target_rank=8, key=key3)
        operator = lx.MatrixLinearOperator(matrix, psd)
        state = solver.init(operator, {}) if convert else None
        shift = lx.DiagonalLinearOperator(diagonal)
        out = _materialise(lx.nystrom_preconditioner, operator, solver, shift, state)
        return out @ (matrix + jnp.diag(diagonal))

    products = jax.vmap(product)(jr.split(getkey(), 30))
    expected = jnp.broadcast_to(jnp.eye(n), products.shape)
    assert tree_allclose(products, expected, atol=1e-8)


@pytest.mark.parametrize("rounding_error", (1.2e-16, 2.2e-16, 3e-16))
def test_rounding_error(rounding_error, getkey):
    # A state of `A = diag(1000, t, 0)` as a conversion can give it, where `t` is a
    # rounding error: `λ_r` is 0, and for the square root, `t` gives `w′ = 2/eps`, so
    # that even `rcond=eps` would drop the direction of 1000.
    a = lx.MatrixLinearOperator(jnp.diag(jnp.array([1000.0, rounding_error, 0])), psd)
    solver = lx.NystromHEVD(target_rank=3, key=getkey())
    _, ranks, packed_structures = solver.init(a, {})
    eigenvalues = jnp.array([1000.0, rounding_error, 0])
    state = ((eigenvalues, jnp.eye(3)), ranks, packed_structures)
    root = _materialise(lx.normal_nystrom_preconditioner, a, solver, 1.0, state)
    out = _materialise(lx.nystrom_preconditioner, a, solver, 1.0, state)
    assert tree_allclose(root, jnp.diag(jnp.array([1001**-0.5, 1, 1])))
    assert tree_allclose(out, jnp.diag(jnp.array([1 / 1001, 1, 1])))


@pytest.mark.parametrize("helper", helpers)
def test_equal_eigenvalues(helper, getkey):
    # All the eigenvalues kept are equal, so that `P⁻¹ = I` and `M = D⁻¹` (or
    # `D^{-1/2}` for the square root): the low-rank term vanishes without NaNs.
    n, rank = 30, 4
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (n, rank)))
    operator = lx.MatrixLinearOperator(3 * q @ q.T, psd)
    solver = lx.NystromHEVD(target_rank=rank, key=getkey())
    out = _materialise(helper, operator, solver, 0.25)
    expected = jnp.eye(n) * (2.0 if helper is lx.normal_nystrom_preconditioner else 4.0)
    assert jnp.all(jnp.isfinite(out))
    assert tree_allclose(out, expected, atol=1e-8)


@pytest.mark.parametrize("helper", helpers)
def test_shift_found(helper, getkey):
    # A shift in the operator gives the same preconditioner as passing it as `shift`.
    n = 30
    a = lx.MatrixLinearOperator(_full_rank(getkey, n), psd)
    diagonal = jr.uniform(getkey(), (n,), minval=0.1, maxval=1)
    d = lx.DiagonalLinearOperator(diagonal)
    identity = lx.IdentityLinearOperator(a.in_structure())
    solver = lx.NystromHEVD(target_rank=8, key=getkey())
    expected = _materialise(helper, a, solver, d)
    for operator in (a + d, d + a, lx.TaggedLinearOperator(a + d, psd)):
        assert tree_allclose(_materialise(helper, operator, solver), expected)
    half = lx.DiagonalLinearOperator(diagonal / 2)
    found = _materialise(helper, (a + half) + half, solver)
    assert tree_allclose(found, expected, rtol=1e-12)
    expected = _materialise(helper, a, solver, 0.3)
    assert tree_allclose(_materialise(helper, a + 0.3 * identity, solver), expected)
    # Scalings are distributed: `2 (A + D)` has the shift `2 D`, and the rescaled
    # operator `(2 D)^{-1/2} 2 A (2 D)^{-1/2}` is the same.
    expected = _materialise(helper, a, solver, d)
    found = _materialise(helper, 2 * (a + d), solver)
    scale = 0.5 if helper is lx.nystrom_preconditioner else 0.5**0.5
    assert tree_allclose(found, scale * expected, rtol=1e-10)


@pytest.mark.parametrize("helper", helpers)
def test_errors(helper, getkey):
    n = 10
    matrix = _full_rank(getkey, n)
    a = lx.MatrixLinearOperator(matrix, psd)
    diagonal = jnp.linspace(0.1, 1, n)
    d = lx.DiagonalLinearOperator(diagonal)
    solver = lx.NystromHEVD(target_rank=3, key=getkey())
    with pytest.raises(ValueError, match="could not find a diagonal"):
        helper(a, solver)
    with pytest.raises(ValueError, match="found only a diagonal"):
        helper(d, solver)
    with pytest.raises(ValueError, match="tagged positive semidefinite"):
        helper(lx.MatrixLinearOperator(matrix), solver, 1.0)
    # The tag describes the sum, not `A`.
    untagged_sum = lx.MatrixLinearOperator(matrix) + d
    with pytest.raises(ValueError, match="tagged positive semidefinite"):
        helper(lx.TaggedLinearOperator(untagged_sum, psd), solver)
    # Under the test suite's jaxtyping/beartype import hook, the annotation itself
    # rejects the call; in a plain run, the isinstance check does. Both raise
    # `TypeError`, with different messages.
    with pytest.raises(TypeError, match="`lineax.NystromHEVD`|Expected type"):
        helper(a, lx.RandomisedHEVD(target_rank=3), 1.0)  # pyright: ignore
    with pytest.raises(ValueError, match="scalar or a diagonal"):
        helper(a, solver, a)
    with pytest.raises(ValueError, match="scalar or a diagonal"):
        helper(a, solver, diagonal)
    with pytest.raises(ValueError, match="same structure"):
        helper(a, solver, lx.DiagonalLinearOperator(jnp.ones(n + 1)))
    shifts = (
        0.0,
        -1.0,
        jnp.nan,
        jnp.inf,
        1.0 + 0.5j,
        jnp.array(1.0 + 0.5j),
        lx.DiagonalLinearOperator(diagonal.at[3].set(0)),
    )
    for shift in shifts:
        with pytest.raises(eqx.EquinoxRuntimeError, match="positive and finite shift"):
            helper(a, solver, shift)
    complex_a = lx.MatrixLinearOperator(matrix.astype(jnp.complex128), psd)
    complex_d = lx.DiagonalLinearOperator(diagonal.astype(jnp.complex128) + 0.1j)
    with pytest.raises(eqx.EquinoxRuntimeError, match="positive and finite shift"):
        helper(complex_a, solver, complex_d)


@pytest.mark.parametrize("helper", helpers)
def test_gradients(helper, getkey):
    # Gradients are stopped with respect to the operator and the shift (with a rank
    # below that of `A`), but not with respect to the vector.
    n = 20
    matrix = _full_rank(getkey, n)
    diagonal = jr.uniform(getkey(), (n,), minval=0.1, maxval=1)
    vector = jr.normal(getkey(), (n,))
    solver = lx.NystromHEVD(target_rank=5, key=getkey())

    def apply(matrix, shift, vector):
        if jnp.ndim(shift) == 1:
            shift = lx.DiagonalLinearOperator(shift)
        operator = lx.MatrixLinearOperator(matrix, psd)
        return jnp.sum(helper(operator, solver, shift).mv(vector))

    grads = jax.grad(apply, argnums=(0, 1, 2))(matrix, diagonal, vector)
    assert tree_allclose(grads[0], jnp.zeros_like(matrix))
    assert tree_allclose(grads[1], jnp.zeros_like(diagonal))
    shift = lx.DiagonalLinearOperator(diagonal)
    out = _materialise(helper, lx.MatrixLinearOperator(matrix, psd), solver, shift)
    assert tree_allclose(grads[2], jnp.sum(out, axis=0))
    scalar_grad = jax.grad(lambda mu: apply(matrix, mu, vector))(0.5)
    assert tree_allclose(scalar_grad, jnp.array(0.0))


def test_no_throw(getkey):
    # The preconditioner doesn't raise an error inside an outer solve that doesn't
    # throw, here with a NaN in the right-hand side.
    n = 20
    a = lx.MatrixLinearOperator(_full_rank(getkey, n), psd)
    solver = lx.NystromHEVD(target_rank=5, key=getkey())
    identity = lx.IdentityLinearOperator(a.in_structure())
    operator = lx.TaggedLinearOperator(a + 0.5 * identity, psd)
    options = {"preconditioner": lx.nystrom_preconditioner(a, solver, 0.5)}
    vector = jnp.ones(n).at[0].set(jnp.nan)
    cg = lx.CG(rtol=1e-8, atol=1e-8)
    solution = lx.linear_solve(operator, vector, cg, options=options, throw=False)
    assert solution.result != lx.RESULTS.successful


def test_converted_state(getkey):
    # For a uniform shift `mu`, the state of `A` converts to that of `A / mu`, which is
    # what is sketched without a state.
    a = lx.MatrixLinearOperator(_full_rank(getkey, 50), psd)
    solver = lx.NystromHEVD(target_rank=10, key=getkey())
    state = solver.init(a, {})
    for mu in (1.0, 1e-2):
        converted = _materialise(lx.nystrom_preconditioner, a, solver, mu, state)
        sketched = _materialise(lx.nystrom_preconditioner, a, solver, mu)
        assert tree_allclose(converted, sketched, rtol=1e-6)


@pytest.mark.parametrize("uniform", (False, True))
def test_pytree(uniform, getkey):
    # The test of `test_exact_rank`, on an operator with two leaves.
    n, rank = 40, 5
    matrix = _low_rank(getkey, n, rank)
    structure = (
        jax.ShapeDtypeStruct((15,), jnp.float64),
        jax.ShapeDtypeStruct((25,), jnp.float64),
    )

    def fn(x):
        y = matrix @ jnp.concatenate(x)
        return y[:15], y[15:]

    operator = lx.FunctionLinearOperator(fn, structure, psd)
    if uniform:
        diagonal = jnp.full(n, 0.5)
        shift = 0.5
    else:
        diagonal = jr.uniform(getkey(), (n,), minval=0.1, maxval=1)
        shift = lx.DiagonalLinearOperator((diagonal[:15], diagonal[15:]))
    solver = lx.NystromHEVD(target_rank=rank, key=getkey())
    preconditioner = lx.nystrom_preconditioner(operator, solver, shift)
    assert preconditioner.in_structure() == structure
    product = preconditioner.as_matrix() @ (matrix + jnp.diag(diagonal))
    eigenvalues = jnp.sort(jnp.linalg.eigvals(product).real)
    scaling = 1 / jnp.sqrt(diagonal)
    scaled = scaling[:, None] * matrix * scaling[None, :]
    smallest = jnp.linalg.eigvalsh(scaled)[n - rank]
    expected = jnp.concatenate([jnp.ones(n - rank), jnp.full(rank, smallest + 1)])
    assert tree_allclose(eigenvalues, expected, rtol=1e-6)


def test_jit_vmap(getkey):
    # One state of `A` serves a batch of shifts, inside `jit` and `vmap`.
    n = 60
    matrix = _full_rank(getkey, n)
    a = lx.MatrixLinearOperator(matrix, psd)
    identity = lx.IdentityLinearOperator(a.in_structure())
    solver = lx.NystromHEVD(target_rank=15, key=getkey())
    state = solver.init(a, {})
    vector = jr.normal(getkey(), (n,))
    cg = lx.CG(rtol=1e-10, atol=1e-10)

    @jax.jit
    @jax.vmap
    def solve(mu):
        operator = lx.TaggedLinearOperator(a + mu * identity, psd)
        preconditioner = lx.nystrom_preconditioner(a, solver, mu, state)
        options = {"preconditioner": preconditioner}
        return lx.linear_solve(operator, vector, cg, options=options).value

    mus = jnp.array([1e-1, 1e-2, 1e-3])
    for mu, out in zip(mus, solve(mus)):
        expected = jnp.linalg.solve(matrix + mu * jnp.eye(n), vector)
        assert tree_allclose(out, expected, rtol=1e-6)
    # And without a state, with the shift found in the operator.
    d = lx.DiagonalLinearOperator(jnp.linspace(0.1, 1, n))
    expected = lx.nystrom_preconditioner(a + d, solver).mv(vector)
    out = eqx.filter_jit(lambda op: lx.nystrom_preconditioner(op, solver).mv(vector))
    assert tree_allclose(out(a + d), expected)


def test_fewer_steps():
    # A kernel matrix plus noise variances from 1e-3 to 1e-1: CG takes 796 steps, and 43
    # to 47 with the preconditioner of rank 50 (over 20 keys).
    n = 500
    matrix = _kernel(n, jr.key(0))
    noise = 10 ** jr.uniform(jr.key(1), (n,), minval=-3, maxval=-1)
    vector = jr.normal(jr.key(2), (n,))
    operator = lx.MatrixLinearOperator(matrix, psd) + lx.DiagonalLinearOperator(noise)
    tagged = lx.TaggedLinearOperator(operator, psd)
    cg = lx.CG(rtol=1e-8, atol=1e-8, max_steps=5000)
    without = lx.linear_solve(tagged, vector, cg)
    solver = lx.NystromHEVD(target_rank=50, key=jr.key(3))
    options = {"preconditioner": lx.nystrom_preconditioner(operator, solver)}
    with_ = lx.linear_solve(tagged, vector, cg, options=options)
    assert 5 * with_.stats["num_steps"] < without.stats["num_steps"]
    expected = jnp.linalg.solve(matrix + jnp.diag(noise), vector)
    assert tree_allclose(with_.value, expected, rtol=1e-6)


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_normal(dtype, getkey):
    # Least squares with a ridge penalty, `B = [X; sqrt(mu) I]`, so that
    # `Bᴴ B = Xᴴ X + mu I`. The square root `S` satisfies `S Sᴴ = M`. For the real
    # problem, CG takes 528 steps, and 154 to 167 with the preconditioner of rank 20
    # (over 20 keys). Its condition number is about 1e6, so the solution is compared
    # with the direct one in norm.
    m, n, mu = 200, 60, 1e-4
    key = jr.key(4) if dtype == jnp.float64 else getkey()
    x = jr.normal(key, (m, n), dtype) * jnp.logspace(0, -3, n).astype(dtype)[None, :]
    y = jr.normal(jr.key(5), (m,), dtype)
    gram = lx.TaggedLinearOperator(
        lx.MatrixLinearOperator(x.conj().T) @ lx.MatrixLinearOperator(x), psd
    )
    solver = lx.NystromHEVD(target_rank=20, key=jr.key(6))
    root = lx.normal_nystrom_preconditioner(gram, solver, mu)
    out = _materialise(lx.nystrom_preconditioner, gram, solver, mu)
    assert tree_allclose(root.as_matrix() @ root.as_matrix().conj().T, out)
    structure = jax.ShapeDtypeStruct((n,), dtype)
    stacked = lx.FunctionLinearOperator(lambda v: (x @ v, mu**0.5 * v), structure)
    rhs = (y, jnp.zeros(n, dtype))
    normal = lx.Normal(lx.CG(rtol=1e-10, atol=1e-10, max_steps=5000))
    without = lx.linear_solve(stacked, rhs, normal)
    with_ = lx.linear_solve(stacked, rhs, normal, options={"preconditioner": root})
    expected = jnp.linalg.solve(
        x.conj().T @ x + mu * jnp.eye(n, dtype=dtype), x.conj().T @ y
    )
    error = jnp.linalg.norm(with_.value - expected) / jnp.linalg.norm(expected)
    assert error < 1e-7
    if dtype == jnp.float64:
        assert 2 * with_.stats["num_steps"] < without.stats["num_steps"]
