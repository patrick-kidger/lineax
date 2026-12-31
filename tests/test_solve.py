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

import math
import re
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import lineax.internal as lxi
import pytest

from .helpers import (
    construct_matrix,
    construct_poisson_matrix,
    construct_singular_matrix,
    solvers,
    solvers_tags_pseudoinverse,
    tree_allclose,
)


def test_gmres_large_dense(getkey):
    if jax.config.jax_enable_x64:  # pyright: ignore
        tol = 1e-10
    else:
        tol = 1e-4
    solver = lx.GMRES(atol=tol, rtol=tol, restart=100)

    matrix = jr.normal(getkey(), (100, 100))
    operator = lx.MatrixLinearOperator(matrix)
    true_x = jr.normal(getkey(), (100,))
    b = matrix @ true_x

    lx_soln = lx.linear_solve(operator, b, solver).value

    assert tree_allclose(lx_soln, true_x, atol=tol, rtol=tol)


@pytest.mark.parametrize(
    "dtype, tol",
    [(jnp.float32, 1e-5), (jnp.float64, 1e-6)],
)
@pytest.mark.parametrize("norm", [lxi.max_norm, lxi.two_norm])
def test_gmres_preconditioned_residual(dtype, tol, norm):
    """Jacobi preconditioning must not relax the original system's tolerance."""
    scale = 1e8
    matrix = scale * jnp.array([[2.0, 1.0], [1.0, 2.0]], dtype=dtype)
    vector = jnp.array([1.0, 2.0], dtype=dtype)
    operator = lx.MatrixLinearOperator(matrix)
    preconditioner = lx.DiagonalLinearOperator(1 / jnp.diag(matrix))
    solver = lx.GMRES(rtol=tol, atol=tol, norm=norm, restart=1, max_steps=100)

    solution = lx.linear_solve(
        operator, vector, solver, options={"preconditioner": preconditioner}
    )

    assert norm(vector - matrix @ solution.value) <= tol + tol * norm(vector)
    assert tree_allclose(
        scale * solution.value,
        jnp.array([0.0, 1.0], dtype=dtype),
        atol=3 * tol,
        rtol=3 * tol,
    )


def test_nontrivial_pytree_operator():
    x = [[1, 5.0], [jnp.array(-2), jnp.array(-2.0)]]
    y = [3, 4]
    struct = jax.eval_shape(lambda: y)
    operator = lx.PyTreeLinearOperator(x, struct)
    out = lx.linear_solve(operator, y).value
    true_out = [jnp.array(-3.25), jnp.array(1.25)]
    assert tree_allclose(out, true_out)


def test_nontrivial_diagonal_operator():
    x = (8.0, jnp.array([1, 2, 3]), {"a": jnp.array([4, 5]), "b": 6})
    y = (4.0, jnp.array([7, 8, 9]), {"a": jnp.array([2, 10]), "b": 12})
    operator = lx.DiagonalLinearOperator(x)
    out = lx.linear_solve(operator, y).value
    true_out = (
        jnp.array(0.5),
        jnp.array([7.0, 4.0, 3.0]),
        {"a": jnp.array([0.5, 2.0]), "b": jnp.array(2.0)},
    )
    assert tree_allclose(out, true_out)


@pytest.mark.parametrize("solver", (lx.LU(), lx.QR(), lx.SVD()))
def test_mixed_dtypes(solver):
    f32 = lambda x: jnp.array(x, dtype=jnp.float32)
    f64 = lambda x: jnp.array(x, dtype=jnp.float64)
    x = [[f32(1), f64(5)], [f32(-2), f64(-2)]]
    y = [f64(3), f64(4)]
    struct = jax.eval_shape(lambda: y)
    operator = lx.PyTreeLinearOperator(x, struct)
    out = lx.linear_solve(operator, y, solver=solver).value
    true_out = [f32(-3.25), f64(1.25)]
    assert tree_allclose(out, true_out)


@pytest.mark.parametrize("solver", (lx.LU(), lx.QR(), lx.SVD()))
def test_mixed_dtypes_complex(solver):
    c64 = lambda x: jnp.array(x, dtype=jnp.complex64)
    c128 = lambda x: jnp.array(x, dtype=jnp.complex128)
    x = [[c64(1), c128(5.0j)], [c64(2.0j), c128(-2)]]
    y = [c128(3), c128(4)]
    struct = jax.eval_shape(lambda: y)
    operator = lx.PyTreeLinearOperator(x, struct)
    out = lx.linear_solve(operator, y, solver=solver).value
    true_out = [c64(-0.75 - 2.5j), c128(0.5 - 0.75j)]
    assert tree_allclose(out, true_out)


@pytest.mark.parametrize("solver", (lx.LU(), lx.QR(), lx.SVD()))
def test_mixed_dtypes_complex_real(solver):
    f64 = lambda x: jnp.array(x, dtype=jnp.float64)
    c128 = lambda x: jnp.array(x, dtype=jnp.complex128)
    x = [[f64(1), c128(-5.0j)], [f64(2.0), c128(-2j)]]
    y = [c128(3), c128(4)]
    struct = jax.eval_shape(lambda: y)
    operator = lx.PyTreeLinearOperator(x, struct)
    with pytest.raises(ValueError, match="all real or all complex"):
        lx.linear_solve(operator, y, solver=solver)


def test_mixed_dtypes_triangular():
    f32 = lambda x: jnp.array(x, dtype=jnp.float32)
    f64 = lambda x: jnp.array(x, dtype=jnp.float64)
    x = [[f32(1), f64(0)], [f32(-2), f64(-2)]]
    y = [f64(3), f64(4)]
    struct = jax.eval_shape(lambda: y)
    operator = lx.PyTreeLinearOperator(x, struct, lx.lower_triangular_tag)
    out = lx.linear_solve(operator, y, solver=lx.Triangular()).value
    true_out = [f32(3), f64(-5)]
    assert tree_allclose(out, true_out)


def test_mixed_dtypes_complex_triangular():
    c64 = lambda x: jnp.array(x, dtype=jnp.complex64)
    c128 = lambda x: jnp.array(x, dtype=jnp.complex128)
    x = [[c64(1), c128(0)], [c64(2.0j), c128(-2)]]
    y = [c128(3), c128(4)]
    struct = jax.eval_shape(lambda: y)
    operator = lx.PyTreeLinearOperator(x, struct, lx.lower_triangular_tag)
    out = lx.linear_solve(operator, y, solver=lx.Triangular()).value
    true_out = [c64(3), c128(-2 + 3.0j)]
    assert tree_allclose(out, true_out)


def test_mixed_dtypes_complex_real_triangular():
    f64 = lambda x: jnp.array(x, dtype=jnp.float64)
    c128 = lambda x: jnp.array(x, dtype=jnp.complex128)
    x = [[f64(1), c128(0)], [f64(2.0), c128(2j)]]
    y = [c128(3), c128(4)]
    struct = jax.eval_shape(lambda: y)
    operator = lx.PyTreeLinearOperator(x, struct, lx.lower_triangular_tag)
    with pytest.raises(ValueError, match="all real or all complex"):
        lx.linear_solve(operator, y, solver=lx.Triangular())


@pytest.mark.parametrize("solver", solvers)
def test_mixed_dtypes_complex_real_diagonal(solver):
    if isinstance(solver, lx.CG | lx.GMRES | lx.BiCGStab):
        # These do not support this.
        return
    diagonal = (jnp.array([2.0]), jnp.array([4.0j]))
    vector = (jnp.array([3.0]), jnp.array([2.0 + 0j]))
    operator = lx.FunctionLinearOperator(
        lambda x: (x[0] * diagonal[0], x[1] * diagonal[1]),
        jax.eval_shape(lambda: vector),
        lx.diagonal_tag,
    )
    if isinstance(solver, lx.Diagonal | lx.AutoLinearSolver | lx.LSMR):
        out = lx.linear_solve(operator, vector, solver=solver).value
        assert tree_allclose(out, (jnp.array([1.5]), jnp.array([-0.5j])))
    else:
        with pytest.raises(ValueError, match="all real or all complex"):
            lx.linear_solve(operator, vector, solver=solver)


@pytest.mark.parametrize("shape", ((4, 4), (6, 4), (3, 4), (2, 6)))
@pytest.mark.parametrize("complex_input", (False, True))
def test_complex_real(complex_input, shape, getkey):
    matrix = jr.normal(getkey(), shape, dtype=jnp.complex128)
    in_size = shape[1]
    vector = jr.normal(getkey(), (shape[0],), dtype=jnp.complex128)
    if complex_input:
        vector = vector.real
        in_structure = jax.ShapeDtypeStruct((in_size,), jnp.complex128)
        operator = lx.FunctionLinearOperator(lambda x: (matrix @ x).real, in_structure)
    else:
        in_structure = jax.ShapeDtypeStruct((in_size,), jnp.float64)
        operator = lx.FunctionLinearOperator(
            lambda x: matrix @ x.astype(jnp.complex128), in_structure
        )

    for solver in (lx.AutoLinearSolver(well_posed=None), lx.QR(), lx.SVD()):
        with pytest.raises(ValueError, match="all real or all complex"):
            lx.linear_solve(operator, vector, solver)
    with pytest.raises(ValueError, match="all real or all complex") as info:
        lx.QR().init(operator, {})

    # Run the code that the error message suggests.
    code = str(info.value).split("```")[1]
    scope: dict[str, Any] = dict(jax=jax, jnp=jnp, lx=lx)
    scope.update(operator=operator, vector=vector)
    exec(code, scope)
    if complex_input:
        real_matrix = jnp.concatenate([matrix.real, -matrix.imag], axis=1)
        expected = jnp.linalg.pinv(real_matrix) @ vector
        expected = jax.lax.complex(expected[:in_size], expected[in_size:])
    else:
        real_matrix = jnp.concatenate([matrix.real, matrix.imag])
        real_vector = jnp.concatenate([vector.real, vector.imag])
        expected = jnp.linalg.pinv(real_matrix) @ real_vector
    assert tree_allclose(scope["solution"], expected)


@pytest.mark.parametrize("shape", ((4, 4), (6, 4), (4, 6), (2, 6), (6, 2)))
@pytest.mark.parametrize("complex_input", (False, True))
@pytest.mark.parametrize("solver", solvers)
def test_complex_real_solvers(solver, complex_input, shape, getkey):
    if isinstance(solver, lx.CG | lx.GMRES | lx.BiCGStab | lx.Diagonal):
        # These need matching input and output structures, or a diagonal operator.
        return
    matrix, t_matrix = jr.normal(getkey(), (2, *shape), dtype=jnp.complex128)
    vector, t_vector = jr.normal(getkey(), (2, shape[0]), dtype=jnp.complex128)
    if complex_input:
        vector, t_vector = vector.real, t_vector.real

    def solve(matrix, vector):
        if complex_input:
            fn = lambda x: (matrix @ x).real
        else:
            fn = lambda x: matrix @ x.astype(jnp.complex128)
        dtype = jnp.complex128 if complex_input else jnp.float64
        operator = lx.FunctionLinearOperator(fn, jax.ShapeDtypeStruct(shape[1:], dtype))
        return lx.linear_solve(operator, vector, solver).value

    def true_solve(matrix, vector):
        if complex_input:
            real_matrix = jnp.concatenate([matrix.real, -matrix.imag], axis=1)
            real, imag = jnp.split(jnp.linalg.pinv(real_matrix) @ vector, 2)
            return jax.lax.complex(real, imag)
        else:
            real_matrix = jnp.concatenate([matrix.real, matrix.imag])
            real_vector = jnp.concatenate([vector.real, vector.imag])
            return jnp.linalg.pinv(real_matrix) @ real_vector

    # `Normal` is supported if the smaller of its two Gram matrices is real. Each
    # complex dimension counts as two real ones.
    rows, cols = shape
    real_gram = rows < 2 * cols if complex_input else 2 * rows >= cols
    if isinstance(solver, lx.LSMR) or (isinstance(solver, lx.Normal) and real_gram):
        primals, tangents = (matrix, vector), (t_matrix, t_vector)
        out = jax.jvp(solve, primals, tangents)
        true_out = jax.jvp(true_solve, primals, tangents)
        assert tree_allclose(out, true_out, rtol=1e-4, atol=1e-4)
    else:
        with pytest.raises(ValueError, match="all real or all complex") as info:
            solve(matrix, vector)
        assert f"`{type(solver).__name__}`" in str(info.value)
        suggestion = "jax.lax.complex" if complex_input else "split(vector)"
        assert suggestion in str(info.value)


@pytest.mark.parametrize("solver", solvers)
def test_real_to_complex_diagonal(solver, getkey):
    if not isinstance(solver, lx.Diagonal | lx.AutoLinearSolver | lx.LSMR | lx.Normal):
        return
    primals = jr.normal(getkey(), (2, 3), dtype=jnp.complex128)
    tangents = jr.normal(getkey(), (2, 3), dtype=jnp.complex128)

    def solve(diagonal, vector):
        structure = jax.ShapeDtypeStruct((3,), jnp.float64)
        operator = lx.FunctionLinearOperator(
            lambda x: diagonal * x.astype(jnp.complex128), structure, lx.diagonal_tag
        )
        return lx.linear_solve(operator, vector, solver).value

    # The least-squares solution for each real entry.
    true_solve = lambda diagonal, vector: (vector / diagonal).real
    out = jax.jvp(solve, tuple(primals), tuple(tangents))
    true_out = jax.jvp(true_solve, tuple(primals), tuple(tangents))
    assert tree_allclose(out, true_out, rtol=1e-4, atol=1e-4)


def test_real_to_complex_normal_slogdet():
    # Its Gram matrix is real, so it has a different determinant.
    matrix = jnp.array([[1, 2j], [3j, 4]], dtype=jnp.complex128)
    operator = lx.FunctionLinearOperator(
        lambda x: matrix @ x.astype(jnp.complex128),
        jax.ShapeDtypeStruct((2,), jnp.float64),
    )
    with pytest.raises(ValueError, match="all real or all complex"):
        lx.slogdet(operator, lx.Normal(lx.Cholesky()))


@pytest.mark.parametrize("tags", ((), lx.unitary_tag))
@pytest.mark.parametrize("solver", solvers)
def test_real_fft(solver, tags, getkey):
    if isinstance(solver, lx.Triangular | lx.Tridiagonal | lx.Diagonal | lx.Circulant):
        return
    # The matrix of this is wide, but it is injective for real inputs. (We do not use
    # `jnp.fft.rfft` here as compiling its transpose may crash with jaxlib 0.10.1.)
    n = 6
    matrix = jnp.fft.fft(jnp.eye(n), axis=0, norm="ortho")[: n // 2 + 1]
    rfft = lx.FunctionLinearOperator(
        lambda x: matrix @ x.astype(jnp.complex128),
        jax.ShapeDtypeStruct((n,), jnp.float64),
        tags,
    )
    gram_matrix = (matrix.conj().T @ matrix).real
    gram = rfft.H @ rfft
    assert lx.max_rank(gram) == n
    assert not lx.is_partial_isometry(gram)
    gram = lx.TaggedLinearOperator(gram, lx.positive_semidefinite_tag)
    x = jr.normal(getkey(), (n,))
    out = lx.linear_solve(gram, gram_matrix @ x, solver).value
    assert tree_allclose(out, x, rtol=1e-4, atol=1e-4)
    if isinstance(solver, lx.LSMR | lx.Normal):
        # Not in the range, so this checks that it uses the pseudoinverse.
        vector = jr.normal(getkey(), (n // 2 + 1,), dtype=jnp.complex128)
        out = lx.linear_solve(rfft, vector, solver).value
        true_out = jnp.fft.irfft(vector, n=n, norm="ortho")
        assert tree_allclose(out, true_out, rtol=1e-4, atol=1e-4)


def test_unitary_real_congruence(getkey):
    # The eigenvalues of a real circulant matrix, scaled so that it is orthogonal.
    n = 6
    eigenvalues = jnp.fft.fft(jr.normal(getkey(), (n,)))
    eigenvalues = eigenvalues / jnp.abs(eigenvalues).astype(jnp.complex128)
    fft = lx.FunctionLinearOperator(
        lambda x: jnp.fft.fft(x, norm="ortho"),
        jax.ShapeDtypeStruct((n,), jnp.float64),
        lx.unitary_tag,
    )
    middle = lx.TaggedLinearOperator(
        lx.DiagonalLinearOperator(eigenvalues), lx.unitary_tag
    )
    operator = fft.H @ middle @ fft
    assert lx.is_unitary(operator)
    assert lx.rank_range(operator) == (n, n)
    x = jr.normal(getkey(), (n,))
    out = lx.linear_solve(operator, operator.mv(x)).value
    assert tree_allclose(out, x)


class _BlockDiagonal(lx.AbstractDirectLinearSolver):
    """A custom solver, for which some blocks may be real and others complex."""

    solver: lx.AbstractDirectLinearSolver = lx.LU()

    def init(self, operator, options):
        def init_block(i):
            zeros = jax.tree.map(jnp.zeros_like, operator.in_structure())
            fn = lambda x: operator.mv((*zeros[:i], x, *zeros[i + 1 :]))[i]
            block = lx.FunctionLinearOperator(fn, operator.in_structure()[i])
            return self.solver.init(block, options)

        return tuple(init_block(i) for i in range(len(operator.in_structure())))

    def compute(self, state, vector, options):
        out = [self.solver.compute(s, v, options)[0] for s, v in zip(state, vector)]
        return tuple(out), lx.RESULTS.successful, {}

    def transpose(self, state, options):
        return tuple(self.solver.transpose(s, options)[0] for s in state), {}

    def conj(self, state, options):
        return tuple(self.solver.conj(s, options)[0] for s in state), {}

    def slogdet(self, state, options):
        raise NotImplementedError

    def slogdet_jvp(self, operator, t_operator, state, options):
        return None

    def assume_full_rank(self):
        return True


@pytest.mark.parametrize("solver", (_BlockDiagonal(), lx.LSMR(1e-13, 1e-13)))
def test_real_and_complex_blocks(solver, getkey):
    def random():
        real = jr.normal(getkey(), (3, 3), dtype=jnp.float64)
        complex = jr.normal(getkey(), (2, 2), dtype=jnp.complex128)
        b = (jr.normal(getkey(), (3,)), jr.normal(getkey(), (2,), dtype=jnp.complex128))
        return (real, complex), b

    def solve(matrices, vector):
        operator = lx.FunctionLinearOperator(
            lambda x: tuple(m @ y for m, y in zip(matrices, x)),
            jax.eval_shape(lambda: vector),
        )
        return lx.linear_solve(operator, vector, solver).value

    def true_solve(matrices, vector):
        return tuple(jnp.linalg.solve(m, v) for m, v in zip(matrices, vector))

    primals, tangents = random(), random()
    out = jax.jvp(solve, primals, tangents)
    true_out = jax.jvp(true_solve, primals, tangents)
    assert tree_allclose(out, true_out)


def test_ad_closure_function_linear_operator(getkey):
    def f(x, z):
        def fn(y):
            return x * y

        op = lx.FunctionLinearOperator(fn, jax.eval_shape(lambda: z))
        sol = lx.linear_solve(op, z).value
        return jnp.sum(sol), sol

    x = jr.normal(getkey(), (3,))
    x = jnp.where(jnp.abs(x) < 1e-6, 0.7, x)
    z = jr.normal(getkey(), (3,))
    grad, sol = jax.grad(f, has_aux=True)(x, z)
    assert tree_allclose(grad, -z / (x**2))
    assert tree_allclose(sol, z / x)


def test_grad_vmap_symbolic_cotangent():
    def f(x):
        return x[0], x[1]

    @jax.vmap
    def to_vmap(x):
        op = lx.FunctionLinearOperator(f, jax.eval_shape(lambda: x))
        sol = lx.linear_solve(op, x)
        return sol.value[0]

    @jax.grad
    def to_grad(x):
        return jnp.sum(to_vmap(x))

    x = (jnp.arange(3.0), jnp.arange(3.0))
    to_grad(x)


@pytest.mark.parametrize(
    "solver",
    (
        lx.CG(0.0, 0.0, max_steps=2),
        lx.Normal(lx.CG(0.0, 0.0, max_steps=2)),
        lx.BiCGStab(0.0, 0.0, max_steps=2),
        lx.GMRES(0.0, 0.0, max_steps=2),
        lx.LSMR(0.0, 0.0, max_steps=2),
    ),
)
def test_iterative_solver_max_steps_only(solver):
    """Iterative solvers should work with max_steps only (no Equinox errors)."""
    SIZE = 100

    poisson_matrix = construct_poisson_matrix(SIZE)
    poisson_operator = lx.MatrixLinearOperator(
        poisson_matrix, tags=(lx.negative_semidefinite_tag, lx.symmetric_tag)
    )
    rhs = jax.random.normal(jax.random.key(0), (SIZE,))

    lx.linear_solve(poisson_operator, rhs, solver)


@pytest.mark.parametrize("perturbation", (0.0, 1e-9))
def test_bicgstab_invariant_subspace_rhs(perturbation):
    """BiCGStab should not produce `nan` when `r0` lies (nearly) in an invariant
    subspace of the operator, so that it converges in fewer steps than the recurrence
    expects and its `alpha`/`omega` divisions would otherwise be `0 / 0`.
    """
    diag = jnp.array([2.0, -3.0, 5.0, 7.0])
    operator = lx.MatrixLinearOperator(jnp.diag(diag))
    # An exact, or nearly exact, eigenvector of the operator.
    vector = jnp.array([1.0, perturbation, 0.0, 0.0])
    sol = lx.linear_solve(
        operator, vector, lx.BiCGStab(rtol=1e-8, atol=1e-8), throw=False
    )
    assert sol.result == lx.RESULTS.successful
    assert tree_allclose(sol.value, vector / diag)


@pytest.mark.parametrize("scale", (1.0, 1e-8, 1e6))
@pytest.mark.parametrize("dtype", (jnp.float32, jnp.complex64))
def test_bicgstab_breakdown_check_x32(dtype, scale):
    """BiCGStab's breakdown checks must not mistake a negative (or complex) `alpha`,
    `omega` or `rho` for a zero one, nor a small-scale `b` for a breakdown. Both are
    routine on indefinite and complex operators, and in single precision.
    """
    with jax.enable_x64(False):
        diag = jnp.array([2, -3, 5, 7], dtype=dtype)
        if jnp.issubdtype(dtype, jnp.complexfloating):
            diag = diag.at[1].set(3j)
        operator = lx.MatrixLinearOperator(jnp.diag(diag))
        vector = scale * jnp.array([1, 1, 0, 0], dtype=dtype)
        sol = lx.linear_solve(
            operator, vector, lx.BiCGStab(rtol=1e-5, atol=0.0), throw=False
        )
        assert sol.result == lx.RESULTS.successful
        assert tree_allclose(sol.value, vector / diag, rtol=1e-5, atol=0.0)


def test_bicgstab_single_precision_success_is_genuine():
    """Through rounding, BiCGStab's recurrence residual drifts from the true residual
    `b - Ay`. At a tolerance close to what single precision can attain, it then claims
    convergence that the true residual does not confirm. A reported success must have
    been checked against the true residual, restarting the recurrence if they disagree.

    Each solve must succeed, and its residual, computed in float64, must be within the
    tolerance up to the rounding error of the float32 `b - Ay` that the solver checks:
    componentwise at most `n * eps * (|b| + |A| |y|)`. This is a bound, not an
    estimate, so it does not depend on the order in which the products are summed.

    On roughly half of these systems (4-6 of the 10, depending on the JAX version), a
    BiCGStab that trusts its recurrence residual returns a solution outside this bound,
    so the restart path is exercised.
    """
    n = 11
    rtol = atol = 2e-6
    key1, key2, key3 = jr.split(jr.key(0), 3)
    # Condition number 30, so that `eps * cond` is close to the tolerance.
    q1, _ = jnp.linalg.qr(jr.normal(key1, (10, n, n)))
    q2, _ = jnp.linalg.qr(jr.normal(key2, (10, n, n)))
    singular_values = jnp.logspace(0, -math.log10(30), n)
    matrices = jnp.einsum("bij,j,bkj->bik", q1, singular_values, q2)
    matrices = matrices.astype(jnp.float32)
    vectors = jr.normal(key3, (10, n), dtype=jnp.float32)
    # Restarts make the step count heavy-tailed: the slowest of these systems takes
    # 110-135 steps (depending on the JAX version), beyond the default of `10 * n`.
    solver = lx.BiCGStab(rtol=rtol, atol=atol, max_steps=40 * n)

    def solve(matrix, vector):
        operator = lx.MatrixLinearOperator(matrix)
        return lx.linear_solve(operator, vector, solver, throw=False)

    sol = jax.vmap(solve)(matrices, vectors)
    assert jnp.all(sol.result == lx.RESULTS.successful)

    eps = float(jnp.finfo(jnp.float32).eps)
    matrices, vectors, values = (
        x.astype(jnp.float64) for x in (matrices, vectors, sol.value)
    )
    residual = vectors - jnp.einsum("bij,bj->bi", matrices, values)
    abs_product = jnp.einsum("bij,bj->bi", jnp.abs(matrices), jnp.abs(values))
    b_scale = atol + rtol * jnp.max(jnp.abs(vectors), axis=1, keepdims=True)
    rounding = n * eps * (jnp.abs(vectors) + abs_product)
    assert jnp.all(jnp.abs(residual) <= b_scale + rounding)


@pytest.mark.parametrize(
    "solver",
    (
        lx.CG(rtol=1e-14, atol=1e-14, max_steps=1000),
        lx.CG(rtol=1e-14, atol=1e-14, max_steps=1000, stabilise_every=None),
    ),
)
def test_unattainable_tolerance_fails(solver):
    """With a tolerance below what floating point can attain (here, the residual of
    even the closest representable solution exceeds it), the solve must fail rather
    than report success, though the solution it returns is still accurate.

    This is also CG's check that a success is genuine: a CG that judges convergence on
    its recurrence residual claims it here, at step ~300, with a true residual ~1e10
    times the tolerance.
    """
    n = 10
    q, _ = jnp.linalg.qr(jr.normal(jr.key(0), (n, n)))
    matrix = (q * jnp.logspace(0, -13, n)[None, :]) @ q.T
    vector = jr.normal(jr.key(1), (n,))
    operator = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
    sol = lx.linear_solve(operator, vector, solver, throw=False)
    assert sol.result == lx.RESULTS.max_steps_reached
    expected = jnp.linalg.solve(matrix, vector)
    assert jnp.linalg.norm(sol.value - expected) <= 1e-2 * jnp.linalg.norm(expected)


@pytest.mark.parametrize("tol", (0.0, 1e-8))
def test_cg_nonfinite_gamma_terminates(tol):
    """Once `gamma` is non-finite CG must stop, even with no tolerance to converge to,
    rather than loop forever without taking a step.
    """
    matrix = jnp.diag(jnp.array([1.0, 0.0]))
    vector = jnp.array([1.0, 1.0])  # Not in the range of `matrix`.
    operator = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
    solver = lx.CG(rtol=tol, atol=tol, max_steps=20)
    sol = lx.linear_solve(operator, vector, solver, throw=False)
    assert sol.result != lx.RESULTS.successful


def test_cg_breakdown_is_not_success():
    """If CG stops early with `gamma = 0` but the residual has not converged (here,
    as it lies in the null space of a singular preconditioner), that is a breakdown.
    """
    operator = lx.MatrixLinearOperator(jnp.eye(2), lx.positive_semidefinite_tag)
    vector = jnp.array([0.0, 1.0])
    preconditioner = lx.MatrixLinearOperator(
        jnp.diag(jnp.array([1.0, 0.0])), lx.positive_semidefinite_tag
    )
    sol = lx.linear_solve(
        operator,
        vector,
        lx.CG(rtol=1e-8, atol=1e-8, max_steps=20),
        options={"preconditioner": preconditioner},
        throw=False,
    )
    assert sol.result == lx.RESULTS.breakdown


def test_cg_stabilisation_does_not_diverge():
    """Replacing CG's updated residual with the true one while keeping the old search
    direction could make it diverge once rounding error dominated: here, previously,
    to a residual of ~1e10 by step 1000. CG now restarts in that case.
    """
    n = 100
    q, _ = jnp.linalg.qr(jr.normal(jr.key(103), (n, n)))
    matrix = ((q * jnp.logspace(0, -3, n)[None, :]) @ q.T).astype(jnp.float32)
    vector = jr.normal(jr.key(9), (n,), dtype=jnp.float32)
    operator = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
    solver = lx.CG(rtol=1e-5, atol=1e-5, max_steps=1000)
    sol = lx.linear_solve(operator, vector, solver, throw=False)
    expected = jnp.linalg.solve(matrix.astype(jnp.float64), vector.astype(jnp.float64))
    error = jnp.linalg.norm(sol.value.astype(jnp.float64) - expected)
    assert error <= 1e-3 * jnp.linalg.norm(expected)


def test_bicgstab_converged_residual_steps_are_genuine():
    """The guards against an exactly-converged residual must not fire merely because
    the residual is within tolerance: `r` routinely meets that a few steps before the
    `y`-space check does, and replacing those steps' `alpha`/`omega` destroys
    convergence (e.g. needing >2x the steps, or hitting `max_steps`).
    """
    n = 20
    for seed in range(8):
        key1, key2 = jr.split(jr.key(seed))
        matrix = jr.normal(key1, (n, n)) + 0.3 * n * jnp.eye(n)
        vector = jr.normal(key2, (n,))
        sol = lx.linear_solve(
            lx.MatrixLinearOperator(matrix),
            vector,
            lx.BiCGStab(rtol=1e-5, atol=0.0),
            throw=False,
        )
        assert sol.result == lx.RESULTS.successful
        assert sol.stats["num_steps"] <= n
        true_value = jnp.linalg.solve(matrix, vector)
        error = jnp.linalg.norm(sol.value - true_value) / jnp.linalg.norm(true_value)
        assert error < 1e-4


def test_solver_init_not_differentiated(getkey):
    """stop_gradient should be applied before solver.init, not after.

    Also checks that dynamic arrays in options don't cause issues.
    """

    class DisallowGradWrapper(lx._solve.AbstractLinearSolver):
        solver: lx._solve.AbstractLinearSolver

        def init(self, operator, options):
            @jax.custom_jvp
            def f(operator, dummy):
                del dummy
                return self.solver.init(operator, options)

            @f.defjvp
            def _(*args):
                raise NotImplementedError("solver.init should not be differentiated")

            return f(operator, options.get("dummy"))

        def compute(self, state, vector, options):
            return self.solver.compute(state, vector, options)

        def transpose(self, state, options):
            return self.solver.transpose(state, options)

        def conj(self, state, options):
            return self.solver.conj(state, options)

        def assume_full_rank(self):
            return self.solver.assume_full_rank()

    m = jax.random.normal(getkey(), (3, 3))
    mt = jax.random.normal(getkey(), (3, 3))
    v = jax.random.normal(getkey(), (3,))
    dummy = jnp.array(1.0)

    def f(m):
        op = lx.MatrixLinearOperator(m)
        return lx.linear_solve(
            op, v, solver=DisallowGradWrapper(lx.QR()), options={"dummy": dummy}
        ).value

    # Differentiating through operator only, but options has a dynamic array.
    # solver.init should not be differentiated through.
    jax.jvp(f, (m,), (mt,))

    _, f_vjp = jax.vjp(f, m)
    f_vjp(v)


def test_nonfinite_input():
    operator = lx.DiagonalLinearOperator((1.0, 1.0))
    vector = (1.0, jnp.inf)
    sol = lx.linear_solve(operator, vector, throw=False)
    assert sol.result == lx.RESULTS.nonfinite_input

    vector = (1.0, jnp.nan)
    sol = lx.linear_solve(operator, vector, throw=False)
    assert sol.result == lx.RESULTS.nonfinite_input

    vector = (jnp.nan, jnp.inf)
    sol = lx.linear_solve(operator, vector, throw=False)
    assert sol.result == lx.RESULTS.nonfinite_input


@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_cholesky_semidefinite_tag_dynamic_sign(getkey, sign):
    """`lx.semidefinite_tag` records that an operator is definite, without pinning
    down its sign -- e.g. because it results from scaling by a traced value of
    unknown sign. `Cholesky` should determine the sign cheaply at trace time (via
    the diagonal entry of largest magnitude) rather than requiring it statically.
    """
    m = jr.normal(getkey(), (5, 5))
    psd = m @ m.T + 5 * jnp.eye(5)  # well-conditioned, strictly positive definite
    operator = lx.MatrixLinearOperator(psd, lx.positive_semidefinite_tag)
    b = jr.normal(getkey(), (5,))

    @jax.jit
    def solve(scalar):
        scaled = operator * scalar
        # The sign is genuinely unknown at trace time...
        assert not lx.is_positive_semidefinite(scaled)
        assert not lx.is_negative_semidefinite(scaled)
        # ...yet `Cholesky` should still accept it, via `is_semidefinite`.
        return lx.linear_solve(scaled, b, solver=lx.Cholesky()).value

    x = solve(jnp.asarray(sign))
    expected = jnp.linalg.solve(sign * psd, b)
    assert tree_allclose(x, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("sign", (1.0, -1.0))
def test_cg_semidefinite_tag_dynamic_sign(getkey, sign):
    """As above, but for `lx.CG`, which accepts the tag without resolving the sign at
    all: its recurrence is invariant under negating the operator and the right hand
    side together, so the same iterates come out either way.
    """
    tol = 1e-10 if jax.config.jax_enable_x64 else 1e-4  # pyright: ignore
    m = jr.normal(getkey(), (5, 5))
    psd = m @ m.T + 5 * jnp.eye(5)  # well-conditioned, strictly positive definite
    operator = lx.MatrixLinearOperator(psd, lx.positive_semidefinite_tag)
    b = jr.normal(getkey(), (5,))
    solver = lx.CG(rtol=tol, atol=tol)

    @jax.jit
    def solve(scalar):
        scaled = operator * scalar
        assert not lx.is_positive_semidefinite(scaled)
        assert not lx.is_negative_semidefinite(scaled)
        return lx.linear_solve(scaled, b, solver=solver).value

    x = solve(jnp.asarray(sign))
    expected = jnp.linalg.solve(sign * psd, b)
    assert tree_allclose(x, expected, atol=1e-4, rtol=1e-4)


def test_cg_is_indifferent_to_the_operator_sign(getkey):
    """`CG` deliberately never resolves which sign a semidefinite operator has, because
    its recurrence is invariant under `(A, b) -> (-A, -b)`: substituting `r -> -r`,
    `p -> -p`, `z -> -z` leaves `gamma`, `beta`, `diff` and every norm in the
    termination check alone, and flips `alpha` and `inner_prod` together.

    Pin that down by *lying* about the sign. A negative semidefinite operator
    mistagged as positive semidefinite must still produce the right answer, in the same
    number of steps -- including with a non-identity preconditioner and a nonzero `y0`,
    which are the parts of the recurrence where a sign could plausibly leak in. If this
    test fails, `CG.init` has grown a dependency on the sign and needs to resolve it.
    """
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-6  # pyright: ignore
    m = jr.normal(getkey(), (6, 6))
    nsd = -(m @ m.T + 3 * jnp.eye(6))  # strictly negative definite
    b = jr.normal(getkey(), (6,))
    expected = jnp.linalg.solve(nsd, b)
    solver = lx.CG(rtol=tol, atol=tol)
    diag = jnp.abs(jr.normal(getkey(), (6,))) + 1.0
    options = (
        {},
        {
            "preconditioner": lx.MatrixLinearOperator(
                jnp.diag(diag), lx.positive_semidefinite_tag
            ),
            "y0": jr.normal(getkey(), (6,)),
        },
    )
    for opts in options:
        truthful = lx.linear_solve(
            lx.MatrixLinearOperator(nsd, lx.negative_semidefinite_tag),
            b,
            solver,
            options=opts,
        )
        # A deliberate lie: `nsd` is *not* positive semidefinite.
        mistagged = lx.linear_solve(
            lx.MatrixLinearOperator(nsd, lx.positive_semidefinite_tag),
            b,
            solver,
            options=opts,
        )
        assert tree_allclose(truthful.value, expected, atol=1e-6, rtol=1e-6)
        assert tree_allclose(mistagged.value, truthful.value)
        assert mistagged.stats["num_steps"] == truthful.stats["num_steps"]


def test_cg_singular_semidefinite_consistent_rhs(getkey):
    """Unlike `Cholesky`, `CG` documents support for a *singular* semidefinite operator
    provided `b` lies in its range: the Krylov space is generated by `r0 = b - A y0`,
    which stays in `range(A)` (as `A` is Hermitian, so `range(A)` is the orthogonal
    complement of `null(A)`). So the iterates never enter the null space and the
    minimum-norm solution comes out.
    """
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-6  # pyright: ignore
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (6, 6)))
    # Rank 4 of 6: two exactly-zero eigenvalues, so `null(A)` is `q[:, :2]`.
    eigvals = jnp.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    matrix = (q * eigvals[None, :]) @ q.T
    matrix = (matrix + matrix.T) / 2
    b = q[:, 2:] @ jr.normal(getkey(), (4,))  # consistent: `b` in `range(A)`

    for tag in (lx.positive_semidefinite_tag, lx.semidefinite_tag):
        operator = lx.MatrixLinearOperator(matrix, tag)
        sol = lx.linear_solve(operator, b, lx.CG(rtol=tol, atol=tol), throw=False)
        assert sol.result == lx.RESULTS.successful
        assert tree_allclose(matrix @ sol.value, b, atol=1e-6, rtol=1e-6)
        # Minimum-norm: no component in the null space.
        assert tree_allclose(q[:, :2].T @ sol.value, jnp.zeros(2), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("solver", (lx.Cholesky(), lx.CG(rtol=1e-10, atol=1e-10)))
def test_semidefinite_tag_dynamic_sign_batched(getkey, solver):
    """`Cholesky`'s sign-selecting `jnp.where` must batch correctly under `vmap` -- in
    particular when different batch elements resolve to *different* signs, not just a
    sign-uniform batch. `CG` is included as a control: it does not resolve the sign at
    all, so it must be indifferent to the mix.
    """
    m = jr.normal(getkey(), (5, 5))
    psd = m @ m.T + 5 * jnp.eye(5)
    operator = lx.MatrixLinearOperator(psd, lx.positive_semidefinite_tag)
    b = jr.normal(getkey(), (5,))
    signs = jnp.array([2.0, -3.0, -1.5, 0.5])  # mixed signs within one batch

    def solve(scalar):
        return lx.linear_solve(operator * scalar, b, solver=solver).value

    batched = jax.jit(jax.vmap(solve))(signs)
    expected = jax.vmap(lambda s: jnp.linalg.solve(s * psd, b))(signs)
    assert tree_allclose(batched, expected, atol=1e-4, rtol=1e-4)


def test_gmres_wide_dynamic_range_rhs():
    # Regression test for the iterative breakdown caused by elementwise tolerances
    # (#230). Well-conditioned, consistent system with a wide-dynamic-range RHS: with
    # the scalar stopping rule `norm(r) <= atol + rtol * norm(b)` this converges even
    # at a tolerance near the round-off floor, whereas the old per-component rule
    # `|r_i| <= atol + rtol * |b_i|` spuriously reported breakdown.
    A = jnp.array([[1.0, 0.5, 0.3], [0.2, 2.0, 0.7], [0.6, 0.1, 1.5]])
    b = jnp.array([1e8, 1.0, 1.0])
    operator = lx.MatrixLinearOperator(A)
    sol = lx.linear_solve(operator, b, lx.GMRES(rtol=1e-12, atol=1e-12), throw=False)
    assert sol.result == lx.RESULTS.successful
    assert tree_allclose(sol.value, jnp.linalg.solve(A, b))


@pytest.mark.parametrize(
    "dtype,small,tol", ((jnp.float32, 1e-3, 1e-5), (jnp.float64, 1e-8, 1e-9))
)
def test_gmres_breakdown_with_converged_residual_is_success(dtype, small, tol):
    """The Krylov space of `diag(1, small)` is exhausted after two steps (a breakdown),
    but rounding leaves the residual above the tolerance. The next restart reduces it
    to within the tolerance, with a correction to `y` of about `cond * eps` relative to
    `y`, which is more than `rtol`. The solve has converged, and must not report a
    breakdown merely because that last correction was not small.
    """
    matrix = jnp.diag(jnp.array([1.0, small], dtype=dtype))
    vector = jnp.array([1.0, 2.0], dtype=dtype)
    operator = lx.MatrixLinearOperator(matrix)
    sol = lx.linear_solve(operator, vector, lx.GMRES(rtol=tol, atol=tol), throw=False)
    assert sol.result == lx.RESULTS.successful
    expected = jnp.array([1.0, 2.0 / small], dtype=dtype)
    assert tree_allclose(sol.value, expected, rtol=10 * tol, atol=0.0)


def test_gmres_breakdown_with_unconverged_residual_is_breakdown():
    """If the residual has not converged, a breakdown is still reported: here the
    residual lies in the null space of a singular preconditioner.
    """
    operator = lx.MatrixLinearOperator(jnp.eye(2))
    vector = jnp.array([0.0, 1.0])
    preconditioner = lx.MatrixLinearOperator(jnp.diag(jnp.array([1.0, 0.0])))
    sol = lx.linear_solve(
        operator,
        vector,
        lx.GMRES(rtol=1e-8, atol=1e-8),
        options={"preconditioner": preconditioner},
        throw=False,
    )
    assert sol.result == lx.RESULTS.breakdown


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize(
    "shape,well_posed",
    [((5, 5), True), ((5, 5), None), ((6, 3), False), ((3, 6), None)],
)
def test_partial_isometry_fast_path(shape, well_posed, dtype, getkey):
    m, n = shape
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (max(m, n), min(m, n)), dtype=dtype))
    matrix = q if m >= n else q.T
    solver = lx.AutoLinearSolver(well_posed=well_posed)
    # A solver that assumes full rank only takes the fast path if the operator is
    # known to be full rank.
    tag = lx.unitary_tag if solver.assume_full_rank() else lx.partial_isometry_tag
    operator = lx.MatrixLinearOperator(matrix, tag)
    b = jr.normal(getkey(), (m,), dtype=dtype)
    solution = lx.linear_solve(operator, b, solver)
    expected = jnp.linalg.lstsq(matrix, b)[0]
    assert tree_allclose(solution.value, expected)
    assert tree_allclose(lx.invert(operator, solver).mv(b), expected)


@pytest.mark.parametrize(
    "solver",
    [
        lx.AutoLinearSolver(well_posed=True),
        lx.AutoLinearSolver(well_posed=False),
        lx.LU(),
        lx.QR(),
        lx.SVD(),
        lx.GMRES(rtol=1e-6, atol=1e-6),
        lx.BiCGStab(rtol=1e-6, atol=1e-6),
    ],
)
def test_partial_isometry_fast_path_any_solver(solver, getkey):
    # The tag is taken on trust, so tagging a matrix that is *not* a partial isometry
    # exposes which path ran: every solver applies `A^H` -- exactly, even an iterative
    # one with a loose tolerance. (A solver that assumes full rank needs to know that
    # the operator is full rank too.)
    matrix = jr.normal(getkey(), (4, 4))
    tag = lx.unitary_tag if solver.assume_full_rank() else lx.partial_isometry_tag
    operator = lx.MatrixLinearOperator(matrix, tag)
    b = jr.normal(getkey(), (4,))
    # (Far tighter than the iterative solvers' tolerance.)
    out = lx.linear_solve(operator, b, solver).value
    assert tree_allclose(out, matrix.T @ b, rtol=1e-12, atol=1e-12)


def test_partial_isometry_fast_path_keeps_static_checks(getkey):
    # A solver still rejects what it would have rejected anyway.
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (5, 3)))
    tall = lx.MatrixLinearOperator(q, lx.partial_isometry_tag)
    with pytest.raises(ValueError, match="non-square"):
        lx.linear_solve(tall, jnp.zeros(5))
    with pytest.raises(ValueError, match="square"):
        lx.linear_solve(tall, jnp.zeros(5), lx.LU())
    for solver in (lx.QR(), lx.SVD(), lx.AutoLinearSolver(well_posed=False)):
        out = lx.linear_solve(tall, q[:, 0], solver)
        assert tree_allclose(out.value, jnp.eye(3)[0])

    square, _ = jnp.linalg.qr(jr.normal(getkey(), (4, 4)))
    orthogonal = lx.MatrixLinearOperator(square, lx.partial_isometry_tag)
    with pytest.raises(ValueError, match="definite"):
        lx.linear_solve(orthogonal, jnp.zeros(4), lx.Cholesky())
    with pytest.raises(ValueError, match="triangular"):
        lx.linear_solve(orthogonal, jnp.zeros(4), lx.Triangular())

    projector = lx.MatrixLinearOperator(
        q @ q.T, (lx.partial_isometry_tag, lx.RankTag(3))
    )
    with pytest.raises(ValueError, match="rank at most 3"):
        lx.linear_solve(projector, jnp.zeros(5))
    out = lx.linear_solve(projector, q[:, 0], lx.AutoLinearSolver(well_posed=False))
    assert tree_allclose(out.value, q[:, 0])


def test_partial_isometry_fast_path_jvp(getkey):
    # Along a curve of orthogonal matrices `Q(t) = Q0 expm(t Ω)`, which respects the
    # tag, differentiating the fast path `Q^T b` matches differentiating `Q^{-1} b`.
    q0, _ = jnp.linalg.qr(jr.normal(getkey(), (4, 4)))
    w = jr.normal(getkey(), (4, 4))
    omega = w - w.T
    b = jr.normal(getkey(), (4,))

    def curve(t):
        return q0 @ jax.scipy.linalg.expm(t * omega)

    def fast(t):
        operator = lx.MatrixLinearOperator(curve(t), lx.unitary_tag)
        return lx.linear_solve(operator, b).value

    def reference(t):
        return jnp.linalg.solve(curve(t), b)

    t, dt = jnp.asarray(0.3), jnp.asarray(1.0)
    out, t_out = jax.jvp(fast, (t,), (dt,))
    ref, t_ref = jax.jvp(reference, (t,), (dt,))
    assert tree_allclose(out, ref)
    assert tree_allclose(t_out, t_ref)


@pytest.mark.parametrize("hermitian", (False, True))
def test_partial_isometry_fast_path_untransposable(hermitian, getkey):
    # A `lax.while_loop` with a dynamic trip count is linear and can be applied and
    # materialised, but not transposed. A non-Hermitian operator then falls back to
    # the solver, where applying `A^H` would fail; a Hermitian one is its own adjoint,
    # so still takes the fast path.
    if hermitian:
        u = jr.normal(getkey(), (4,))
        u = u / jnp.linalg.norm(u)
        matrix = jnp.eye(4) - 2 * jnp.outer(u, u)
        tags = (lx.unitary_tag, lx.symmetric_tag)
    else:
        matrix, _ = jnp.linalg.qr(jr.normal(getkey(), (4, 4)))
        tags = lx.partial_isometry_tag

    def apply(v):
        def body(carry):
            i, x = carry
            return i + 1, matrix @ x

        return jax.lax.while_loop(lambda c: c[0] < jnp.asarray(1), body, (0, v))[1]

    struct = jax.ShapeDtypeStruct((4,), jnp.float64)
    operator = lx.FunctionLinearOperator(apply, struct, tags)
    with pytest.raises(ValueError, match="Reverse-mode"):
        jax.linear_transpose(apply, struct)(jnp.zeros(4))
    b = jr.normal(getkey(), (4,))
    assert tree_allclose(lx.linear_solve(operator, b).value, matrix.T @ b)
    assert tree_allclose(lx.invert(operator).mv(b), matrix.T @ b)


@pytest.mark.parametrize(
    "operations",
    (
        (),
        ("conj",),
        ("transpose",),
        ("transpose", "conj"),
        ("conj", "transpose"),
        ("conj", "conj"),
    ),
)
@pytest.mark.parametrize("jit", (False, True))
@pytest.mark.parametrize(
    "solver,tags,pseudoinverse,singular,dtype",
    [
        (solver, tags, pseudo, singular, dtype)
        for solver, tags, pseudo in solvers_tags_pseudoinverse
        for singular in ((False, True) if pseudo else (False,))
        for dtype in (jnp.float64, jnp.complex128)
    ]
    + [(lx.LU(), (), False, False, dtype) for dtype in (jnp.float32, jnp.complex64)],
)
def test_conjugated_state(
    getkey, dtype, operations, jit, solver, tags, pseudoinverse, singular
):
    make_matrix = construct_singular_matrix if singular else construct_matrix
    (matrix,) = make_matrix(getkey, solver, tags, dtype=dtype)
    operator = lx.MatrixLinearOperator(matrix, tags)
    options = {}
    state = solver.init(operator, options)
    for operation in operations:
        if operation == "conj":
            state, options = solver.conj(state, options)
            matrix = matrix.conj()
        else:
            state, options = solver.transpose(state, options)
            matrix = matrix.T
    rhs = jnp.arange(1, matrix.shape[0] + 1).astype(dtype)
    compute = lambda rhs: solver.compute(state, rhs, options)[0]
    if jit:
        compute = jax.jit(compute)
    actual = compute(rhs)
    expected = (
        (jnp.linalg.pinv(matrix) @ rhs)
        if pseudoinverse
        else jnp.linalg.solve(matrix, rhs)
    )
    if jnp.finfo(dtype).bits == 32:
        # In single precision, scale `atol` by the size of the solution: a solve's error
        # is relative to that (of order `cond * eps * max|x|`), so a small entry beside
        # large ones cannot meet an elementwise tolerance. Over 10000 draws of each of
        # float32 and complex64 the worst error was ~1.2e-5 of `max|x|`.
        atol = 5e-5 * float(jnp.max(jnp.abs(expected)))
    else:
        atol = 1e-5
    assert tree_allclose(actual, expected, rtol=1e-4, atol=atol)


@pytest.mark.parametrize("solver_cls", (lx.CG, lx.BiCGStab, lx.GMRES))
@pytest.mark.parametrize("preconditioned", (False, True))
def test_iterative_final_step_convergence(solver_cls, preconditioned):
    # Converging on the last allowed step is a success; one step fewer is not.
    matrix = jnp.array([[4.0, 1.0, 0.25], [1.0, 3.0, 0.5], [0.25, 0.5, 2.0]])
    rhs = jnp.array([0.5, -0.8, 1.3])
    operator = lx.MatrixLinearOperator(matrix, tags=lx.positive_semidefinite_tag)
    options = {}
    if preconditioned:
        options["preconditioner"] = lx.MatrixLinearOperator(
            jnp.diag(1 / jnp.diag(matrix)), tags=lx.positive_semidefinite_tag
        )
    tol = 1e-10

    def solve(max_steps):
        solver = solver_cls(rtol=tol, atol=tol, max_steps=max_steps)
        return lx.linear_solve(operator, rhs, solver, options=options, throw=False)

    generous = solve(32)
    assert generous.result == lx.RESULTS.successful
    steps = int(generous.stats["num_steps"])
    assert steps > 1

    exact_budget = solve(steps)
    assert exact_budget.stats["num_steps"] == steps
    assert exact_budget.result == lx.RESULTS.successful
    assert tree_allclose(exact_budget.value, jnp.linalg.solve(matrix, rhs))

    short_budget = solve(steps - 1)
    assert short_budget.result == lx.RESULTS.max_steps_reached


@pytest.mark.parametrize("solver_cls", (lx.CG, lx.BiCGStab))
def test_iterative_final_step_exact_residual(solver_cls):
    # A single large step that zeroes the residual stops the recurrence before the
    # increment can be confirmed small; this must still count as convergence.
    matrix = 2 * jnp.eye(2)
    rhs = jnp.array([2.0, 4.0])
    operator = lx.MatrixLinearOperator(matrix, tags=lx.positive_semidefinite_tag)
    solver = solver_cls(rtol=1e-6, atol=1e-6, max_steps=1)
    solution = lx.linear_solve(operator, rhs, solver, throw=False)
    assert solution.stats["num_steps"] == 1
    assert solution.result == lx.RESULTS.successful
    assert tree_allclose(solution.value, jnp.array([1.0, 2.0]))


@pytest.mark.parametrize("solver_cls", (lx.CG, lx.BiCGStab, lx.GMRES, lx.LSMR))
@pytest.mark.parametrize(
    "dtype, tol, scale",
    [
        (jnp.float32, 1e-4, 1e-8),
        (jnp.float32, 1e-4, 1e8),
        (jnp.float64, 1e-10, 1e-20),
        (jnp.float64, 1e-10, 1e20),
    ],
)
def test_iterative_operator_scale_invariance(solver_cls, dtype, tol, scale):
    # Rescaling a well-conditioned operator must not change the outcome: no breakdown
    # or condition-number check may compare quantities of different units, and no
    # tolerance may be met trivially because the operator is small.
    n = 10
    matrix = 4 * jnp.eye(n) - jnp.eye(n, k=1) - jnp.eye(n, k=-1)
    rhs = jnp.linspace(1.0, 2.0, n)
    expected = jnp.linalg.solve(matrix, rhs) / scale
    operator = lx.MatrixLinearOperator(
        (scale * matrix).astype(dtype), lx.positive_semidefinite_tag
    )
    solver = solver_cls(rtol=tol, atol=tol)
    solution = lx.linear_solve(operator, rhs.astype(dtype), solver, throw=False)
    assert solution.result == lx.RESULTS.successful
    value = solution.value.astype(jnp.float64)
    rel_err = jnp.linalg.norm(value - expected) / jnp.linalg.norm(expected)
    assert rel_err < 1e3 * tol


def test_cg_large_single_precision():
    # CG's breakdown guard must not scale with the problem size: it used to compare
    # `<p, Ap>` against `100 * rcond * <r, z>` with `rcond ∝ eps * size`, which rejects
    # the very first step of a 100x100 float32 Poisson problem as a breakdown.
    n = 100

    def mv(u):
        up = jnp.pad(u, 1)
        return 4 * u - up[:-2, 1:-1] - up[2:, 1:-1] - up[1:-1, :-2] - up[1:-1, 2:]

    structure = jax.ShapeDtypeStruct((n, n), jnp.float32)
    operator = lx.FunctionLinearOperator(mv, structure, lx.positive_semidefinite_tag)
    rhs = jnp.ones((n, n), jnp.float32)
    solution = lx.linear_solve(operator, rhs, lx.CG(rtol=1e-2, atol=0.0), throw=False)
    assert solution.result == lx.RESULTS.successful
    assert jnp.max(jnp.abs(rhs - mv(solution.value))) < 2e-2


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
@pytest.mark.parametrize("shape", ((3, 3), (5, 3), (3, 5)))
def test_qr_batched(shape, dtype, getkey):
    m, n = shape
    solver = lx.QR()
    matrices = jr.normal(getkey(), (2, m, n), dtype)
    vectors = jr.normal(getkey(), (2, 7, m), dtype)

    def solve(matrix, vector):
        operator = lx.MatrixLinearOperator(matrix)
        return lx.linear_solve(operator, vector, solver).value

    solve_vectors = jax.vmap(solve, (None, 0))
    pinvs = jnp.linalg.pinv(matrices)
    # Batch over the vectors, over the vectors twice, over both, and over the matrices.
    out = solve_vectors(matrices[0], vectors[0])
    assert tree_allclose(out, vectors[0] @ pinvs[0].T)
    out = jax.vmap(solve_vectors, (None, 0))(matrices[0], vectors)
    assert tree_allclose(out, vectors @ pinvs[0].T)
    out = jax.vmap(solve_vectors)(matrices, vectors)
    assert tree_allclose(out, vectors @ pinvs.mT)
    solve_matrices = jax.vmap(solve, (0, None))
    out = solve_matrices(matrices, vectors[0, 0])
    assert tree_allclose(out, pinvs @ vectors[0, 0])
    # Over both separately, with the vectors on the outside.
    out = jax.vmap(solve_matrices, (None, 0), 1)(matrices, vectors[0])
    assert tree_allclose(out, vectors[0] @ pinvs.mT)

    # The factorisation should not be broadcast against the vectors, in either order.
    init = lambda matrix: solver.init(lx.MatrixLinearOperator(matrix), {})
    compute = lambda state, vector: solver.compute(state, vector, {})[0]
    states = eqx.filter_vmap(init)(matrices)
    over_vectors = lambda fn: eqx.filter_vmap(fn, in_axes=(None, 0))
    over_states = lambda fn: eqx.filter_vmap(fn, in_axes=(eqx.if_array(0), None))
    for fn, state in (
        (over_vectors(compute), init(matrices[0])),
        (over_vectors(over_states(compute)), states),
        (over_states(over_vectors(compute)), states),
    ):
        jaxpr = str(jax.make_jaxpr(lambda x: fn(state, x))(vectors[0]))
        assert "ormqr" in jaxpr
        assert re.search(rf"\[7,(2,)?{max(m, n)},{min(m, n)}\]", jaxpr) is None


@pytest.mark.parametrize("max_steps", (None, 500))
def test_bicgstab_poor_y0_is_not_false_success(max_steps):
    # The residual becomes negligible compared to that of `y0`, which stops the solve,
    # but is still far larger than `vector`.
    diag = jnp.linspace(1, 3, 10, dtype=jnp.float32)
    operator = lx.DiagonalLinearOperator(diag)
    vector = jnp.ones(10, dtype=jnp.float32)
    y0 = jnp.linspace(1e8, 2e8, 10, dtype=jnp.float32)
    solver = lx.BiCGStab(rtol=1e-4, atol=1e-4, max_steps=max_steps)
    sol = lx.linear_solve(operator, vector, solver, options={"y0": y0}, throw=False)
    residual = jnp.max(jnp.abs(vector - diag * sol.value))
    if sol.result == lx.RESULTS.successful:
        assert residual <= 1e-3
    else:
        assert sol.result == lx.RESULTS.stagnation


@pytest.mark.parametrize("wrt", ("matrix", "vector"))
def test_derivative_error_message(wrt):
    solver = lx.CG(rtol=1e-6, atol=1e-6, max_steps=2)
    matrix = jnp.diag(jnp.arange(1.0, 11.0))
    vector = jnp.ones(10)

    def solve(matrix, vector, throw=False):
        operator = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        return lx.linear_solve(operator, vector, solver, throw=throw).value

    if wrt == "matrix":
        fn, primal = lambda x: solve(x, vector), matrix
    else:
        fn, primal = lambda x: solve(matrix, x), vector
    jvp = eqx.filter_jit(lambda x: jax.jvp(fn, (x,), (jnp.ones_like(x),)))
    grad = eqx.filter_jit(jax.grad(lambda x: jnp.sum(fn(x))))

    fn(primal)  # no error
    for derivative, which in ((jvp, "A^+ v"), (grad, "(A^T)^+ g")):
        with pytest.raises(Exception, match="maximum number of solver steps") as info:
            derivative(primal)
        assert f"The solve that failed was:\n\n`{which}`" in str(info.value)
    with pytest.raises(Exception, match="maximum number of solver steps") as info:
        solve(matrix, vector, throw=True)
    assert "The solve that failed was" not in str(info.value)
