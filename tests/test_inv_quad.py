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

import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import jax.random as jr
import jaxtyping
import lineax as lx
import pytest

from .helpers import (
    construct_matrix,
    construct_singular_matrix,
    finite_difference_jvp,
    make_function_operator,
    make_matrix_operator,
    make_trivial_pytree_operator,
    tol,
    tree_allclose,
)


_full_rank_solvers_tags = [
    (lx.Cholesky(), lx.positive_semidefinite_tag),
    (lx.Cholesky(), lx.negative_semidefinite_tag),
    (lx.Cholesky(), lx.semidefinite_tag),
    (lx.Diagonal(), (lx.diagonal_tag, lx.hermitian_tag)),
    (lx.Circulant(rcond=1e-10), (lx.circulant_tag, lx.hermitian_tag)),
    (lx.HEVD(), lx.positive_semidefinite_tag),
    (lx.HEVD(), lx.negative_semidefinite_tag),
    (lx.HEVD(), lx.hermitian_tag),
    (lx.CG(rtol=tol, atol=tol), lx.positive_semidefinite_tag),
    (lx.LU(), lx.hermitian_tag),
    (lx.QR(), lx.hermitian_tag),
    (lx.SVD(), lx.hermitian_tag),
    (lx.AutoLinearSolver(well_posed=True), lx.hermitian_tag),
    (lx.AutoLinearSolver(well_posed=False), lx.hermitian_tag),
]

# Solvers that return the pseudoinverse solution for a singular operator.
_singular_solvers_tags = [
    (lx.Diagonal(), (lx.diagonal_tag, lx.hermitian_tag)),
    (lx.Circulant(rcond=1e-10), (lx.circulant_tag, lx.hermitian_tag)),
    (lx.HEVD(), lx.positive_semidefinite_tag),
    (lx.HEVD(), lx.hermitian_tag),
    (lx.SVD(), lx.hermitian_tag),
    (lx.AutoLinearSolver(well_posed=False), lx.hermitian_tag),
]

_make_operators = [
    make_matrix_operator,
    make_trivial_pytree_operator,
    make_function_operator,
]


def _construct_singular(getkey, tags, num, dtype):
    # Any of `HEVD`, `Diagonal` or `Circulant` makes `construct_singular_matrix` zero a
    # mode of a square matrix, rather than trim it to a non-square (and so
    # non-Hermitian) one. Its tangents keep the rank constant; symmetrising them keeps
    # them Hermitian (as tangents inherit their primal's tags) and rank-preserving, as
    # `T + Tᴴ` vanishes on the null space wherever `T` does.
    matrix, *tangents = construct_singular_matrix(
        getkey, lx.HEVD(), tags, num=num, dtype=dtype
    )
    return matrix, *((t + t.conj().T) / 2 for t in tangents)


def _reference(matrix, vector):
    return jnp.vdot(vector, jnp.linalg.pinv(matrix) @ vector).real


def _form(make_operator, getkey, solver, tags):
    def fn(matrix, vector):
        operator = make_operator(getkey, matrix, tags)
        return lx.inv_quad(operator, vector, solver)

    return fn


@pytest.mark.parametrize("make_operator", _make_operators)
@pytest.mark.parametrize("solver, tags", _full_rank_solvers_tags)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_value(getkey, make_operator, solver, tags, dtype):
    (matrix,) = construct_matrix(getkey, solver, tags, dtype=dtype)
    vector = jr.normal(getkey(), (matrix.shape[0],), dtype=dtype)
    out = _form(make_operator, getkey, solver, tags)(matrix, vector)
    assert out.dtype == jnp.float64
    assert tree_allclose(out, _reference(matrix, vector))


@pytest.mark.parametrize("make_operator", _make_operators)
@pytest.mark.parametrize("solver, tags", _singular_solvers_tags)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_value_singular(getkey, make_operator, solver, tags, dtype):
    (matrix,) = _construct_singular(getkey, tags, 1, dtype)
    vector = jr.normal(getkey(), (matrix.shape[0],), dtype=dtype)
    # Ensure that the vector has a sizeable component outside the range of the operator.
    residual = vector - matrix @ jnp.linalg.pinv(matrix) @ vector
    vector = vector + residual / jnp.linalg.norm(residual).astype(dtype)
    out = _form(make_operator, getkey, solver, tags)(matrix, vector)
    assert tree_allclose(out, _reference(matrix, vector))


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_unit_diagonal(dtype):
    vector = jnp.arange(1, 4).astype(dtype)
    operator = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((3,), dtype))
    for solver in (lx.Diagonal(), lx.AutoLinearSolver(well_posed=True)):
        out = lx.inv_quad(operator, vector, solver)
        assert tree_allclose(out, jnp.array(14.0))


def test_pytree_vector(getkey):
    # Two independent draws: from a single call, the second would be a tangent.
    (a,) = construct_matrix(getkey, lx.Cholesky(), lx.positive_semidefinite_tag)
    (b,) = construct_matrix(getkey, lx.Cholesky(), lx.positive_semidefinite_tag)
    matrix = {
        "a": {"a": a, "b": jnp.zeros((3, 2))},
        "b": {"a": jnp.zeros((2, 3)), "b": b[:2, :2]},
    }
    struct = {
        "a": jax.ShapeDtypeStruct((3,), jnp.float64),
        "b": jax.ShapeDtypeStruct((2,), jnp.float64),
    }
    operator = lx.PyTreeLinearOperator(matrix, struct, lx.positive_semidefinite_tag)
    vector = {"a": jr.normal(getkey(), (3,)), "b": jr.normal(getkey(), (2,))}
    out = lx.inv_quad(operator, vector)
    flat = jnp.concatenate([vector["a"], vector["b"]])
    assert tree_allclose(out, _reference(operator.as_matrix(), flat))


def test_state(getkey):
    solver = lx.Cholesky()
    (matrix,) = construct_matrix(getkey, solver, lx.positive_semidefinite_tag)
    operator = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
    state = solver.init(operator, {})
    vector = jr.normal(getkey(), (3,))
    out = lx.inv_quad(operator, vector, solver, state=state)
    assert tree_allclose(out, _reference(matrix, vector))


def test_partial_isometry(getkey):
    # An orthogonal projector: `A⁺ = A`, so the form is `||Ax||²`.
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (4, 2)))
    projector = q @ q.T
    tags = (lx.positive_semidefinite_tag, lx.partial_isometry_tag)
    vector = jr.normal(getkey(), (4,))

    def fn(vector):
        operator = lx.MatrixLinearOperator(projector, tags)
        return lx.inv_quad(operator, vector, lx.HEVD())

    assert tree_allclose(fn(vector), jnp.sum((projector @ vector) ** 2))
    assert tree_allclose(jax.grad(fn)(vector), 2 * projector @ vector)


def _check_jvp(fn, primals, tangents):
    out, t_out = jax.jvp(fn, primals, tangents)
    expected_out, expected_t_out = finite_difference_jvp(fn, primals, tangents)
    assert tree_allclose(out, expected_out)
    assert tree_allclose(t_out, expected_t_out, rtol=1e-3, atol=1e-5)


def _check_singular_jvp(fn, primals, tangents, reference=None):
    # A singular draw's tangent keeps the rank constant only to first order, so a
    # finite difference along it can cross a rank change. Compare against the JVP of
    # the `pinv` reference instead, as `test_jvp.py` does.
    out, t_out = jax.jvp(fn, primals, tangents)
    if reference is None:
        reference = _reference
    expected_out, expected_t_out = jax.jvp(reference, primals, tangents)
    assert tree_allclose(out, expected_out)
    assert tree_allclose(t_out, expected_t_out)


@pytest.mark.parametrize("wrt", ("vector", "operator", "both"))
@pytest.mark.parametrize("make_operator", _make_operators)
@pytest.mark.parametrize("solver, tags", _full_rank_solvers_tags)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_jvp(getkey, wrt, make_operator, solver, tags, dtype):
    matrix, t_matrix = construct_matrix(getkey, solver, tags, num=2, dtype=dtype)
    vector = jr.normal(getkey(), (matrix.shape[0],), dtype=dtype)
    t_vector = jr.normal(getkey(), (matrix.shape[0],), dtype=dtype)
    if wrt == "vector":
        t_matrix = jnp.zeros_like(t_matrix)
    elif wrt == "operator":
        t_vector = jnp.zeros_like(t_vector)
    fn = _form(make_operator, getkey, solver, tags)
    _check_jvp(fn, (matrix, vector), (t_matrix, t_vector))


@pytest.mark.parametrize("wrt", ("vector", "operator", "both"))
@pytest.mark.parametrize("make_operator", _make_operators)
@pytest.mark.parametrize("solver, tags", _singular_solvers_tags)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_jvp_singular(getkey, wrt, make_operator, solver, tags, dtype):
    matrix, t_matrix = _construct_singular(getkey, tags, 2, dtype)
    vector = jr.normal(getkey(), (matrix.shape[0],), dtype=dtype)
    t_vector = jr.normal(getkey(), (matrix.shape[0],), dtype=dtype)
    if wrt == "vector":
        t_matrix = jnp.zeros_like(t_matrix)
    elif wrt == "operator":
        t_vector = jnp.zeros_like(t_vector)
    fn = _form(make_operator, getkey, solver, tags)
    _check_singular_jvp(fn, (matrix, vector), (t_matrix, t_vector))


def test_jvp_operator_only(getkey):
    # Differentiating only the operator leaves the vector's tangent symbolically zero.
    solver = lx.HEVD()
    matrix, t_matrix = _construct_singular(getkey, lx.hermitian_tag, 2, jnp.float64)
    vector = jr.normal(getkey(), (matrix.shape[0],))
    fn = lambda m: _form(make_matrix_operator, getkey, solver, lx.hermitian_tag)(
        m, vector
    )
    reference = lambda m: _reference(m, vector)
    _check_singular_jvp(fn, (matrix,), (t_matrix,), reference)


@pytest.mark.parametrize(
    "solver", (lx.CG(tol, tol), lx.GMRES(tol, tol), lx.Normal(lx.CG(tol, tol)))
)
@pytest.mark.parametrize("closure", (False, True))
def test_preconditioner_from_differentiated_operator(solver, closure, getkey):
    """As the test of the same name for `linear_solve`: a preconditioner built from the
    operator being differentiated is not itself differentiated through."""
    n = 5
    base = jr.normal(getkey(), (n, n))
    base = base.T @ base
    vector = jr.normal(getkey(), (n,))
    theta = 1 + jr.uniform(getkey(), (n,))

    def fn(theta):
        matrix = base + jnp.diag(theta)
        operator = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        inv_diag = 1 / theta
        if closure:
            # The arrays are closed over, rather than being fields of the operator.
            preconditioner = lx.FunctionLinearOperator(
                lambda v: inv_diag * v,
                operator.in_structure(),
                lx.positive_semidefinite_tag,
            )
        else:
            preconditioner = lx.MatrixLinearOperator(
                jnp.diag(inv_diag), lx.positive_semidefinite_tag
            )
        options = {"preconditioner": preconditioner}
        return lx.inv_quad(operator, vector, solver, options=options)

    expected = jax.grad(lambda t: _reference(base + jnp.diag(t), vector))(theta)
    for jac in (jax.jacfwd, jax.jacrev):
        assert tree_allclose(jac(fn)(theta), expected, atol=tol, rtol=tol)


def test_initial_guess_from_differentiated_operator():
    """Only the preconditioner has its gradient stopped, as for `linear_solve`."""
    matrix = jnp.array([[2.0, 1.0], [1.0, 3.0]])
    vector = jnp.array([1.0, 2.0])

    def fn(theta):
        operator = lx.MatrixLinearOperator(matrix * theta, lx.symmetric_tag)
        options = {"y0": theta * vector}
        return lx.inv_quad(operator, vector, lx.LSMR(tol, tol), options=options)

    with pytest.raises(RuntimeError, match="cannot be autodifferentiated"):
        jax.grad(fn)(2.0)


def _singular_family(getkey, dtype, size=4):
    """A Hermitian `A(θ) = V diag(d(θ)) Vᴴ` whose zero eigenvalue stays zero for all θ,
    so that its rank is constant to every order, and a vector `x(θ)` with a component
    in the null space of `A(θ)`."""
    v, _ = jnp.linalg.qr(jr.normal(getkey(), (size, size), dtype=dtype))
    d0 = jnp.array([2.0, -1.5, 0.7, 0.0])
    d1 = jnp.array([0.3, 0.5, -0.2, 0.0])
    x0 = jr.normal(getkey(), (size,), dtype=dtype)
    x1 = jr.normal(getkey(), (size,), dtype=dtype)

    def build(theta):
        d = (d0 + theta * d1 + 0.1 * theta**2 * d1).astype(dtype)
        matrix = (v * d[None, :]) @ v.conj().T
        theta = theta.astype(dtype)
        vector = x0 + theta * x1 + theta**2 * x0
        return matrix, vector

    return build


def _full_rank_family(getkey, dtype, size=3):
    # Two independent positive definite draws, so that `a + s b` stays positive
    # definite for `s >= 0`. (From a single call, the second would be a tangent.)
    (a,) = construct_matrix(
        getkey, lx.Cholesky(), lx.positive_semidefinite_tag, dtype=dtype
    )
    (b,) = construct_matrix(
        getkey, lx.Cholesky(), lx.positive_semidefinite_tag, dtype=dtype
    )
    x0 = jr.normal(getkey(), (size,), dtype=dtype)
    x1 = jr.normal(getkey(), (size,), dtype=dtype)

    def build(theta):
        theta = theta.astype(dtype)
        matrix = a + (theta + theta**2) * b
        vector = x0 + theta * x1 + theta**2 * x0
        return matrix, vector

    return build


_family_cases = [
    (_full_rank_family, lx.Cholesky(), lx.positive_semidefinite_tag),
    (_full_rank_family, lx.HEVD(), lx.positive_semidefinite_tag),
    (_full_rank_family, lx.LU(), lx.hermitian_tag),
    (_full_rank_family, lx.CG(rtol=tol, atol=tol), lx.positive_semidefinite_tag),
    (_singular_family, lx.HEVD(), lx.hermitian_tag),
    (_singular_family, lx.SVD(), lx.hermitian_tag),
]


def _inv_quad_or_reference(matrix, vectors, solver, tags):
    # With `solver=None`, this is the dense reference instead. The derivative tests
    # differentiate both in the same way, so that the expected values are exact up to
    # rounding. (A finite difference is not: its truncation and rounding errors, and
    # the solver's own tolerance divided by the step, can exceed the tolerance.)
    if solver is None:
        if vectors.ndim == 1:
            return _reference(matrix, vectors)
        return _reference_matrix(matrix, vectors)
    return lx.inv_quad(lx.MatrixLinearOperator(matrix, tags), vectors, solver)


def _scalar_fn(build, tags):
    def fn(solver, theta):
        matrix, vector = build(theta)
        return _inv_quad_or_reference(matrix, vector, solver, tags)

    return fn


@pytest.mark.parametrize("family, solver, tags", _family_cases)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_grad(getkey, family, solver, tags, dtype):
    fn = _scalar_fn(family(getkey, dtype), tags)
    theta = jnp.array(0.3)
    grad = jax.grad(ft.partial(fn, solver))(theta)
    assert tree_allclose(grad, jax.grad(ft.partial(fn, None))(theta))


def _scalar_matrix_fn(getkey, build, tags, dtype):
    # A matrix of vectors whose first column varies with `θ`, reduced to a real scalar
    # with weights that are not symmetric, so that every entry of `XᴴA⁺X` contributes.
    size = build(jnp.array(0.0))[1].shape[0]
    fixed = jr.normal(getkey(), (size, 2), dtype=dtype)
    weights = jr.normal(getkey(), (3, 3), dtype=dtype)

    def fn(solver, theta):
        matrix, vector = build(theta)
        vectors = jnp.concatenate([vector[:, None], fixed], axis=1)
        out = _inv_quad_or_reference(matrix, vectors, solver, tags)
        return jnp.sum(weights * out).real

    return fn


@pytest.mark.parametrize("columns", (False, True))
@pytest.mark.parametrize("family, solver, tags", _family_cases)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_second_order(getkey, columns, family, solver, tags, dtype):
    build = family(getkey, dtype)
    if columns:
        make_fn = _scalar_matrix_fn(getkey, build, tags, dtype)
    else:
        make_fn = _scalar_fn(build, tags)
    fn = ft.partial(make_fn, solver)
    theta = jnp.array(0.3)
    one = jnp.array(1.0)
    jvp_fn = lambda t: jax.jvp(fn, (t,), (one,))[1]
    _, jvp_jvp = jax.jvp(jvp_fn, (theta,), (one,))  # forward-over-forward
    hessian = jax.hessian(fn)(theta)  # forward-over-reverse
    grad_grad = jax.grad(jax.grad(fn))(theta)  # reverse-over-reverse
    expected = jax.hessian(ft.partial(make_fn, None))(theta)
    assert tree_allclose(jvp_jvp, expected)
    assert tree_allclose(hessian, expected)
    assert tree_allclose(grad_grad, expected)


@pytest.mark.parametrize("solver, tags", _full_rank_solvers_tags)
def test_vmap(getkey, solver, tags):
    # Two independent draws: from a single call, the second would be a tangent.
    (matrix,) = construct_matrix(getkey, solver, tags)
    (matrix2,) = construct_matrix(getkey, solver, tags)
    vectors = jr.normal(getkey(), (4, matrix.shape[0]))
    matrices = jnp.stack([matrix, matrix2])
    fn = _form(make_matrix_operator, getkey, solver, tags)

    out = jax.vmap(fn, in_axes=(None, 0))(matrix, vectors)
    expected = jnp.stack([_reference(matrix, v) for v in vectors])
    assert tree_allclose(out, expected)

    out = jax.vmap(fn, in_axes=(0, None))(matrices, vectors[0])
    expected = jnp.stack([_reference(m, vectors[0]) for m in matrices])
    assert tree_allclose(out, expected)

    out = jax.vmap(jax.grad(fn), in_axes=(0, None))(matrices, vectors[0])
    expected = jnp.stack([jax.grad(fn)(m, vectors[0]) for m in matrices])
    assert tree_allclose(out, expected)


def test_jit(getkey):
    solver = lx.HEVD()
    (matrix,) = _construct_singular(getkey, lx.hermitian_tag, 1, jnp.float64)
    vector = jr.normal(getkey(), (matrix.shape[0],))
    fn = jax.jit(_form(make_matrix_operator, getkey, solver, lx.hermitian_tag))
    assert tree_allclose(fn(matrix, vector), _reference(matrix, vector))


def test_non_hermitian_raises(getkey):
    operator = lx.MatrixLinearOperator(jr.normal(getkey(), (3, 3)))
    with pytest.raises(ValueError, match="Hermitian"):
        lx.inv_quad(operator, jnp.ones(3), lx.LU())


@pytest.mark.parametrize(
    "solver",
    (
        lx.RandomisedHEVD(target_rank=2),
        lx.RandomisedSVD(target_rank=2),
        lx.Normal(lx.RandomisedHEVD(target_rank=2)),
    ),
)
def test_truncated_derivative_raises(getkey, solver):
    # As for `linear_solve`: the rule does not hold for a lower-rank approximation.
    factor = jr.normal(getkey(), (5, 5))
    matrix = factor @ factor.T
    vector = jr.normal(getkey(), (5,))

    def fn(matrix, vector):
        operator = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        return lx.inv_quad(operator, vector, solver)

    with pytest.raises(NotImplementedError, match="target_rank"):
        jax.jvp(lambda m: fn(m, vector), (matrix,), (matrix,))
    # It is still differentiable with respect to the vector, in which it is quadratic.
    out, t_out = jax.jvp(lambda v: fn(matrix, v), (vector,), (vector,))
    assert tree_allclose(t_out, 2 * out)


def test_raw_array_raises():
    # Under the test suite's runtime typechecking this is caught by the annotation.
    with pytest.raises((ValueError, jaxtyping.TypeCheckError)):
        lx.inv_quad(jnp.eye(3), jnp.ones(3))  # pyright: ignore


def test_mismatched_structure_raises(getkey):
    operator = lx.MatrixLinearOperator(jnp.eye(3), lx.positive_semidefinite_tag)
    with pytest.raises(ValueError, match="structure"):
        lx.inv_quad(operator, jnp.ones(4), lx.Cholesky())


def test_rank_compat_raises():
    operator = lx.MatrixLinearOperator(
        jnp.diag(jnp.array([1.0, 1.0, 0.0])), (lx.hermitian_tag, lx.MaxRankTag(2))
    )
    with pytest.raises(ValueError, match="full rank"):
        lx.inv_quad(operator, jnp.ones(3), lx.LU())


def _count_solves(jaxpr):
    count = 0
    for eqn in jaxpr.eqns:
        # Under `vmap`, Equinox wraps the primitive as `vprim[prim=linear_solve]`.
        prim = eqn.params.get("prim", eqn.primitive)
        count += getattr(prim, "name", None) == "linear_solve"
        for param in eqn.params.values():
            for sub in param if isinstance(param, (list, tuple)) else (param,):
                # A `ClosedJaxpr` is matched by its `.jaxpr`, as newer JAX no longer
                # exports it from `jax.extend.core`.
                if isinstance(sub, jax_core.Jaxpr):
                    count += _count_solves(sub)
                elif isinstance(getattr(sub, "jaxpr", None), jax_core.Jaxpr):
                    count += _count_solves(sub.jaxpr)
    return count


@pytest.mark.parametrize("solver", (lx.HEVD(), lx.SVD()))
def test_full_rank_tag_jvp(getkey, solver):
    # Declared full rank, a rank-deficient-capable solver skips the correction: the
    # result is unchanged, with one solve fewer.
    matrix, t_matrix = construct_matrix(getkey, solver, lx.hermitian_tag, num=2)
    vector = jr.normal(getkey(), (matrix.shape[0],))

    def jvp(tags):
        def fn(m):
            operator = lx.MatrixLinearOperator(m, (lx.hermitian_tag, *tags))
            return lx.inv_quad(operator, vector, solver)

        return lambda m, t: jax.jvp(fn, (m,), (t,))

    plain, tagged = jvp(()), jvp((lx.RankTag(matrix.shape[0]),))
    assert tree_allclose(plain(matrix, t_matrix), tagged(matrix, t_matrix))
    num_plain = _count_solves(jax.make_jaxpr(plain)(matrix, t_matrix).jaxpr)
    num_tagged = _count_solves(jax.make_jaxpr(tagged)(matrix, t_matrix).jaxpr)
    assert num_tagged == num_plain - 1


#
# A matrix `X` of vectors (one per column): `XᴴA⁺X`.
#


def _reference_matrix(matrix, vectors):
    return vectors.conj().T @ jnp.linalg.pinv(matrix) @ vectors


@pytest.mark.parametrize("make_operator", _make_operators)
@pytest.mark.parametrize("solver, tags", _full_rank_solvers_tags)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_matrix_value(getkey, make_operator, solver, tags, dtype):
    (matrix,) = construct_matrix(getkey, solver, tags, dtype=dtype)
    vectors = jr.normal(getkey(), (matrix.shape[0], 4), dtype=dtype)
    fn = _form(make_operator, getkey, solver, tags)
    out = fn(matrix, vectors)
    assert out.shape == (4, 4)
    assert out.dtype == dtype
    assert tree_allclose(out, _reference_matrix(matrix, vectors))
    # The diagonal is what `jax.vmap` over the columns gives.
    diagonal = jax.vmap(fn, in_axes=(None, 1))(matrix, vectors)
    assert tree_allclose(jnp.diagonal(out).real, diagonal)


@pytest.mark.parametrize("make_operator", _make_operators)
@pytest.mark.parametrize("solver, tags", _singular_solvers_tags)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_matrix_value_singular(getkey, make_operator, solver, tags, dtype):
    (matrix,) = _construct_singular(getkey, tags, 1, dtype)
    vectors = jr.normal(getkey(), (matrix.shape[0], 4), dtype=dtype)
    out = _form(make_operator, getkey, solver, tags)(matrix, vectors)
    assert tree_allclose(out, _reference_matrix(matrix, vectors))


@pytest.mark.parametrize("wrt", ("vector", "operator", "both"))
@pytest.mark.parametrize("solver, tags", _full_rank_solvers_tags)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_matrix_jvp(getkey, wrt, solver, tags, dtype):
    matrix, t_matrix = construct_matrix(getkey, solver, tags, num=2, dtype=dtype)
    vectors = jr.normal(getkey(), (matrix.shape[0], 4), dtype=dtype)
    t_vectors = jr.normal(getkey(), (matrix.shape[0], 4), dtype=dtype)
    if wrt == "vector":
        t_matrix = jnp.zeros_like(t_matrix)
    elif wrt == "operator":
        t_vectors = jnp.zeros_like(t_vectors)
    fn = _form(make_matrix_operator, getkey, solver, tags)
    _check_jvp(fn, (matrix, vectors), (t_matrix, t_vectors))


@pytest.mark.parametrize("wrt", ("vector", "operator", "both"))
@pytest.mark.parametrize("solver, tags", _singular_solvers_tags)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_matrix_jvp_singular(getkey, wrt, solver, tags, dtype):
    matrix, t_matrix = _construct_singular(getkey, tags, 2, dtype)
    vectors = jr.normal(getkey(), (matrix.shape[0], 4), dtype=dtype)
    t_vectors = jr.normal(getkey(), (matrix.shape[0], 4), dtype=dtype)
    if wrt == "vector":
        t_matrix = jnp.zeros_like(t_matrix)
    elif wrt == "operator":
        t_vectors = jnp.zeros_like(t_vectors)
    fn = _form(make_matrix_operator, getkey, solver, tags)
    _check_singular_jvp(fn, (matrix, vectors), (t_matrix, t_vectors), _reference_matrix)


@pytest.mark.parametrize("family, solver, tags", _family_cases)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_matrix_grad(getkey, family, solver, tags, dtype):
    build = family(getkey, dtype)
    x2 = jr.normal(getkey(), (build(jnp.array(0.0))[1].shape[0],), dtype=dtype)
    weights = jr.normal(getkey(), (2, 2), dtype=dtype)

    def fn(solver, theta):
        matrix, vector = build(theta)
        vectors = jnp.stack([vector, x2], axis=-1)
        out = _inv_quad_or_reference(matrix, vectors, solver, tags)
        return jnp.sum(weights * out).real

    theta = jnp.array(0.3)
    grad = jax.grad(ft.partial(fn, solver))(theta)
    assert tree_allclose(grad, jax.grad(ft.partial(fn, None))(theta))


def test_matrix_pytree_vector(getkey):
    (a,) = construct_matrix(getkey, lx.Cholesky(), lx.positive_semidefinite_tag)
    (b,) = construct_matrix(getkey, lx.Cholesky(), lx.positive_semidefinite_tag)
    matrix = {
        "a": {"a": a, "b": jnp.zeros((3, 2))},
        "b": {"a": jnp.zeros((2, 3)), "b": b[:2, :2]},
    }
    struct = {
        "a": jax.ShapeDtypeStruct((3,), jnp.float64),
        "b": jax.ShapeDtypeStruct((2,), jnp.float64),
    }
    operator = lx.PyTreeLinearOperator(matrix, struct, lx.positive_semidefinite_tag)
    vectors = {"a": jr.normal(getkey(), (3, 4)), "b": jr.normal(getkey(), (2, 4))}
    out = lx.inv_quad(operator, vectors)
    flat = jnp.concatenate([vectors["a"], vectors["b"]])
    assert tree_allclose(out, _reference_matrix(operator.as_matrix(), flat))


def test_matrix_partial_isometry(getkey):
    q, _ = jnp.linalg.qr(jr.normal(getkey(), (4, 2)))
    projector = q @ q.T
    tags = (lx.positive_semidefinite_tag, lx.partial_isometry_tag)
    operator = lx.MatrixLinearOperator(projector, tags)
    vectors = jr.normal(getkey(), (4, 3))
    out = lx.inv_quad(operator, vectors, lx.HEVD())
    assert tree_allclose(out, vectors.T @ projector @ vectors)


def test_matrix_vmap(getkey):
    solver = lx.Cholesky()
    tags = lx.positive_semidefinite_tag
    (matrix,) = construct_matrix(getkey, solver, tags)
    vectors = jr.normal(getkey(), (2, matrix.shape[0], 4))
    fn = _form(make_matrix_operator, getkey, solver, tags)
    out = jax.vmap(fn, in_axes=(None, 0))(matrix, vectors)
    expected = jnp.stack([_reference_matrix(matrix, v) for v in vectors])
    assert tree_allclose(out, expected)


@pytest.mark.parametrize("tag", (lx.diagonal_tag, lx.tridiagonal_tag))
def test_matrix_structured_num_products(tag, getkey):
    # The derivative extracts the structure of the operator, rather than using a product
    # with its tangent for each of the vectors.
    num_products = 0

    def count(_):
        nonlocal num_products
        num_products += 1

    def fn(diag, x):
        # This is called for each element of a batch, as it depends on `x`.
        jax.debug.callback(count, x)
        return diag * x

    def form(diag, vectors):
        struct = jax.ShapeDtypeStruct((6,), jnp.float64)
        tags = (tag, lx.positive_semidefinite_tag)
        operator = lx.FunctionLinearOperator(lambda x: fn(diag, x), struct, tags)
        return lx.inv_quad(operator, vectors)

    diag = jr.uniform(getkey(), (6,), jnp.float64, 1, 2)
    vectors = jr.normal(getkey(), (6, 20), jnp.float64)
    out, t_out = jax.jvp(lambda diag: form(diag, vectors), (diag,), (diag,))
    jax.effects_barrier()
    # Three each for the solve and the derivative.
    assert 0 < num_products <= 6
    true_out = vectors.T @ (vectors / diag[:, None])
    assert tree_allclose(out, true_out)
    assert tree_allclose(t_out, -true_out)


def test_matrix_one_solve_per_vector(getkey):
    # The `k` solves are a single batched `linear_solve`, not `k²`.
    solver = lx.Cholesky()
    tags = lx.positive_semidefinite_tag
    (matrix,) = construct_matrix(getkey, solver, tags)
    vectors = jr.normal(getkey(), (matrix.shape[0], 4))
    fn = _form(make_matrix_operator, getkey, solver, tags)
    jaxpr = jax.make_jaxpr(fn)(matrix, vectors).jaxpr
    assert _count_solves(jaxpr) == 1


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_matrix_empty(dtype):
    operator = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((3,), dtype))
    out = lx.inv_quad(operator, jnp.ones((3, 0), dtype))
    assert out.shape == (0, 0)
    assert out.dtype == dtype


@pytest.mark.parametrize(
    "vector",
    (
        jnp.ones((3, 4, 2)),  # two extra axes
        jnp.ones((4, 3)),  # extra axis first
        {"a": jnp.ones((3, 4)), "b": jnp.ones(2)},  # one leaf without the extra axis
        {"a": jnp.ones((3, 4)), "b": jnp.ones((2, 5))},  # different numbers of columns
    ),
)
def test_matrix_bad_shape_raises(vector):
    if isinstance(vector, dict):
        struct = {
            "a": jax.ShapeDtypeStruct((3,), jnp.float64),
            "b": jax.ShapeDtypeStruct((2,), jnp.float64),
        }
        operator = lx.IdentityLinearOperator(struct)
    else:
        operator = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((3,), jnp.float64))
    with pytest.raises(ValueError, match="structure"):
        lx.inv_quad(operator, vector)
