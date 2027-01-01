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
    construct_matrix,
    construct_singular_matrix,
    finite_difference_jvp,
    has_tag,
    make_jac_operator,
    make_matrix_operator,
    solvers_tags_pseudoinverse,
    tree_allclose,
)


@pytest.mark.parametrize("make_operator", (make_matrix_operator, make_jac_operator))
@pytest.mark.parametrize("solver, tags, pseudoinverse", solvers_tags_pseudoinverse)
@pytest.mark.parametrize("use_state", (True, False))
@pytest.mark.parametrize(
    "make_matrix",
    (
        construct_matrix,
        construct_singular_matrix,
    ),
)
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_jvp(
    getkey, solver, tags, pseudoinverse, make_operator, use_state, make_matrix, dtype
):
    t_tags = (None,) * len(tags) if isinstance(tags, tuple) else None

    if (make_matrix is construct_matrix) or pseudoinverse:
        matrix, t_matrix = make_matrix(getkey, solver, tags, num=2, dtype=dtype)

        out_size, _ = matrix.shape
        vec = jr.normal(getkey(), (out_size,), dtype=dtype)
        t_vec = jr.normal(getkey(), (out_size,), dtype=dtype)

        make_op = ft.partial(make_operator, getkey)
        operator, t_operator = eqx.filter_jvp(
            make_op, (matrix, tags), (t_matrix, t_tags)
        )

        if use_state:
            state = solver.init(operator, options={})
            linear_solve = ft.partial(lx.linear_solve, state=state)
        else:
            linear_solve = lx.linear_solve

        solve_vec_only = lambda v: linear_solve(operator, v, solver).value
        solve_op_only = lambda op: linear_solve(op, vec, solver).value
        solve_op_vec = lambda op, v: linear_solve(op, v, solver).value

        vec_out, t_vec_out = eqx.filter_jvp(solve_vec_only, (vec,), (t_vec,))
        op_out, t_op_out = eqx.filter_jvp(solve_op_only, (operator,), (t_operator,))
        op_vec_out, t_op_vec_out = eqx.filter_jvp(
            solve_op_vec,
            (operator, vec),
            (t_operator, t_vec),
        )
        # As in `test_vmap_jvp`: `lstsq` is only needed where the pseudoinverse
        # differs from the inverse -- singular or non-square draws, both of which come
        # from `construct_singular_matrix`. On square full-rank matrices `solve`
        # agrees on the primal while being better conditioned on the tangent --
        # `lstsq` is SVD-based, so its derivative is ill-defined when singular values
        # coincide, as they always do for a real circulant matrix. Singular circulants
        # force the finite-difference fallback for the same reason.
        if pseudoinverse and make_matrix is construct_singular_matrix:
            reference = jnp.linalg.lstsq
            force_fd = has_tag(tags, lx.circulant_tag)
        else:
            reference = lambda a, b: (jnp.linalg.solve(a, b),)
            force_fd = False

        (expected_op_out, *_), (t_expected_op_out, *_) = eqx.filter_jvp(
            lambda op: reference(op, vec),  # pyright: ignore
            (matrix,),
            (t_matrix,),
        )
        (expected_op_vec_out, *_), (t_expected_op_vec_out, *_) = eqx.filter_jvp(
            reference,
            (matrix, vec),
            (t_matrix, t_vec),  # pyright: ignore
        )

        # Work around JAX issue #14868 (and coincident circulant singular values).
        if force_fd or jnp.any(jnp.isnan(t_expected_op_out)):
            _, (t_expected_op_out, *_) = finite_difference_jvp(
                lambda op: reference(op, vec),  # pyright: ignore
                (matrix,),
                (t_matrix,),
            )
        if force_fd or jnp.any(jnp.isnan(t_expected_op_vec_out)):
            _, (t_expected_op_vec_out, *_) = finite_difference_jvp(
                reference,
                (matrix, vec),
                (t_matrix, t_vec),  # pyright: ignore
            )

        pinv_matrix = jnp.linalg.pinv(matrix)  # pyright: ignore
        expected_vec_out = pinv_matrix @ vec
        assert tree_allclose(vec_out, expected_vec_out)
        assert tree_allclose(op_out, expected_op_out)
        assert tree_allclose(op_vec_out, expected_op_vec_out)

        t_expected_vec_out = pinv_matrix @ t_vec
        assert tree_allclose(matrix @ t_vec_out, matrix @ t_expected_vec_out, rtol=1e-3)
        assert tree_allclose(t_op_out, t_expected_op_out, rtol=1e-3)
        assert tree_allclose(t_op_vec_out, t_expected_op_vec_out, rtol=1e-3)


@pytest.mark.parametrize(
    "solver",
    (
        lx.AutoLinearSolver(well_posed=True),
        lx.AutoLinearSolver(well_posed=False),
        lx.LU(),
        lx.GMRES(rtol=1e-12, atol=1e-12),
    ),
)
def test_grad_structured_not_transposable(solver, getkey):
    """A structured operator can be transposed via its entries, even if its original
    function cannot be."""
    size = 5
    diag = 4 + jr.uniform(getkey(), (size,), jnp.float64)
    vector = jr.normal(getkey(), (size,), jnp.float64)

    def double(x):
        # Reverse-mode autodiff does not support `while_loop`.
        cond = lambda carry: carry[0] < 1
        body = lambda carry: (carry[0] + 1, 2 * carry[1])
        return jax.lax.while_loop(cond, body, (0, x))[1]

    def loss(diag, vector):
        def fn(x):
            x = double(x)
            return diag * x + 0.5 * jnp.pad(x[1:], (0, 1))

        struct = jax.ShapeDtypeStruct((size,), jnp.float64)
        operator = lx.FunctionLinearOperator(fn, struct, lx.tridiagonal_tag)
        return jnp.sum(lx.linear_solve(operator, vector, solver).value ** 2)

    def true_loss(diag, vector):
        upper_diag = jnp.full(size - 1, 0.5, jnp.float64)
        matrix = 2 * (jnp.diag(diag) + jnp.diag(upper_diag, 1))
        return jnp.sum(jnp.linalg.solve(matrix, vector) ** 2)

    args = (diag, vector)
    for argnums in (0, 1):
        grad = jax.grad(loss, argnums)
        true_grad = jax.grad(true_loss, argnums)
        out = jax.jvp(grad, args, args)
        true_out = jax.jvp(true_grad, args, args)
        assert tree_allclose(out, true_out, rtol=1e-6, atol=1e-6)
