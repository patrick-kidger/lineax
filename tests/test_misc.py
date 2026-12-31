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

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lineax as lx
import lineax._misc as lx_misc
import lineax._norm as lx_norm
import lineax._operator as lx_operator
import pytest

from .helpers import tree_allclose


def test_inexact_asarray_no_copy():
    x = jnp.array([1.0])
    assert lx_misc.inexact_asarray(x) is x
    y = jnp.array([1.0, 2.0])
    assert jax.vmap(lx_misc.inexact_asarray)(y) is y


# See JAX issue #15676
def test_inexact_asarray_jvp():
    p, t = jax.jvp(lx_misc.inexact_asarray, (1.0,), (2.0,))
    assert type(p) is not float
    assert type(t) is not float


@pytest.mark.parametrize("dtype", (jnp.float64, jnp.complex128))
def test_zero_matrix(dtype):
    A = lx.MatrixLinearOperator(jnp.zeros((2, 2), dtype=dtype))
    b = jnp.array([1.0, 2.0], dtype=dtype)
    lx.linear_solve(A, b, lx.SVD())


#
# "Matrices" of vectors: the structure of a vector, plus one trailing axis on every
# leaf indexing the columns.
#


_struct = {
    "a": jax.ShapeDtypeStruct((3,), jnp.float64),
    "b": jax.ShapeDtypeStruct((2, 4), jnp.float64),
}


def _flatten_columns(matrix):
    # Each column flattened as `ravel_pytree` (and so `as_matrix`) would.
    leaves = jtu.tree_leaves(matrix)
    k = leaves[0].shape[-1]
    return jnp.concatenate([leaf.reshape(-1, k) for leaf in leaves])


@pytest.mark.parametrize(
    "tree, structure, expected",
    (
        ({"a": jnp.ones(3), "b": jnp.ones((2, 4))}, _struct, None),
        ({"a": jnp.ones((3, 5)), "b": jnp.ones((2, 4, 5))}, _struct, 5),
        ({"a": jnp.ones((3, 0)), "b": jnp.ones((2, 4, 0))}, _struct, 0),
        (jnp.ones(3), jax.ShapeDtypeStruct((3,), jnp.float64), None),
        (jnp.ones((3, 2)), jax.ShapeDtypeStruct((3,), jnp.float64), 2),
        (jnp.ones(1), jax.ShapeDtypeStruct((), jnp.float64), 1),
        ({}, {}, None),
    ),
)
def test_num_columns(tree, structure, expected):
    assert lx_misc.num_columns(tree, structure) == expected


@pytest.mark.parametrize(
    "tree, match",
    (
        # Different tree structures.
        ({"a": jnp.ones(3)}, r"tree structure .*'b'.*, but got .*'a'"),
        ([jnp.ones(3), jnp.ones((2, 4))], r"tree structure"),
        # A leaf that is neither a vector nor a matrix of vectors.
        (
            {"a": jnp.ones(4), "b": jnp.ones((2, 4))},
            r"Leaf `\['a'\]` has shape \(4,\), but expected either \(3,\)",
        ),
        (
            {"a": jnp.ones((3, 5, 2)), "b": jnp.ones((2, 4, 5))},
            r"Leaf `\['a'\]` has shape \(3, 5, 2\)",
        ),
        # Some leaves have the extra axis and others don't.
        (
            {"a": jnp.ones((3, 5)), "b": jnp.ones((2, 4))},
            r"others do not.*With the axis: leaf `\['a'\]`.*Without: leaf `\['b'\]`",
        ),
        # The extra axes have different sizes.
        (
            {"a": jnp.ones((3, 5)), "b": jnp.ones((2, 4, 6))},
            r"different sizes.*leaf `\['a'\]`: 5, leaf `\['b'\]`: 6",
        ),
    ),
)
def test_num_columns_raises(tree, match):
    with pytest.raises(ValueError, match=match):
        lx_misc.num_columns(tree, _struct)


def test_num_columns_raises_single_leaf():
    structure = jax.ShapeDtypeStruct((3,), jnp.float64)
    with pytest.raises(ValueError, match=r"The leaf has shape \(4,\)"):
        lx_misc.num_columns(jnp.ones(4), structure)


def test_tree_dot_columns():
    keys = iter(jr.split(jr.key(0), 4))

    def draw(shape):
        return jr.normal(next(keys), shape, dtype=jnp.complex128)

    x = {"a": draw((3, 2)), "b": draw((2, 4, 2))}
    y = {"a": draw((3, 5)), "b": draw((2, 4, 5))}
    out = lx_norm.tree_dot_columns(x, y)
    expected = _flatten_columns(x).conj().T @ _flatten_columns(y)
    assert out.shape == (2, 5)
    assert tree_allclose(out, expected)


def test_matmat_matrix_operator():
    k1, k2 = jr.split(jr.key(0))
    operator = lx.MatrixLinearOperator(jr.normal(k1, (4, 3)))
    matrix = jr.normal(k2, (3, 5))
    out = lx_operator.matmat(operator, matrix)
    assert tree_allclose(out, operator.as_matrix() @ matrix)


def test_matmat_function_operator():
    k1, k2, k3, k4 = jr.split(jr.key(0), 4)
    weight_a = jr.normal(k1, (2, 2, 3))
    weight_b = jr.normal(k2, (2, 2, 2, 4))

    def fn(x):
        out = jnp.einsum("ijk,k->ij", weight_a, x["a"])
        return {"c": out + jnp.einsum("ijkl,kl->ij", weight_b, x["b"])}

    operator = lx.FunctionLinearOperator(fn, _struct)
    matrix = {"a": jr.normal(k3, (3, 5)), "b": jr.normal(k4, (2, 4, 5))}
    out = lx_operator.matmat(operator, matrix)
    assert jtu.tree_structure(out) == jtu.tree_structure({"c": 0})
    assert out["c"].shape == (2, 2, 5)
    expected = operator.as_matrix() @ _flatten_columns(matrix)
    assert tree_allclose(_flatten_columns(out), expected)
