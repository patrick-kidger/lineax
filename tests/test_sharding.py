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
import lineax as lx
import pytest
from jax.sharding import AxisType, PartitionSpec

from .helpers import tree_allclose


# Inside `shard_map` some arrays have a sharding as part of their structure, and others
# of the same shape do not. This happens even with a single device.
def _shard_map(fn, *args):
    mesh = jax.make_mesh((1,), ("batch",), axis_types=(AxisType.Auto,))
    spec = PartitionSpec("batch")
    # TODO: remove `check_vma=False`. Lineax does not yet support tracking which values
    # vary between devices.
    sharded_fn = jax.shard_map(
        jax.vmap(fn), mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False
    )
    return jax.jit(sharded_fn)(*args)


_matrix = jnp.array([[[4.0, 1.0, 0.0], [1.0, 5.0, 1.0], [0.0, 1.0, 6.0]]])
_vector = jnp.array([[1.0, 2.0, 3.0]])


@pytest.mark.parametrize(
    "solver",
    (
        lx.AutoLinearSolver(well_posed=None),
        lx.QR(),
        lx.CG(rtol=1e-10, atol=1e-10),
        lx.BiCGStab(rtol=1e-10, atol=1e-10),
    ),
)
def test_linear_solve(solver):
    def solve(matrix, vector):
        operator = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
        return lx.linear_solve(operator, vector, solver).value

    true_solution = jnp.linalg.solve(_matrix, _vector[..., None])[..., 0]
    assert tree_allclose(_shard_map(solve, _matrix, _vector), true_solution)


def _pytree(matrix, vector):
    # Symmetric, so checks that its input and output structures match.
    struct = jax.eval_shape(lambda: vector)
    return lx.PyTreeLinearOperator(matrix, struct, lx.symmetric_tag)


def _function(matrix, vector):
    struct = jax.eval_shape(lambda: vector)
    return lx.FunctionLinearOperator(lambda x: matrix @ x, struct)


def _add(matrix, vector):
    return lx.MatrixLinearOperator(matrix) + lx.DiagonalLinearOperator(vector)


def _composed(matrix, vector):
    return lx.MatrixLinearOperator(matrix) @ lx.DiagonalLinearOperator(vector)


def _identity(matrix, vector):
    del matrix
    return lx.IdentityLinearOperator(jax.ShapeDtypeStruct(vector.shape, vector.dtype))


@pytest.mark.parametrize(
    "make_operator", (_pytree, _function, _add, _composed, _identity)
)
def test_operator(make_operator):
    def mv(matrix, vector):
        operator = make_operator(matrix, vector)
        return operator.mv(vector), operator.T.mv(vector), operator.as_matrix()

    expected = jax.vmap(mv)(_matrix, _vector)
    assert tree_allclose(_shard_map(mv, _matrix, _vector), expected)
