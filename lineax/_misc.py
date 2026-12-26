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
import jax.core
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, ArrayLike, Bool, PyTree  # pyright:ignore


def tree_where(
    pred: Bool[ArrayLike, ""], true: PyTree[ArrayLike], false: PyTree[ArrayLike]
) -> PyTree[Array]:
    keep = lambda a, b: jnp.where(pred, a, b)
    return jtu.tree_map(keep, true, false)


def resolve_rcond(rcond, n, m, dtype):
    if rcond is None:
        # This `2 *` is a heuristic: I have seen very rare failures without it, in ways
        # that seem to depend on JAX compilation state. (E.g. running unrelated JAX
        # computations beforehand, in a completely different JIT-compiled region, can
        # result in differences in the success/failure of the solve.)
        return 2 * jnp.finfo(dtype).eps * max(n, m)
    else:
        return jnp.where(rcond < 0, jnp.finfo(dtype).eps, rcond)


def cyclic_reverse(x: Array) -> Array:
    """Reverses about index zero, i.e. returns `y` with `y[k] = x[-k % len(x)]`.

    This takes the first column of a circulant matrix to that of its transpose, and
    equivalently negates the frequency index of a set of eigenvalues.
    """
    return jnp.concatenate([x[:1], jnp.flip(x[1:])])


def jacobian(fn, in_size, out_size, holomorphic=False, has_aux=False, jac=None):
    if jac is None:
        # Heuristic for which is better in each case
        # These could probably be tuned a lot more.
        jac_fwd = (in_size < 100) or (in_size <= 1.5 * out_size)
    elif jac == "fwd":
        jac_fwd = True
    elif jac == "bwd":
        jac_fwd = False
    else:
        raise ValueError("`jac` should either be None, 'fwd', or 'bwd'.")
    if jac_fwd:
        return jax.jacfwd(fn, holomorphic=holomorphic, has_aux=has_aux)
    else:
        return jax.jacrev(fn, holomorphic=holomorphic, has_aux=has_aux)


def _asarray(dtype, x):
    return jnp.asarray(x, dtype=dtype)


# Work around JAX issue #15676
_asarray = jax.custom_jvp(_asarray, nondiff_argnums=(0,))


@_asarray.defjvp
def _asarray_jvp(dtype, x, tx):
    (x,) = x
    (tx,) = tx
    return _asarray(dtype, x), _asarray(dtype, tx)


def default_floating_dtype():
    if jax.config.jax_enable_x64:  # pyright: ignore
        return jnp.float64
    else:
        return jnp.float32


def inexact_asarray(x):
    dtype = jnp.result_type(x)
    if not jnp.issubdtype(jnp.result_type(x), jnp.inexact):
        dtype = default_floating_dtype()
    return _asarray(dtype, x)


def complex_to_real_dtype(dtype):
    return jnp.finfo(dtype).dtype


def strip_weak_dtype(tree: PyTree) -> PyTree:
    return jtu.tree_map(
        lambda x: (
            jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding)
            if type(x) is jax.ShapeDtypeStruct
            else x
        ),
        tree,
    )


def _shape_and_dtype(tree: PyTree) -> PyTree[jax.ShapeDtypeStruct]:
    return jtu.tree_map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), jax.eval_shape(lambda: tree)
    )


def structure_equal(x, y) -> bool:
    """Whether two PyTrees, of arrays or `jax.ShapeDtypeStruct`s, have the same PyTree
    structure, shapes and dtypes.

    Prefer this to comparing `jax.ShapeDtypeStruct`s with `==`, which also compares
    their sharding. That does not affect whether a linear problem is well-defined, and
    inside `jax.shard_map` it can differ even between arrays of the same shape.
    """
    # `is` check to handle the possibility of a tracer.
    return eqx.tree_equal(_shape_and_dtype(x), _shape_and_dtype(y)) is True


def _leaf_name(path) -> str:
    key = jtu.keystr(path)
    return f"leaf `{key}`" if key else "the leaf"


def num_columns(tree: PyTree, structure: PyTree) -> int | None:
    """Whether `tree` is one vector or a "matrix" of vectors, with respect to
    `structure` (e.g. `operator.in_structure()`).

    A matrix of vectors is a pytree with the structure of a vector, plus one trailing
    axis on every leaf, of the same size `k` on all leaves.

    Returns `None` if `tree` has the tree structure and leaf shapes of `structure` (it
    is one vector, including when `structure` has no leaves), or `k` if it is a matrix
    of `k` vectors. Otherwise raises a `ValueError` saying why it is neither.
    """
    leaves, treedef = jax.tree.flatten(tree)
    struct_leaves, struct_treedef = jax.tree.flatten_with_path(structure)
    if treedef != struct_treedef:
        raise ValueError(
            f"Expected the tree structure {struct_treedef}, but got {treedef}."
        )
    columns = {}
    for (path, struct_leaf), leaf in zip(struct_leaves, leaves):
        shape, expected = jnp.shape(leaf), tuple(struct_leaf.shape)
        name = _leaf_name(path)
        capitalised = name[0].upper() + name[1:]
        if shape == expected:
            columns[name] = None
        elif shape[:-1] == expected and len(shape) == len(expected) + 1:
            columns[name] = shape[-1]
        else:
            raise ValueError(
                f"{capitalised} has shape {shape}, but expected either {expected} "
                f"(one vector) or {expected} plus one trailing axis (a matrix of "
                "vectors)."
            )
    if all(k is None for k in columns.values()):
        return None
    if any(k is None for k in columns.values()):
        with_axis = [name for name, k in columns.items() if k is not None]
        without_axis = [name for name, k in columns.items() if k is None]
        raise ValueError(
            "Some leaves have one extra trailing axis and others do not, so this is "
            "neither one vector nor a matrix of vectors. "
            f"With the axis: {', '.join(with_axis)}. "
            f"Without: {', '.join(without_axis)}."
        )
    sizes = set(columns.values())
    if len(sizes) > 1:
        listing = ", ".join(f"{name}: {k}" for name, k in columns.items())
        raise ValueError(
            "Every leaf has one extra trailing axis, but they have different sizes, "
            f"so the number of columns is ambiguous: {listing}."
        )
    return sizes.pop()


def unit_phase(x: Array) -> Array:
    """`x / |x|`: the `sign` convention of `numpy.linalg.slogdet`, and zero at zero.

    Prefer this to `jnp.sign` anywhere the result may be differentiated. `jnp.sign`
    reports a zero tangent, which is correct for real inputs (it is piecewise constant)
    but wrong for complex ones, where the phase varies smoothly.
    """
    if jnp.iscomplexobj(x):
        abs_x = jnp.abs(x)
        safe = jnp.where(abs_x == 0, 1, abs_x).astype(x.dtype)
        return jnp.where(abs_x == 0, 0, x / safe)
    return jnp.sign(x)


def to_shapedarray(x):
    """Converts a `jax.ShapeDtypeStruct` (from `eqx.filter_eval_shape`) into the
    `ShapedArray` that a primitive's abstract evaluation must return.
    """
    if isinstance(x, jax.ShapeDtypeStruct):
        return jax.core.ShapedArray(x.shape, x.dtype)
    else:
        return x


def to_struct(x):
    """Converts a primitive's abstract input into a `jax.ShapeDtypeStruct`, so that
    abstract evaluation can trace the impl with `eqx.filter_eval_shape`.
    """
    if isinstance(x, jax.core.ShapedArray):
        return jax.ShapeDtypeStruct(x.shape, x.dtype)
    elif isinstance(x, jax.core.AbstractValue):
        raise NotImplementedError(
            "lineax only supports working with JAX arrays; not other abstract values. "
            f"Got abstract value {x}."
        )
    else:
        return x
