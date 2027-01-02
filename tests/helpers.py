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
import math

import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.lax as lax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import lineax as lx
import numpy as np
from equinox.internal import ω


def _zero_circulant_modes(column):
    """Zero the smallest-magnitude eigenvalue (FFT mode) of a circulant. Real columns
    stay real via `rfft`/`irfft`, whose modes other than the zero frequency and
    Nyquist each stand for a conjugate *pair* of eigenvalues, zeroed together."""
    n = column.shape[0]
    if jnp.iscomplexobj(column):
        eig = jnp.fft.fft(column)
        zero_mask = jnp.arange(n) == jnp.argmin(jnp.abs(eig))
        return jnp.fft.ifft(jnp.where(zero_mask, 0, eig))
    else:
        eig = jnp.fft.rfft(column)
        zero_mask = jnp.arange(eig.shape[0]) == jnp.argmin(jnp.abs(eig))
        return jnp.fft.irfft(jnp.where(zero_mask, 0, eig), n=n)


@ft.singledispatch
def _has_zero_diagonal(operator: lx.AbstractLinearOperator) -> bool:
    """Test-only structural check, alongside lineax's own `lx.is_*` checks.

    A unit diagonal is an affine constraint rather than a structure, so the tangent of
    a unit-diagonal family has a *zero* diagonal -- and lineax, rightly, reports no
    unit diagonal for it. Lineax has no check for a zero diagonal, so this one supplies
    it for drawing test matrices.
    """
    return False


@_has_zero_diagonal.register(lx.TangentLinearOperator)
def _(operator):
    return lx.has_unit_diagonal(operator.primal)


@ft.cache
def _construct_matrix_impl(
    getkey, tags, size, dtype, cond_or_singular: int | float | str | None, i: int
):
    """Draw `i == 0`: a matrix carrying `tags`. Draws `i > 0`: tangents to the family
    of such matrices.

    Every draw has the structure lineax's checks report for a stand-in operator:
    `MatrixLinearOperator(..., tags)`, or for a tangent, a `TangentLinearOperator` of
    it. Lineax only guarantees correct derivatives along tangents that keep the
    structure the family constrains -- structured fast paths read only the stored band
    or first column, and symmetric/Hermitian operators transpose to themselves -- and
    doesn't pass on what the family doesn't constrain: the tangent of a
    (semi)definite family is Hermitian of either sign.

    `cond_or_singular` is a condition-number cutoff to redraw against, `None` for no
    cutoff, `"spectral"` to zero the smallest singular value(s), or
    `"trim_row"`/`"trim_col"` for a non-square draw.
    """
    # The checks are dtype-dependent (a real symmetric operator is also Hermitian), so
    # the stand-in has the draw's dtype.
    operator = lx.MatrixLinearOperator(jnp.zeros((size, size), dtype=dtype), tags)
    if i > 0:
        operator = lx.TangentLinearOperator(operator, operator)
    while True:
        matrix = jr.normal(getkey(), (size, size), dtype=dtype)
        if isinstance(cond_or_singular, str):
            if cond_or_singular == "trim_row":
                matrix = matrix[1:, :]
            elif cond_or_singular == "trim_col":
                matrix = matrix[:, 1:]
        if tags != ():
            # Tagged draws are square: built with a condition cutoff, without one
            # (tangents), or `spectral`.
            assert cond_or_singular not in ("trim_row", "trim_col")
        if lx.is_diagonal(operator):
            matrix = jnp.diag(jnp.diag(matrix))
        elif lx.is_tridiagonal(operator):
            diagonal = jnp.diag(jnp.diag(matrix))
            upper_diagonal = jnp.diag(jnp.diag(matrix, k=1), k=1)
            lower_diagonal = jnp.diag(jnp.diag(matrix, k=-1), k=-1)
            matrix = lower_diagonal + diagonal + upper_diagonal
        if lx.is_circulant(operator):
            row, col = jnp.ogrid[:size, :size]
            matrix = matrix[:, 0][(row - col) % size]
        if lx.is_symmetric(operator):
            matrix = matrix + matrix.T
        if lx.is_hermitian(operator) and jnp.iscomplexobj(matrix):
            # (Real Hermitian operators are symmetric, so are handled above.) A complex
            # operator can be both symmetric and Hermitian -- e.g. a Hermitian diagonal
            # -- in which case it must be real.
            matrix = matrix + matrix.conj().T
        if lx.is_lower_triangular(operator):
            matrix = jnp.tril(matrix)
        if lx.is_upper_triangular(operator):
            matrix = jnp.triu(matrix)
        if lx.has_unit_diagonal(operator):
            matrix = matrix.at[jnp.arange(size), jnp.arange(size)].set(1)
        if _has_zero_diagonal(operator):
            matrix = matrix.at[jnp.arange(size), jnp.arange(size)].set(0)
        if lx.is_positive_semidefinite(operator):
            matrix = matrix @ matrix.T.conj()
        elif lx.is_negative_semidefinite(operator):
            matrix = -matrix @ matrix.T.conj()
        elif lx.is_semidefinite(operator):
            # Semidefinite with a sign that isn't known statically: pick a random
            # sign each draw, so tests exercise both branches of the runtime sign
            # detection that `lx.Cholesky` performs for this tag.
            sign = jnp.where(jr.bernoulli(getkey()), 1, -1).astype(matrix.dtype)
            matrix = sign * (matrix @ matrix.T.conj())
        if cond_or_singular == "spectral":
            if lx.is_circulant(operator):
                # Circulancy is structural in the FFT domain, so zero the smallest
                # eigenvalue(s) there.
                column = _zero_circulant_modes(matrix[:, 0])
                row, col = jnp.ogrid[:size, :size]
                matrix = column[(row - col) % size]
            else:
                # Zeroing the smallest singular value preserves symmetry/
                # Hermitian-ness, (semi)definiteness, and diagonality -- but not
                # bandedness or triangularity.
                assert not any(
                    has_tag(tags, t)
                    for t in (
                        lx.tridiagonal_tag,
                        lx.lower_triangular_tag,
                        lx.upper_triangular_tag,
                        lx.unit_diagonal_tag,
                    )
                )
                u, s, vh = jnp.linalg.svd(matrix, full_matrices=False)
                s = s.at[-1].set(0)
                matrix = (u * s[None, :].astype(matrix.dtype)) @ vh
        if cond_or_singular is None or isinstance(cond_or_singular, str):
            break
        else:
            if eqxi.unvmap_all(jnp.linalg.cond(matrix) < cond_or_singular):  # pyright: ignore
                break
    return matrix


def cond_cutoff(solver, dtype=jnp.float64) -> float:
    """The largest condition number a randomly generated test matrix may have for
    `solver` to be expected to meet the suite's tight tolerances. `Normal` solvers
    work with `A^H A`, which squares the condition number, hence the square root.
    Single precision leaves less headroom, so its cutoff is lower.

    `LSMR` stops on the backward error, `‖r‖ ≲ rtol (‖A‖ ‖x‖ + ‖b‖)`, so its forward
    error is up to `cond` times larger. In single precision, with `rtol = 1e-5`
    against an expected accuracy of `1e-3`, a cutoff of 100 misses that for several
    percent of draws, so `LSMR` gets 30 (no failures in 300 draws of each of float32
    and complex64 in `test_pytree_wellposed`).
    """
    if jnp.finfo(dtype).bits == 64:
        cutoff = 1000
    elif isinstance(solver, lx.LSMR):
        cutoff = 30
    else:
        cutoff = 100
    if isinstance(solver, lx.Normal):
        return math.sqrt(cutoff)
    else:
        return cutoff


def construct_matrix(getkey, solver, tags, num=1, *, size=3, dtype=jnp.float64):
    cutoff = cond_cutoff(solver, dtype)
    return tuple(
        # Tangents needn't be invertible, and some never are: a unit-diagonal
        # triangular family's tangents are strictly triangular.
        _construct_matrix_impl(getkey, tags, size, dtype, cutoff if i == 0 else None, i)
        for i in range(num)
    )


def _rank_preserving(tangent, matrix):
    """Project `tangent` onto the tangent space of the matrices of `matrix`'s rank,
    `{T : U₀ᴴ T V₀ = 0}` for `U₀`, `V₀` bases of the left and right null spaces.

    The projection `T - P_L T P_R` (`P_L`, `P_R` projecting onto those null spaces)
    keeps any structure kept by multiplying with `matrix`'s own null projectors:
    Hermitian/complex-symmetric, diagonal and circulant -- everything the `spectral`
    draws produce.
    """
    u, s, vh = jnp.linalg.svd(matrix, full_matrices=False)
    null = (s < 1e-8 * s[0]).astype(matrix.dtype)
    left_projector = (u * null[None, :]) @ u.conj().T
    right_projector = (vh.conj().T * null[None, :]) @ vh
    return tangent - left_projector @ tangent @ right_projector


def construct_singular_matrix(getkey, solver, tags, num=1, dtype=jnp.float64):
    if isinstance(
        solver,
        (
            lx.Diagonal,
            lx.CG,
            lx.BiCGStab,
            lx.GMRES,
            lx.HEVD,
            lx.RandomisedHEVD,
            lx.Circulant,
        ),
    ):
        # `trim_row`/`trim_col` produce non-square matrices, which are incompatible
        # with the (square) structure these solvers require.
        singular_method = "spectral"
    else:
        # Use `getkey()` rather than the stdlib `random.choice` for reproducibility
        singular_method = ["spectral", "trim_row", "trim_col"][
            jr.choice(getkey(), np.array([0, 1, 2]))
        ]
    if has_tag(tags, lx.circulant_tag):
        # A real size-3 circulant has only two modes -- the zero frequency and one
        # conjugate pair -- so zeroing the pair would leave rank 1. A larger matrix
        # keeps rank-deficient draws far from that degenerate corner, as in
        # `test_circulant_singular_jvp`.
        size = 6
    else:
        size = 3
    if singular_method != "spectral":
        # Trims are full-rank (merely non-square), so plain draws stand.
        return tuple(
            _construct_matrix_impl(getkey, tags, size, dtype, singular_method, i)
            for i in range(num)
        )
    # Create a rank-deficient matrix by zeroing the lowest singular value (or, for
    # circulants, the lowest FFT mode(s)). Then compute tangents to it along the
    # constant rank locus.
    matrix = _construct_matrix_impl(getkey, tags, size, dtype, "spectral", 0)
    tangents = (
        _rank_preserving(
            _construct_matrix_impl(getkey, tags, size, dtype, None, i), matrix
        )
        for i in range(1, num)
    )
    return (matrix, *tangents)


def construct_poisson_matrix(size, dtype=jnp.float64):
    matrix = (
        -2 * jnp.diag(jnp.ones(size, dtype=dtype))
        + jnp.diag(jnp.ones(size - 1, dtype=dtype), 1)
        + jnp.diag(jnp.ones(size - 1, dtype=dtype), -1)
    )
    return matrix


if jax.config.jax_enable_x64:  # pyright: ignore
    tol = 1e-12
else:
    tol = 1e-6


def solve_tol(dtype) -> float:
    """Accuracy to expect from a well-conditioned solve in `dtype`'s precision."""
    return 1e-10 if jnp.finfo(dtype).bits == 64 else 1e-3


def solver_for_dtype(solver, dtype):
    """The iterative solvers below are built with tolerance `tol`, which single
    precision cannot reach; loosen it to the single-precision value.
    """
    if jnp.finfo(dtype).bits == 64:
        return solver
    return jtu.tree_map(
        lambda x: 1e-5 if isinstance(x, float) and x == tol else x, solver
    )


solvers_tags_pseudoinverse = [
    (lx.AutoLinearSolver(well_posed=True), (), False),
    (lx.AutoLinearSolver(well_posed=False), (), True),
    (lx.Triangular(), lx.lower_triangular_tag, False),
    (lx.Triangular(), lx.upper_triangular_tag, False),
    (lx.Triangular(), (lx.lower_triangular_tag, lx.unit_diagonal_tag), False),
    (lx.Triangular(), (lx.upper_triangular_tag, lx.unit_diagonal_tag), False),
    (lx.Diagonal(), lx.diagonal_tag, False),
    (lx.Diagonal(), (lx.diagonal_tag, lx.unit_diagonal_tag), False),
    (lx.Tridiagonal(), lx.tridiagonal_tag, False),
    (lx.Circulant(), lx.circulant_tag, True),
    (lx.LU(), (), False),
    (lx.QR(), (), False),
    (lx.SVD(), (), True),
    (lx.BiCGStab(rtol=tol, atol=tol), (), False),
    (lx.GMRES(rtol=tol, atol=tol), (), False),
    (lx.CG(rtol=tol, atol=tol), lx.positive_semidefinite_tag, False),
    (lx.CG(rtol=tol, atol=tol), lx.negative_semidefinite_tag, False),
    (lx.CG(rtol=tol, atol=tol), lx.semidefinite_tag, False),
    (lx.Normal(lx.CG(rtol=tol, atol=tol)), (), False),
    (lx.LSMR(atol=tol, rtol=tol), (), True),
    (lx.Cholesky(), lx.positive_semidefinite_tag, False),
    (lx.Cholesky(), lx.negative_semidefinite_tag, False),
    (lx.Cholesky(), lx.semidefinite_tag, False),
    (lx.Normal(lx.Cholesky()), (), False),
    (lx.HEVD(), lx.positive_semidefinite_tag, True),
    (lx.HEVD(), lx.negative_semidefinite_tag, True),
    (lx.HEVD(), lx.hermitian_tag, True),
    (lx.Normal(lx.HEVD()), (), True),
    (lx.Normal(lx.RandomisedHEVD()), (), True),
    # For operators as small as these, the rounding errors of a sketch can exceed the
    # default `rcond`.
    (lx.RandomisedHEVD(rcond=tol), lx.hermitian_tag, True),
    (lx.RandomisedSVD(rcond=tol), (), True),
]
solvers_tags = [(a, b) for a, b, _ in solvers_tags_pseudoinverse]
solvers = [a for a, _, _ in solvers_tags_pseudoinverse]
pseudosolvers_tags = [(a, b) for a, b, c in solvers_tags_pseudoinverse if c]


def _transpose(operator, matrix):
    return operator.T, matrix.T


def _linearise(operator, matrix):
    return lx.linearise(operator), matrix


def _materialise(operator, matrix):
    return lx.materialise(operator), matrix


ops = (lambda x, y: (x, y), _transpose, _linearise, _materialise)


def params(only_pseudo):
    for make_operator in make_operators:
        for solver, tags, pseudoinverse in solvers_tags_pseudoinverse:
            if only_pseudo and not pseudoinverse:
                continue
            if (
                make_operator is make_trivial_diagonal_operator
                and tags != lx.diagonal_tag
            ):
                continue
            if make_operator is make_identity_operator and tags != lx.unit_diagonal_tag:
                continue
            if (
                make_operator is make_tridiagonal_operator
                and tags != lx.tridiagonal_tag
            ):
                continue
            if make_operator is make_circulant_operator and tags != lx.circulant_tag:
                continue
            yield make_operator, solver, tags


def tree_allclose(x, y, *, rtol=1e-5, atol=1e-8):
    return eqx.tree_equal(x, y, typematch=True, rtol=rtol, atol=atol)


def has_tag(tags, tag):
    return tag is tags or (isinstance(tags, tuple) and tag in tags)


make_operators = []


def _operators_append(x):
    make_operators.append(x)
    return x


@_operators_append
def make_matrix_operator(getkey, matrix, tags):
    return lx.MatrixLinearOperator(matrix, tags)


@_operators_append
def make_trivial_pytree_operator(getkey, matrix, tags):
    out_size, _ = matrix.shape
    struct = jax.ShapeDtypeStruct((out_size,), matrix.dtype)
    return lx.PyTreeLinearOperator(matrix, struct, tags)


@_operators_append
def make_function_operator(getkey, matrix, tags):
    fn = lambda x: matrix @ x
    _, in_size = matrix.shape
    in_struct = jax.ShapeDtypeStruct((in_size,), matrix.dtype)
    return lx.FunctionLinearOperator(fn, in_struct, tags)


@_operators_append
def make_jac_operator(getkey, matrix, tags):
    out_size, in_size = matrix.shape
    x = jr.normal(getkey(), (in_size,), dtype=matrix.dtype)
    a = jr.normal(getkey(), (out_size,), dtype=matrix.dtype)
    b = jr.normal(getkey(), (out_size, in_size), dtype=matrix.dtype)
    c = jr.normal(getkey(), (out_size, in_size), dtype=matrix.dtype)
    fn_tmp = lambda x, _: a + b @ x + c @ x**2
    jac = jax.jacfwd(fn_tmp, holomorphic=jnp.iscomplexobj(x))(x, None)
    diff = matrix - jac
    fn = lambda x, _: a + (b + diff) @ x + c @ x**2
    return lx.JacobianLinearOperator(fn, x, None, tags)


@_operators_append
def make_jacfwd_operator(getkey, matrix, tags):
    out_size, in_size = matrix.shape
    x = jr.normal(getkey(), (in_size,), dtype=matrix.dtype)
    a = jr.normal(getkey(), (out_size,), dtype=matrix.dtype)
    b = jr.normal(getkey(), (out_size, in_size), dtype=matrix.dtype)
    c = jr.normal(getkey(), (out_size, in_size), dtype=matrix.dtype)
    fn_tmp = lambda x, _: a + b @ x + c @ x**2
    jac = jax.jacfwd(fn_tmp, holomorphic=jnp.iscomplexobj(x))(x, None)
    diff = matrix - jac
    fn = lambda x, _: a + (b + diff) @ x + c @ x**2
    return lx.JacobianLinearOperator(fn, x, None, tags, jac="fwd")


@_operators_append
def make_jacrev_operator(getkey, matrix, tags):
    """JacobianLinearOperator with jac='bwd' using a custom_vjp function.

    This uses custom_vjp so that forward-mode autodiff is NOT available,
    which tests that jac='bwd' works correctly without relying on JVP.
    """
    out_size, in_size = matrix.shape
    x = jr.normal(getkey(), (in_size,), dtype=matrix.dtype)
    a = jr.normal(getkey(), (out_size,), dtype=matrix.dtype)
    b = jr.normal(getkey(), (out_size, in_size), dtype=matrix.dtype)
    c = jr.normal(getkey(), (out_size, in_size), dtype=matrix.dtype)
    fn_tmp = lambda x, _: a + b @ x + c @ x**2
    jac = jax.jacfwd(fn_tmp, holomorphic=jnp.iscomplexobj(x))(x, None)
    diff = matrix - jac

    # Use custom_vjp to define a function that only has reverse-mode autodiff
    @jax.custom_vjp
    def custom_fn(x):
        return a + (b + diff) @ x + c @ x**2

    def custom_fn_fwd(x):
        return custom_fn(x), x

    def custom_fn_bwd(x, g):
        # Jacobian is: (b + diff) + 2 * c * x
        # VJP is: g @ J = g @ ((b + diff) + 2 * c * x)
        # So J.T @ g =
        return ((b + diff).T @ g + 2 * (c.T @ g) * x,)

    custom_fn.defvjp(custom_fn_fwd, custom_fn_bwd)

    fn = lambda x, _: custom_fn(x)
    return lx.JacobianLinearOperator(fn, x, None, tags, jac="bwd")


@_operators_append
def make_trivial_diagonal_operator(getkey, matrix, tags):
    assert tags == lx.diagonal_tag
    diag = jnp.diag(matrix)
    return lx.DiagonalLinearOperator(diag)


@_operators_append
def make_identity_operator(getkey, matrix, tags):
    in_struct = jax.ShapeDtypeStruct((matrix.shape[-1],), matrix.dtype)
    return lx.IdentityLinearOperator(input_structure=in_struct)


@_operators_append
def make_tridiagonal_operator(getkey, matrix, tags):
    diag1 = jnp.diag(matrix)
    if tags == lx.tridiagonal_tag:
        diag2 = jnp.diag(matrix, k=-1)
        diag3 = jnp.diag(matrix, k=1)
        return lx.TridiagonalLinearOperator(diag1, diag2, diag3)
    elif tags == lx.diagonal_tag:
        diag2 = diag3 = jnp.zeros(matrix.shape[0] - 1)
        return lx.TaggedLinearOperator(
            lx.TridiagonalLinearOperator(diag1, diag2, diag3), lx.diagonal_tag
        )
    elif tags == lx.symmetric_tag:
        diag2 = diag3 = jnp.diag(matrix, k=1)
        return lx.TaggedLinearOperator(
            lx.TridiagonalLinearOperator(diag1, diag2, diag3), lx.symmetric_tag
        )
    else:
        assert False, tags


@_operators_append
def make_neg_operator(getkey, matrix, tags):
    negated_tags = ()
    if tags == lx.negative_semidefinite_tag:
        tags = ()
        negated_tags = lx.positive_semidefinite_tag
    if tags == lx.positive_semidefinite_tag:
        tags = ()
        negated_tags = lx.negative_semidefinite_tag
    return lx.TaggedLinearOperator(
        -make_matrix_operator(getkey, -matrix, negated_tags), tags
    )


@_operators_append
def make_circulant_operator(getkey, matrix, tags):
    column = matrix[:, 0]
    if tags == lx.circulant_tag:
        return lx.CirculantLinearOperator(column)
    elif has_tag(tags, lx.circulant_tag):
        # `CirculantLinearOperator` takes no tags of its own, so any additional
        # properties are declared by wrapping, as with the tridiagonal maker above.
        return lx.TaggedLinearOperator(lx.CirculantLinearOperator(column), tags)
    else:
        assert False, tags


# tags that should be preserved under add and (POSITIVE) sclar mul/div
PRESERVED_TAGS = {
    lx.diagonal_tag,
    lx.diagonal_tag,
    lx.symmetric_tag,
    lx.upper_triangular_tag,
    lx.lower_triangular_tag,
    lx.negative_semidefinite_tag,
    lx.positive_semidefinite_tag,
}


@_operators_append
def make_add_operator(getkey, matrix, tags):
    preserved = ()
    if tags in PRESERVED_TAGS:
        preserved = tags
        tags = ()
    matrix1 = 0.7 * matrix
    matrix2 = 0.3 * matrix
    operator = make_matrix_operator(
        getkey, matrix1, preserved
    ) + make_function_operator(getkey, matrix2, preserved)
    return lx.TaggedLinearOperator(operator, tags)


@_operators_append
def make_div_operator(getkey, matrix, tags):
    preserved = ()
    if tags in PRESERVED_TAGS:
        preserved = tags
        tags = ()
    operator = make_jac_operator(getkey, 0.7 * matrix, preserved) / 0.7
    return lx.TaggedLinearOperator(operator, tags)


@_operators_append
def make_mul_operator(getkey, matrix, tags):
    preserved = ()
    if tags in PRESERVED_TAGS:
        preserved = tags
        tags = ()
    operator = make_jac_operator(getkey, 0.5 * matrix, preserved) * 2
    return lx.TaggedLinearOperator(operator, tags)


@_operators_append
def make_composed_operator(getkey, matrix, tags):
    _, size = matrix.shape
    diag = jr.normal(getkey(), (size,), dtype=matrix.dtype)
    diag = jnp.where(jnp.abs(diag) < 0.05, 0.8, diag)
    operator1 = make_trivial_pytree_operator(getkey, matrix / diag[None], ())
    operator2 = lx.DiagonalLinearOperator(diag)
    return lx.TaggedLinearOperator(operator1 @ operator2, tags)


# Slightly sketchy approach to finite differences, in that this is pulled out of
# Numerical Recipes.
# I also don't know of a handling of the JVP case off the top of my head -- although
# I'm sure it exists somewhere -- so I'm improvising a little here. (In particular
# removing the usual "(x + h) - x" denominator.)
def finite_difference_jvp(fn, primals, tangents):
    out = fn(*primals)
    # Choose ε to trade-off truncation error and floating-point rounding error.
    max_leaves = [jnp.max(jnp.abs(p)) for p in jtu.tree_leaves(primals)] + [1]
    scale = jnp.max(jnp.stack(max_leaves))
    ε = np.sqrt(np.finfo(np.float64).eps) * scale
    with jax.numpy_dtype_promotion("standard"):
        primals_ε = (ω(primals) + ε * ω(tangents)).ω
        out_ε = fn(*primals_ε)
        tangents_out = jtu.tree_map(lambda x, y: (x - y) / ε, out_ε, out)
    return out, tangents_out


def jvp_jvp_impl(
    getkey, solver, tags, pseudoinverse, make_operator, use_state, make_matrix, dtype
):
    t_tags = (None,) * len(tags) if isinstance(tags, tuple) else None
    if (make_matrix is construct_matrix) or pseudoinverse:
        matrix, t_matrix, tt_matrix, tt_t_matrix = construct_matrix(
            getkey, solver, tags, num=4, dtype=dtype
        )

        make_op = ft.partial(make_operator, getkey)
        t_make_operator = lambda p, t_p: eqx.filter_jvp(
            make_op, (p, tags), (t_p, t_tags)
        )
        tt_make_operator = lambda p, t_p, tt_p, tt_t_p: eqx.filter_jvp(
            t_make_operator, (p, t_p), (tt_p, tt_t_p)
        )
        (operator, t_operator), (tt_operator, tt_t_operator) = tt_make_operator(
            matrix, t_matrix, tt_matrix, tt_t_matrix
        )

        out_size, _ = matrix.shape
        vec = jr.normal(getkey(), (out_size,), dtype=dtype)
        t_vec = jr.normal(getkey(), (out_size,), dtype=dtype)
        tt_vec = jr.normal(getkey(), (out_size,), dtype=dtype)
        tt_t_vec = jr.normal(getkey(), (out_size,), dtype=dtype)

        if use_state:

            def linear_solve1(operator, vector):
                op_dynamic, op_static = eqx.partition(operator, eqx.is_inexact_array)
                stopped_operator = eqx.combine(lax.stop_gradient(op_dynamic), op_static)
                state = solver.init(stopped_operator, options={})

                sol = lx.linear_solve(operator, vector, state=state, solver=solver)
                return sol.value

        else:

            def linear_solve1(operator, vector):
                sol = lx.linear_solve(operator, vector, solver=solver)
                return sol.value

        # The draws above are always square and full-rank, where `solve` is a valid
        # reference for every solver and, unlike SVD-based `lstsq`, keeps a
        # well-defined derivative when singular values coincide (real circulants).
        jnp_solve1 = jnp.linalg.solve  # pyright: ignore

        linear_solve2 = ft.partial(eqx.filter_jvp, linear_solve1)
        jnp_solve2 = ft.partial(eqx.filter_jvp, jnp_solve1)

        # The jnp reference always takes every input, with a zero tangent for those a
        # mode holds fixed, so it is traced and compiled once rather than per mode.
        jnp_primals = (matrix, vec, t_matrix, t_vec)

        def _make_primal_tangents(mode):
            lx_primals = []
            lx_tangents = []
            jnp_tangents = []
            for name, primal, lx_tangent, jnp_tangent in (
                ("op", operator, tt_operator, tt_matrix),
                ("vec", vec, tt_vec, tt_vec),
                ("t_op", t_operator, tt_t_operator, tt_t_matrix),
                ("t_vec", t_vec, tt_t_vec, tt_t_vec),
            ):
                if name in mode:
                    lx_primals.append(primal)
                    lx_tangents.append(lx_tangent)
                    jnp_tangents.append(jnp_tangent)
                else:
                    jnp_tangents.append(jnp.zeros_like(jnp_tangent))
            lx_out = tuple(lx_primals), tuple(lx_tangents)
            jnp_out = jnp_primals, tuple(jnp_tangents)
            return lx_out, jnp_out

        modes = (
            {"op"},
            {"vec"},
            {"t_op"},
            {"t_vec"},
            {"op", "vec"},
            {"op", "t_op"},
            {"op", "t_vec"},
            {"vec", "t_op"},
            {"vec", "t_vec"},
            {"op", "vec", "t_op"},
            {"op", "vec", "t_vec"},
            {"vec", "t_op", "t_vec"},
            {"op", "vec", "t_op", "t_vec"},
        )

        def jnp_solve_all(mat, v, t_mat, t_v):
            return jnp_solve2((mat, v), (t_mat, t_v))

        jnp_solve3 = eqx.filter_jit(ft.partial(eqx.filter_jvp, jnp_solve_all))
        for mode in modes:
            if mode == {"op"}:
                linear_solve3 = lambda op: linear_solve2((op, vec), (t_operator, t_vec))
            elif mode == {"vec"}:
                linear_solve3 = lambda v: linear_solve2(
                    (operator, v), (t_operator, t_vec)
                )
            elif mode == {"op", "vec"}:
                linear_solve3 = lambda op, v: linear_solve2(
                    (op, v), (t_operator, t_vec)
                )
            elif mode == {"t_op"}:
                linear_solve3 = lambda t_op: linear_solve2(
                    (operator, vec), (t_op, t_vec)
                )
            elif mode == {"t_vec"}:
                linear_solve3 = lambda t_v: linear_solve2(
                    (operator, vec), (t_operator, t_v)
                )
            elif mode == {"op", "vec"}:
                linear_solve3 = lambda op, v: linear_solve2(
                    (op, v), (t_operator, t_vec)
                )
            elif mode == {"op", "t_op"}:
                linear_solve3 = lambda op, t_op: linear_solve2((op, vec), (t_op, t_vec))
            elif mode == {"op", "t_vec"}:
                linear_solve3 = lambda op, t_v: linear_solve2(
                    (op, vec), (t_operator, t_v)
                )
            elif mode == {"vec", "t_op"}:
                linear_solve3 = lambda v, t_op: linear_solve2(
                    (operator, v), (t_op, t_vec)
                )
            elif mode == {"vec", "t_vec"}:
                linear_solve3 = lambda v, t_v: linear_solve2(
                    (operator, v), (t_operator, t_v)
                )
            elif mode == {"op", "vec", "t_op"}:
                linear_solve3 = lambda op, v, t_op: linear_solve2(
                    (op, v), (t_op, t_vec)
                )
            elif mode == {"op", "vec", "t_vec"}:
                linear_solve3 = lambda op, v, t_v: linear_solve2(
                    (op, v), (t_operator, t_v)
                )
            elif mode == {"vec", "t_op", "t_vec"}:
                linear_solve3 = lambda v, t_op, t_v: linear_solve2(
                    (operator, v), (t_op, t_v)
                )
            elif mode == {"op", "vec", "t_op", "t_vec"}:
                linear_solve3 = lambda op, v, t_op, t_v: linear_solve2(
                    (op, v), (t_op, t_v)
                )
            else:
                assert False

            linear_solve3 = ft.partial(eqx.filter_jvp, linear_solve3)
            linear_solve3 = eqx.filter_jit(linear_solve3)

            (primal, tangent), (jnp_primal, jnp_tangent) = _make_primal_tangents(mode)
            (out, t_out), (minus_out, tt_out) = linear_solve3(primal, tangent)
            (true_out, true_t_out), (minus_true_out, true_tt_out) = jnp_solve3(
                jnp_primal, jnp_tangent
            )

            # Lineax returns a symbolic zero (`None`) for a tangent the mode holds
            # fixed, where the reference materialises zeros.
            out, t_out, tt_out, minus_out = jtu.tree_map(
                lambda x, y: jnp.zeros_like(y) if x is None else x,
                (out, t_out, tt_out, minus_out),
                (true_out, true_t_out, true_tt_out, minus_true_out),
                is_leaf=lambda x: x is None,
            )
            assert tree_allclose(out, true_out, atol=1e-4)
            assert tree_allclose(t_out, true_t_out, atol=1e-4)
            # Errors are relative to the largest element, so a small element beside it
            # cannot meet an elementwise tolerance. This matters for `LSMR`, whose
            # second derivatives are the least accurate. Over 60000 draws with condition
            # numbers of 300 to 1000, its worst error was ~5e-6 of `max|tt_out|`.
            tt_atol = max(1e-4, 1e-5 * float(jnp.max(jnp.abs(true_tt_out))))
            assert tree_allclose(tt_out, true_tt_out, atol=tt_atol)
            assert tree_allclose(minus_out, minus_true_out, atol=1e-4)


def count_flops(fn, *args):
    """Compiled FLOP count.

    Not a foolproof measure. It is XLA's own accounting, it can under-report work
    inside an FFI call, and nothing obliges it to stay stable across JAX versions. So
    the tests using it are checked empirically rather than trusted: on jax 0.11.0, those
    in `test_determinant.py` catch every failure we actually expect -- inverting the
    platform dispatch, the fast JVP going quadratic, and dropping any one of the four
    solvers from having its own `slogdet_jvp`. If a JAX upgrade makes them flaky, delete
    them rather than tune the numbers. They guard performance properties, which
    `benchmarks/determinant_speeds.py` also reports.
    """
    analysis = jax.jit(fn).lower(*args).compile().cost_analysis()
    assert analysis is not None
    return analysis["flops"]
