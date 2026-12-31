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

from typing import Any

import equinox as eqx
import equinox.internal as eqxi
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import ArrayLike, PyTree

from ._custom_types import sentinel
from ._misc import filter_stop_gradient, structure_equal
from ._operator import (
    AbstractLinearOperator,
    AddLinearOperator,
    DiagonalLinearOperator,
    DivLinearOperator,
    IdentityLinearOperator,
    is_diagonal,
    is_positive_semidefinite,
    MulLinearOperator,
    NegLinearOperator,
    rank_range,
    TaggedLinearOperator,
)
from ._solve import invert, resolve_state
from ._solver import NystromHEVD
from ._solver.misc import ravel_vector
from ._tags import positive_semidefinite_tag, RankRangeTag


def _add(
    a: AbstractLinearOperator | None, b: AbstractLinearOperator | None
) -> AbstractLinearOperator | None:
    if a is None:
        return b
    if b is None:
        return a
    return a + b


def _peel_diagonal(
    operator: AbstractLinearOperator,
) -> tuple[AbstractLinearOperator | None, AbstractLinearOperator | None]:
    """Splits `operator` into `(diagonal, rest)` with `operator = diagonal + rest`, by
    looking through sums and scalings for summands that are diagonal. Either part is
    `None` if empty. Only the operator tree is inspected: a diagonal hidden inside an
    opaque operator (e.g. a `FunctionLinearOperator`) is not found.
    """
    if is_diagonal(operator):
        return operator, None
    if isinstance(operator, AddLinearOperator):
        diagonal1, rest1 = _peel_diagonal(operator.operator1)
        diagonal2, rest2 = _peel_diagonal(operator.operator2)
        return _add(diagonal1, diagonal2), _add(rest1, rest2)
    if isinstance(operator, TaggedLinearOperator):
        diagonal, rest = _peel_diagonal(operator.operator)
        if diagonal is None:
            # Nothing is split off, so the tags still describe all of it.
            return None, operator
        # The tags describe the sum, not its summands (a positive semidefinite sum can
        # have indefinite summands), so they are dropped.
        return diagonal, rest
    if isinstance(operator, (MulLinearOperator, DivLinearOperator, NegLinearOperator)):
        # Scaling distributes over the sum and preserves diagonality: put each part
        # back inside the same wrapper, with the same scalar.
        def rewrap(part):
            if part is None:
                return None
            return eqx.tree_at(lambda o: o.operator, operator, part)

        diagonal, rest = _peel_diagonal(operator.operator)
        return rewrap(diagonal), rewrap(rest)
    # Anything else is kept whole. In particular `ComposedLinearOperator` is not
    # distributed: `(A + D) @ B` is not split, as `D @ B` is generally not diagonal.
    return None, operator


def _split(
    name: str,
    operator: AbstractLinearOperator,
    shift: ArrayLike | AbstractLinearOperator | None,
) -> tuple[AbstractLinearOperator, PyTree]:
    """Returns the semidefinite part `A` and the diagonal of the shift `D`, as a PyTree
    of the structure of the input of `A`.
    """
    if shift is None:
        shift, rest = _peel_diagonal(operator)
        if shift is None:
            raise ValueError(
                f"`lineax.{name}` could not find a diagonal in `operator` to use as "
                "the shift, so pass it as `shift`."
            )
        if rest is None:
            raise ValueError(
                f"`lineax.{name}` found only a diagonal in `operator`, so there is "
                "nothing to approximate."
            )
        operator = rest
    if not is_positive_semidefinite(operator):
        raise ValueError(
            f"`lineax.{name}` needs the operator without the shift, `A`, to be tagged "
            "positive semidefinite, e.g. as "
            "`lineax.TaggedLinearOperator(A, lineax.positive_semidefinite_tag)`. If "
            "the shift was split off `operator`, tag `A` itself (tags on the sum do "
            "not describe its summands), and scale the sum only by Python or NumPy "
            "numbers, whose sign is known."
        )
    structure = operator.in_structure()
    if not structure_equal(structure, operator.out_structure()):
        raise ValueError(f"`lineax.{name}` needs a square operator.")
    not_diagonal = (
        f"`lineax.{name}` needs `shift` to be a scalar or a diagonal operator, such as "
        "`lineax.DiagonalLinearOperator`."
    )
    not_positive = f"`lineax.{name}` needs a real, positive and finite shift."
    ones = jtu.tree_map(lambda s: jnp.ones(s.shape, s.dtype), structure)
    if isinstance(shift, AbstractLinearOperator):
        if not is_diagonal(shift):
            raise ValueError(not_diagonal)
        if not structure_equal(shift.in_structure(), structure):
            raise ValueError(
                f"`lineax.{name}` needs `shift` to have the same structure as the "
                "operator."
            )
        diagonal = shift.mv(ones)
    else:
        mu = jnp.asarray(shift)
        if mu.ndim != 0:
            raise ValueError(not_diagonal)
        if jnp.iscomplexobj(mu):
            # Checked here, as a cast to a real dtype would drop the imaginary part.
            mu = eqx.error_if(jnp.real(mu), jnp.imag(mu) != 0, not_positive)
        diagonal = jtu.tree_map(lambda x: mu.astype(x.dtype) * x, ones)
    invalid = jtu.tree_map(
        lambda x: jnp.any(~(jnp.isfinite(x) & (jnp.real(x) > 0) & (jnp.imag(x) == 0))),
        diagonal,
    )
    diagonal = eqx.error_if(
        diagonal, jnp.any(jnp.stack(jtu.tree_leaves(invalid))), not_positive
    )
    # As `linear_solve` does for its `preconditioner` option. The state that `invert`
    # gets in `_core` is not that of the operator, so derivatives through it would be
    # wrong.
    return filter_stop_gradient((operator, diagonal))


def _scaled_state(
    operator: AbstractLinearOperator,
    scaling: PyTree,
    solver: NystromHEVD,
    state: PyTree[Any],
) -> tuple[AbstractLinearOperator, PyTree[Any]]:
    """Returns `D^{-1/2} A D^{-1/2}` and a state of `solver` for it, where `scaling` is
    the diagonal of `D^{-1/2}`.
    """
    scale = DiagonalLinearOperator(scaling)
    # Rescaling by an invertible diagonal keeps the rank.
    lo, hi = rank_range(operator)
    scaled = TaggedLinearOperator(
        scale @ operator @ scale,
        (positive_semidefinite_tag, RankRangeTag(lo, hi)),
    )
    if state is sentinel:
        # Sketch the rescaled operator itself. If a few entries of `D` are much smaller
        # than the others, this can take fewer iterations of `CG` (e.g. half as many)
        # than the state of `A`, converted as below.
        return scaled, resolve_state(scaled, solver, sentinel, {})
    # Convert the state of `A`, without new products with it: if `A ≈ V Λ Vᴴ`, then
    # `D^{-1/2} A D^{-1/2} ≈ (D^{-1/2} V Λ^{1/2})(D^{-1/2} V Λ^{1/2})ᴴ`, whose left
    # singular vectors and squared singular values are a state for the rescaled
    # operator.
    (w, v), ranks, packed_structures = filter_stop_gradient(state)
    _, hi = ranks.value
    w, v = w[:hi], v[:, :hi]
    scaling = ravel_vector(scaling, packed_structures)
    root = jnp.sqrt(jnp.maximum(w, 0)).astype(v.dtype)
    factor = scaling[:, None] * v * root[None, :]
    u, s, _ = jnp.linalg.svd(factor, full_matrices=False)
    return scaled, ((s**2, u), eqxi.Static((0, hi)), packed_structures)


def _core(
    scaled: AbstractLinearOperator,
    solver: NystromHEVD,
    state: PyTree[Any],
    sqrt: bool,
) -> AbstractLinearOperator:
    """Returns `P⁻¹` (or `P^{-1/2}` if `sqrt`) for `D^{-1/2} A D^{-1/2} + I`, where
    `P⁻¹ = (λ_min + 1) U (Λ + I)⁻¹ Uᴴ + (I - U Uᴴ)` for the approximation `U Λ Uᴴ` in
    `state`, with smallest eigenvalue `λ_min`.
    """
    (w, u), ranks, packed_structures = state
    _, hi = ranks.value
    # The state can also hold the oversampled eigenpairs, so that `jnp.min` over all of
    # them would give a smaller eigenvalue than `λ_min`. Keep the retained ones.
    w, u = w[:hi], u[:, :hi]
    # `P⁻¹ = I - U diag(1 - c) Uᴴ`, with `c` in (0, 1], equal to 1 at `λ_min`.
    c = (jnp.min(w) + 1) / (w + 1)
    if sqrt:
        c = jnp.sqrt(c)
    gap = 1 - c
    # `invert` applies `U diag(1/w′) Uᴴ`, so store `w′ = 1/gap`, or 0 where `gap` is 0:
    # with `rcond=0`, the pseudoinverse then gives exactly 0 there, the coefficient we
    # want. The inner `where` avoids dividing by zero. `lo = 0` makes `compute` mask
    # the zeros, even if `A` declares a lower bound on its rank.
    positive = gap > 0
    w_prime = jnp.where(positive, 1 / jnp.where(positive, gap, 1), 0)
    # Any positive `rcond` would also drop the directions with the largest eigenvalues,
    # which matter most, once `rcond * max w′` reaches their `w′`, at or just above 1:
    # `max w′ = 1/min(gap)` can be as large as `2/eps`. (A negative `rcond` means
    # `eps`, which can too.) No cutoff is needed: small eigenvalues of the
    # approximation get `c` close to 1, so they hardly contribute.
    precise = eqx.tree_at(lambda s: s.rcond, solver, 0.0, is_leaf=lambda x: x is None)
    low_rank_state = ((w_prime, u), eqxi.Static((0, hi)), packed_structures)
    # `throw=False`, so that a non-finite result (e.g. from a NaN in the vector) does
    # not raise an error inside an outer solve that does not throw.
    low_rank = invert(scaled, precise, state=low_rank_state, throw=False)
    return IdentityLinearOperator(scaled.in_structure()) - low_rank


def _check_solver(name: str, solver: Any):
    if not isinstance(solver, NystromHEVD):
        raise TypeError(
            f"`lineax.{name}` needs `solver` to be a `lineax.NystromHEVD`, but got "
            f"`{type(solver).__name__}`."
        )


def _inverse_sqrt(diagonal: PyTree) -> PyTree:
    """The diagonal of `D^{-1/2}`, for the (real, positive) diagonal of `D`."""
    return jtu.tree_map(lambda x: (1 / jnp.sqrt(jnp.real(x))).astype(x.dtype), diagonal)


def nystrom_preconditioner(
    operator: AbstractLinearOperator,
    solver: NystromHEVD,
    shift: ArrayLike | AbstractLinearOperator | None = None,
    state: PyTree[Any] = sentinel,
) -> AbstractLinearOperator:
    r"""Returns a preconditioner for [`lineax.CG`][] on `A + D`, where `A` is positive
    semidefinite and `D` is a positive diagonal shift: an approximation `M` of
    `(A + D)⁻¹`, to pass as `options={"preconditioner": M}`.

    For a rank-`r` approximation `U Λ Uᴴ` of the rescaled `D^{-1/2} A D^{-1/2}`, with
    smallest eigenvalue `λ_r`, this is

    $$M = D^{-1/2} \big( (λ_r + 1) U (Λ + I)^{-1} U^\mathrm{H} + (I - U U^\mathrm{H})
    \big) D^{-1/2}.$$

    For `D = μI`, this is the `P⁻¹` of the randomised Nyström preconditioner in equation
    (5.3) of [Frangella, Tropp and Udell (2023)](https://arxiv.org/abs/2110.02820),
    divided by `μ` (which doesn't change the iterates of `CG`). Applying it takes two
    products with an `N × r` matrix.

    It works best if `D^{-1/2} A D^{-1/2}` has at most about `r` eigenvalues much
    larger than 1. Each very small entry of `D` can add a large eigenvalue to it, so a
    non-uniform shift with a few tiny entries needs a larger `r`.

    Gradients through the preconditioner are stopped (as [`lineax.linear_solve`][] does
    for its `preconditioner` option anyway).

    **Arguments:**

    - `operator`: the positive semidefinite operator `A`, tagged as such (see
        [`lineax.positive_semidefinite_tag`][]). If `shift` is `None`, this is instead
        `A + D`, and its diagonal summands are split off as `D`, looking through sums,
        negation, scalings by Python or NumPy numbers (whose sign is known) and
        [`lineax.TaggedLinearOperator`][]s: e.g. `A + mu * IdentityLinearOperator(...)`
        or `A + DiagonalLinearOperator(d)`. `A` is what remains, and must be tagged
        positive semidefinite itself, as tags on a sum don't describe its parts.
    - `solver`: the [`lineax.NystromHEVD`][] that computes the approximation, usually
        with a `target_rank`, which is the rank `r` (otherwise the declared rank of `A`
        is used). Its `key` sets the random vectors. Its `rcond` is only used by the
        checks of `NystromHEVD`.
    - `shift`: the shift `D`: a positive scalar `mu`, for `D = mu I`, or a diagonal
        operator with positive entries (finite and real). Defaults to `None`, to find it
        in `operator`.
    - `state`: optionally, the state of `solver` for `A` (not for `A + D`), as returned
        by `solver.init(A, {})`. It is converted for the shift without new products with
        `A`, so one state serves any number of shifts. If a few entries of `D` are much
        smaller than the others, a converted state can take more iterations (e.g.
        twice as many) than sketching `D^{-1/2} A D^{-1/2}` itself, which is what
        happens without a state.

    **Returns:**

    The preconditioner, a positive semidefinite linear operator.
    """
    name = "nystrom_preconditioner"
    _check_solver(name, solver)
    operator, diagonal = _split(name, operator, shift)
    scaling = _inverse_sqrt(diagonal)
    scaled, scaled_state = _scaled_state(operator, scaling, solver, state)
    scale = DiagonalLinearOperator(scaling)
    core = _core(scaled, solver, scaled_state, sqrt=False)
    return TaggedLinearOperator(scale @ core @ scale, positive_semidefinite_tag)


def normal_nystrom_preconditioner(
    operator: AbstractLinearOperator,
    solver: NystromHEVD,
    shift: ArrayLike | AbstractLinearOperator | None = None,
    state: PyTree[Any] = sentinel,
) -> AbstractLinearOperator:
    r"""Returns a preconditioner for [`lineax.Normal`][] with [`lineax.CG`][], on a tall
    operator `B` whose normal operator `Bᴴ B` is `A + D`, where `A` is positive
    semidefinite and `D` is a positive diagonal shift. For example, in damped least
    squares, `B` stacks `J` on top of `D^{1/2}`, and `A = Jᴴ J`.

    `Normal` turns a preconditioner `S` into `S Sᴴ` for the normal equations, so this is
    a square root of the preconditioner `M` of [`lineax.nystrom_preconditioner`][]:

    $$S = D^{-1/2} \big( \sqrt{λ_r + 1} \, U (Λ + I)^{-1/2} U^\mathrm{H}
    + (I - U U^\mathrm{H}) \big),$$

    with `S Sᴴ = M`. Unlike `M`, `S` is not Hermitian, unless `D` is uniform.

    **Arguments:**

    - `operator`: the positive semidefinite operator `A`, tagged as such (see
        [`lineax.positive_semidefinite_tag`][]). If `shift` is `None`, this is instead
        `A + D`, and its diagonal summands are split off as `D`, looking through sums,
        negation, scalings by Python or NumPy numbers (whose sign is known) and
        [`lineax.TaggedLinearOperator`][]s: e.g. `A + mu * IdentityLinearOperator(...)`
        or `A + DiagonalLinearOperator(d)`. `A` is what remains, and must be tagged
        positive semidefinite itself, as tags on a sum don't describe its parts.
    - `solver`: the [`lineax.NystromHEVD`][] that computes the approximation, usually
        with a `target_rank`, which is the rank `r` (otherwise the declared rank of `A`
        is used). Its `key` sets the random vectors. Its `rcond` is only used by the
        checks of `NystromHEVD`.
    - `shift`: the shift `D`: a positive scalar `mu`, for `D = mu I`, or a diagonal
        operator with positive entries (finite and real). Defaults to `None`, to find it
        in `operator`.
    - `state`: optionally, the state of `solver` for `A` (not for `A + D`), as returned
        by `solver.init(A, {})`. It is converted for the shift without new products with
        `A`, so one state serves any number of shifts. If a few entries of `D` are much
        smaller than the others, a converted state can take more iterations (e.g.
        twice as many) than sketching `D^{-1/2} A D^{-1/2}` itself, which is what
        happens without a state.

    **Returns:**

    The preconditioner, a linear operator.
    """
    name = "normal_nystrom_preconditioner"
    _check_solver(name, solver)
    operator, diagonal = _split(name, operator, shift)
    scaling = _inverse_sqrt(diagonal)
    scaled, scaled_state = _scaled_state(operator, scaling, solver, state)
    core = _core(scaled, solver, scaled_state, sqrt=True)
    return DiagonalLinearOperator(scaling) @ core
