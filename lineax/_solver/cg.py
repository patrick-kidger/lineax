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

import warnings
from collections.abc import Callable
from typing import Any, TypeAlias

import jax.lax as lax
import jax.numpy as jnp
import jax.tree_util as jtu
from equinox.internal import ω
from jaxtyping import Array, PyTree, Scalar

from .._misc import structure_equal, tree_where
from .._norm import max_norm, tree_dot, two_norm
from .._operator import (
    AbstractLinearOperator,
    conj,
    is_positive_semidefinite,
    is_semidefinite,
    linearise,
)
from .._solution import RESULTS
from .base import AbstractLinearSolver
from .misc import check_rank_compat, preconditioner_and_y0
from .normal import Normal


_CGState: TypeAlias = AbstractLinearOperator


# TODO(kidger): this is pretty slow to compile.
# - CG evaluates `operator.mv` three times.
# Possibly this can be cheapened a bit somehow?
class CG(AbstractLinearSolver[_CGState]):
    """Conjugate gradient solver for linear systems.

    The operator should be positive or negative definite.

    Equivalent to `scipy.sparse.linalg.cg`.

    This supports the following `options` (as passed to
    `lx.linear_solve(..., options=...)`).

    - `preconditioner`: A positive definite [`lineax.AbstractLinearOperator`][]
        to be used as preconditioner. Defaults to
        [`lineax.IdentityLinearOperator`][]. This method uses left preconditioning,
        so it is the preconditioned residual that is minimized, though the actual
        termination criteria uses the un-preconditioned residual.

    - `y0`: The initial estimate of the solution to the linear system. Defaults to all
        zeros.

    """

    rtol: float
    atol: float
    norm: Callable[[PyTree], Scalar] = max_norm
    stabilise_every: int | None = 10
    max_steps: int | None = None

    def __check_init__(self):
        if isinstance(self.rtol, (int, float)) and self.rtol < 0:
            raise ValueError("Tolerances must be non-negative.")
        if isinstance(self.atol, (int, float)) and self.atol < 0:
            raise ValueError("Tolerances must be non-negative.")

        if isinstance(self.atol, (int, float)) and isinstance(self.rtol, (int, float)):
            if self.atol == 0 and self.rtol == 0 and self.max_steps is None:
                raise ValueError(
                    "Must specify `rtol`, `atol`, or `max_steps` (or some combination "
                    "of all three)."
                )

    def init(self, operator: AbstractLinearOperator, options: dict[str, Any]):
        check_rank_compat(self, operator)
        del options
        if not structure_equal(operator.in_structure(), operator.out_structure()):
            raise ValueError(
                "`CG()` may only be used for linear solves with square matrices."
            )
        if not is_semidefinite(operator):
            raise ValueError(
                "`CG()` may only be used for (semi)definite linear operators"
            )
        # Note that we do not need to know *which* sign the operator has: the CG
        # recurrence in `compute` is invariant under `(A, b) -> (-A, -b)`. Substituting
        # `r -> -r`, `p -> -p`, `z -> -z` leaves `gamma`, `beta`, `diff` and every norm
        # in the termination check unchanged, and flips `alpha` and `inner_prod`
        # together, so the iterates -- and hence the solution -- are identical either
        # way. (This is why a negative semidefinite operator needs neither negating here
        # nor a compensating negation of the solution.)
        return linearise(operator)

    # This differs from jax.scipy.sparse.linalg.cg in:
    # 1. Every few steps, and before stopping, we calculate the residual directly,
    #    rather than by cheaply using the existing quantities. This improves numerical
    #    stability, and means that convergence is judged by the true residual.
    # 2. We use a more sophisticated termination condition. To begin with we have an
    #    rtol and atol in the conventional way, inducing a vector-valued scale. This is
    #    then checked in both the `y` and `b` domains (for `Ay = b`).
    # 3. We return the number of steps, and whether or not the solve succeeded, as
    #    additional information.
    # 4. We don't try to support complex numbers. (Yet.)
    def compute(
        self, state: _CGState, vector: PyTree[Array], options: dict[str, Any]
    ) -> tuple[PyTree[Array], RESULTS, dict[str, Any]]:
        operator = state
        preconditioner, y0 = preconditioner_and_y0(operator, vector, options)
        if not is_positive_semidefinite(preconditioner):
            raise ValueError("The preconditioner must be positive definite.")
        leaves, _ = jtu.tree_flatten(vector)
        size = sum(leaf.size for leaf in leaves)
        if self.max_steps is None:
            max_steps = 10 * size  # Copied from SciPy!
        else:
            max_steps = self.max_steps
        eps = jnp.finfo(jnp.result_type(*leaves)).eps
        has_scale = not (
            isinstance(self.atol, (int, float))
            and isinstance(self.rtol, (int, float))
            and self.atol == 0
            and self.rtol == 0
        )
        if has_scale:
            b_scale = self.atol + self.rtol * self.norm(vector)

        def not_converged(r, diff, y):
            # The primary tolerance check.
            # Given Ay=b, then we have to be doing better than `scale` in both
            # the `y` and the `b` spaces.
            if has_scale:
                # Standard relative-residual stopping rule: ‖r‖ ≤ atol + rtol·‖b‖
                # (and likewise for the increment in the `y` space). Note this uses
                # scalar norms, *not* an elementwise `atol + rtol·|b|` scale: the
                # latter is unsatisfiable for wide-dynamic-range `b`, where the
                # round-off floor of large components exceeds the absolute tolerance
                # demanded of small ones, yielding spurious non-convergence.
                y_scale = self.atol + self.rtol * self.norm(y)
                b_unconverged = self.norm(r) > b_scale  # pyright: ignore
                y_unconverged = self.norm(diff) > y_scale
                return b_unconverged | y_unconverged
            else:
                return True

        # The iteration is split into two nested loops. The inner loop is the CG
        # recurrence, which updates the residual cheaply (`r - alpha Ap`) rather than
        # computing `b - Ay`. Through rounding this drifts from the true residual, so
        # it can claim convergence that `y` has not reached, especially when the
        # tolerance is close to what the precision can attain. So the inner loop
        # returns to the outer loop when it claims convergence, and every
        # `stabilise_every` steps. The outer loop computes the true residual, stops
        # only if that has converged, and otherwise redoes the end of the last step
        # from it (on its first iteration, this is the initialisation). `operator.mv`
        # is compiled twice, with no `lax.cond`.

        def cond_fun(value):
            diff, y, r, _, gamma, step, _, _, start = value
            out = gamma > 0
            out = out & (step < max_steps)
            out = out & not_converged(r, diff, y)
            if self.stabilise_every is not None:
                # Return to the outer loop every `stabilise_every` steps (but not
                # straight away), to recompute the residual the "expensive" way, so as
                # to correct numerical rounding errors. E.g. see B.2 of
                # https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf
                out = out & ((step == start) | (step % self.stabilise_every != 0))
            return out

        def body_fun(value):
            _, y, r, p, gamma, step, _, _, start = value
            mat_p = operator.mv(p)
            inner_prod = tree_dot(mat_p, p)
            alpha = gamma / inner_prod
            # A vanishing `<p, Ap>` means the operator is singular or indefinite along
            # `p`, and the step is meaningless. Judge "vanishing" against the rounding
            # error of the dot product, `~ eps ‖p‖ ‖Ap‖` (as `BiCGStab` does), so that
            # the check is invariant both to rescaling the operator and to the problem
            # size. For a definite operator `|<p, Ap>| / (‖p‖ ‖Ap‖) >= 2 √cond /
            # (1 + cond)`, so this only fires on a genuine breakdown.
            alpha = tree_where(
                jnp.abs(inner_prod) > eps * two_norm(p) * two_norm(mat_p),
                alpha,
                jnp.nan,  # pyright: ignore
            )
            diff = (alpha * p**ω).ω
            y = (y**ω + diff**ω).ω
            step = step + 1
            r = (r**ω - alpha * mat_p**ω).ω

            z = preconditioner.mv(r)
            gamma_prev = gamma
            gamma = tree_dot(z, r)
            beta = gamma / gamma_prev
            # `p` and `gamma_prev` are kept for the outer loop, which may redo this
            # last update from the true residual.
            p_prev = p
            p = (z**ω + beta * p**ω).ω
            return diff, y, r, p, gamma, step, p_prev, gamma_prev, start

        def outer_cond(value):
            *_, stop = value
            return jnp.invert(stop)

        def outer_body(value):
            diff, y, _, r_updated, _, p_prev, gamma_prev, step, _ = value
            r = (vector**ω - operator.mv(y) ** ω).ω
            z = preconditioner.mv(r)
            gamma = tree_dot(z, r)
            # As in `cond_fun`, stop if `gamma > 0` fails: this includes `gamma = 0`, an
            # exact solution, and a non-finite `gamma`.
            converged = jnp.invert(not_converged(r, diff, y))
            stop = converged | jnp.invert(gamma > 0) | (step >= max_steps)
            # After a scheduled stabilisation, continue the recurrence from the true
            # residual, unless it has drifted far from the updated one: continuing can
            # then diverge, as rounding error dominates. So restart (drop the search
            # direction) instead, as also when the true residual did not confirm a
            # claim of convergence.
            if self.stabilise_every is None:
                continue_recurrence = jnp.array(False)
            else:
                scheduled = (step > 0) & (step % self.stabilise_every == 0)
                drift = two_norm((r**ω - r_updated**ω).ω)
                claimed = jnp.invert(not_converged(r_updated, diff, y))
                continue_recurrence = (
                    scheduled & jnp.invert(claimed) & (drift <= 0.25 * two_norm(r))
                )
            beta = jnp.where(continue_recurrence, gamma / gamma_prev, 0)
            p = (z**ω + beta * p_prev**ω).ω
            initial_value = (diff, y, r, p, gamma, step, p_prev, gamma_prev, step)
            diff, y, r_updated, _, _, step, p_prev, gamma_prev, _ = lax.while_loop(
                cond_fun, body_fun, initial_value
            )
            # If `stop`, then `cond_fun` is already false, so the returned `r` is the
            # true residual of the returned `y`.
            return (
                diff,
                y,
                r,
                r_updated,
                gamma,
                p_prev,
                gamma_prev,
                step,
                stop,
            )

        zeros = ω(y0).call(jnp.zeros_like).ω
        initial_value = (
            ω(y0).call(lambda x: jnp.full_like(x, jnp.inf)).ω,  # diff
            y0,
            zeros,  # true residual
            zeros,  # updated residual
            jnp.array(1.0),  # gamma
            zeros,  # p_prev: zero, so that the first outer iteration takes `p = z`
            jnp.array(1.0),  # gamma_prev
            0,  # step
            jnp.array(False),  # stop
        )
        diff, solution, residual, _, gamma, _, _, num_steps, _ = lax.while_loop(
            outer_cond, outer_body, initial_value
        )

        max_steps_reached = num_steps == max_steps
        stopped_early = jnp.array(False)
        if has_scale:
            converged = jnp.invert(not_converged(residual, diff, solution))
            # Zero gamma stops the recurrence; there is no next update to
            # confirm convergence in solution space. Still check the residual.
            exact = (gamma == 0) & (self.norm(residual) <= b_scale)  # pyright: ignore
            converged = converged | exact
            max_steps_reached = max_steps_reached & jnp.invert(converged)
            # Stopped early without converging: `gamma <= 0`, which (for a positive
            # definite preconditioner) means a breakdown.
            stopped_early = jnp.invert(converged) & (num_steps < max_steps)

        if self.max_steps is None:
            result = RESULTS.where(
                max_steps_reached, RESULTS.singular, RESULTS.successful
            )
        elif has_scale:
            result = RESULTS.where(
                max_steps_reached, RESULTS.max_steps_reached, RESULTS.successful
            )
        else:
            result = RESULTS.successful
        result = RESULTS.where(stopped_early, RESULTS.breakdown, result)

        stats = {"num_steps": num_steps, "max_steps": self.max_steps}
        return solution, result, stats

    def transpose(
        self, state: _CGState, options: dict[str, Any]
    ) -> tuple[_CGState, dict[str, Any]]:
        transpose_options = {}
        if "preconditioner" in options:
            transpose_options["preconditioner"] = options["preconditioner"].T
        return state.T, transpose_options

    def conj(
        self, state: _CGState, options: dict[str, Any]
    ) -> tuple[_CGState, dict[str, Any]]:
        conj_options = {}
        if "preconditioner" in options:
            conj_options["preconditioner"] = conj(options["preconditioner"])
        return conj(state), conj_options

    def assume_full_rank(self):
        return True


CG.__init__.__doc__ = r"""**Arguments:**

- `rtol`: Relative tolerance for terminating solve.
- `atol`: Absolute tolerance for terminating solve.
- `norm`: The norm to use when computing whether the error falls within the tolerance.
    Defaults to the max norm.
- `stabilise_every`: The conjugate gradient is an iterative method that produces
    candidate solutions $x_1, x_2, \ldots$, and terminates once $r_i = \| Ax_i - b \|$
    is small enough. For computational efficiency, the values $r_i$ are computed using
    other internal quantities, and not by directly evaluating the formula above.
    However, this computation of $r_i$ is susceptible to drift due to limited
    floating-point precision. Every `stabilise_every` steps, then $r_i$ is computed
    directly using the formula above, in order to stabilise the computation. (It is
    also always computed directly before terminating, so that the tolerance is checked
    against the true residual. `stabilise_every=None` disables only the periodic
    recomputation.)
- `max_steps`: The maximum number of iterations to run the solver for. If more steps
    than this are required, then the solve is halted with a failure.
"""


def NormalCG(*args, **kwargs):
    """Deprecated helper function. Use `lx.Normal(lx.CG(...))` instead.

    !!! warning "Deprecated"
        `NormalCG(...)` is deprecated in favour of `lx.Normal(lx.CG(...))`.
        This will be removed in some future version of Lineax.
    """
    warnings.warn(
        "`NormalCG(...)` is deprecated in favour of `lx.Normal(lx.CG(...))`. "
        "This will be removed in some future version of Lineax.",
        DeprecationWarning,
        stacklevel=2,
    )
    return Normal(CG(*args, **kwargs))
