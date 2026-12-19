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

import dataclasses
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from ._operator import AbstractLinearOperator


class _HasRepr:
    def __init__(self, string: str):
        self.string = string

    def __repr__(self):
        return self.string


symmetric_tag = _HasRepr("symmetric_tag")
hermitian_tag = _HasRepr("hermitian_tag")
diagonal_tag = _HasRepr("diagonal_tag")
tridiagonal_tag = _HasRepr("tridiagonal_tag")
unit_diagonal_tag = _HasRepr("unit_diagonal_tag")
lower_triangular_tag = _HasRepr("lower_triangular_tag")
upper_triangular_tag = _HasRepr("upper_triangular_tag")
positive_semidefinite_tag = _HasRepr("positive_semidefinite_tag")
negative_semidefinite_tag = _HasRepr("negative_semidefinite_tag")
semidefinite_tag = _HasRepr("semidefinite_tag")
circulant_tag = _HasRepr("circulant_tag")
partial_isometry_tag = _HasRepr("partial_isometry_tag")


@dataclasses.dataclass(frozen=True)
class RankRangeTag:
    """Marks that an operator's rank lies in the closed interval `[lo, hi]`. Usually
    built by [`lineax.MaxRankTag`][], [`lineax.MinRankTag`][], [`lineax.RankTag`][] or
    [`lineax.full_rank_tag`][]. Use [`lineax.rank_range`][] to query the bounds, and for
    how they propagate through transposition, inversion and composition.

    An operator is considered rank-deficient if
    `lx.max_rank(operator) < min(operator.in_size(), operator.out_size())`. Full-rank
    solvers (e.g. `lx.AutoLinearSolver(well_posed=None/True)`) will raise a `ValueError`
    if asked to solve a rank-deficient system. Rank-deficient solvers MAY make internal
    optimisations based on [`lineax.rank_range`][]:

    - Upper bound: [`lineax.SVD`][] and [`lineax.HEVD`][] truncate to the `hi` largest
        singular values/eigenvalues after decomposition, and raise an error if a
        discarded one is above the `rcond` threshold.
    - Lower bound: [`lineax.SVD`][], [`lineax.HEVD`][], and (with `well_posed=False`)
        [`lineax.Diagonal`][] and [`lineax.Circulant`][] raise an error if fewer than
        `lo` singular values/eigenvalues lie above the `rcond` threshold. They then skip
        masking the spectrum at solve time if the rank is known exactly (for
        [`lineax.Diagonal`][] and [`lineax.Circulant`][], only if it is full). So a
        numerically ill-conditioned operator tagged as full rank raises an error,
        rather than being silently truncated as an untagged operator would be.

    !!! info

        Any internal optimisations made by rank-deficient direct solvers are essentially
        [continuous retraction mappings](https://en.wikipedia.org/wiki/Retraction_(topology))
        of the operator A to another operator Â with rank `<=r`. Therefore, if an
        operator A exceeds `max_rank` (e.g. due to floating point roundoff error, or
        an attempt to obtain a low rank approximation of a full rank matrix), the
        solver solves against Â instead of A. In the case of SVD's singular value
        truncation the retraction mapping is the Frobenius norm projection.

        When differentiating a rank-deficient solve, the tangent dA is orthogonally
        projected onto the tangent space of the rank-r locus at Â (this is what the
        [Moore-Penrose pseudoinverse derivative](https://en.wikipedia.org/wiki/Moore%E2%80%93Penrose_inverse#Derivative)
        computes). Consequently derivatives are also accurate to the same degree
        that A is approximately rank r.

    **Arguments:**

    - `lo`: lower bound on the rank. Defaults to `0`.
    - `hi`: upper bound on the rank. Defaults to `None`.

    `None` means the bound given by the operator's shape, `min(in_size, out_size)`: so
    `lo=None` declares full rank, and `hi=None` leaves the upper bound unconstrained. A
    lower bound that cannot be met (above the operator's size, or above an upper bound
    from another tag or from composition) raises a `ValueError` when the rank is
    resolved. An upper bound above the operator's size is simply capped at it.
    """

    lo: int | None = 0
    hi: int | None = None

    def __post_init__(self):
        if self.lo is not None and (not isinstance(self.lo, int) or self.lo < 0):
            raise ValueError(
                "RankRangeTag.lo must be a non-negative integer or None, got "
                f"{self.lo!r}"
            )
        # `lo=None` depends on the operator's size, so whether `hi` can be met is only
        # checked once that is known (in `resolve_rank_range`).
        lo = 0 if self.lo is None else self.lo
        if self.hi is not None and (not isinstance(self.hi, int) or self.hi < lo):
            raise ValueError(
                "RankRangeTag.hi must be a non-negative integer >= lo, got "
                f"hi={self.hi!r}, lo={self.lo!r}"
            )

    def __repr__(self):
        if self.lo is None:
            if self.hi is None:
                return "full_rank_tag"
            return f"rank_range_tag(None, {self.hi})"
        if self.lo == self.hi:
            return f"rank_tag({self.lo})"
        if self.hi is None:
            if self.lo == 0:
                return "rank_range_tag()"
            return f"min_rank_tag({self.lo})"
        if self.lo == 0:
            return f"max_rank_tag({self.hi})"
        return f"rank_range_tag({self.lo}, {self.hi})"


def MaxRankTag(r: int) -> RankRangeTag:
    """Marks that an operator's rank is no more than `r`. Shorthand for
    `RankRangeTag(hi=r)`; see [`lineax.RankRangeTag`][] for how rank bounds are
    propagated and used. Use [`lineax.max_rank`][] to query the bound.

    `MaxRankTag(0)` is valid, and represents the zero operator.

    **Arguments:**

    - `r`: non-negative integer upper bound on the rank.
    """
    return RankRangeTag(hi=r)


def MinRankTag(r: int) -> RankRangeTag:
    """Marks that an operator's rank is at least `r`. Shorthand for
    `RankRangeTag(lo=r)`; see [`lineax.RankRangeTag`][] for how rank bounds are
    propagated and used. Use [`lineax.min_rank`][] to query the bound.

    **Arguments:**

    - `r`: non-negative integer lower bound on the rank.
    """
    return RankRangeTag(lo=r)


def RankTag(r: int) -> RankRangeTag:
    """Marks that an operator's rank is exactly `r`. Shorthand for
    `RankRangeTag(lo=r, hi=r)`; see [`lineax.RankRangeTag`][] for how rank bounds are
    propagated and used.

    **Arguments:**

    - `r`: the non-negative integer rank.
    """
    return RankRangeTag(lo=r, hi=r)


full_rank_tag = RankRangeTag(lo=None)

# A bundle rather than a tag of its own: `as_frozenset` flattens it into its members,
# which each already propagate through transposition and inversion.
unitary_tag = frozenset({partial_isometry_tag, full_rank_tag})


def _combine_rank_tags(tags: frozenset[object]) -> RankRangeTag | None:
    rank_tags = [t for t in tags if isinstance(t, RankRangeTag)]
    if not rank_tags:
        return None
    his = [t.hi for t in rank_tags if t.hi is not None]
    hi = min(his) if his else None
    if any(t.lo is None for t in rank_tags):
        # Full rank. The operator's size isn't known here, so whether `hi` permits it
        # is checked once it is (in `resolve_rank_range`).
        return RankRangeTag(None, hi)
    lo = max(t.lo for t in rank_tags if t.lo is not None)
    if hi is not None and lo > hi:
        raise ValueError(
            f"The rank tags {sorted(map(repr, rank_tags))} contradict each other: they "
            f"require rank at least {lo} but at most {hi}."
        )
    return RankRangeTag(lo, hi)


def tags_from_checks(operator: "AbstractLinearOperator") -> frozenset[object]:
    """Inspects an operator using all standard property checks and
    returns a frozenset of the tags that apply to it.

    This is the canonical way to collect the full set of tags for any operator,
    regardless of whether that operator stores its properties as an explicit `.tags`
    frozenset or encodes them structurally (e.g. a `DiagonalLinearOperator`
    is always diagonal).

    **Arguments:**

    - `operator`: the linear operator to inspect.

    **Returns:**

    A `frozenset` of tags.
    """
    # Lazy import to avoid a circular dependency: _operator.py imports _tags.py
    # at module level, so we defer the reverse import to call time when both
    # modules are fully initialised.
    from ._operator import (
        has_unit_diagonal,
        is_circulant,
        is_diagonal,
        is_hermitian,
        is_lower_triangular,
        is_negative_semidefinite,
        is_partial_isometry,
        is_positive_semidefinite,
        is_semidefinite,
        is_symmetric,
        is_tridiagonal,
        is_upper_triangular,
        rank_range,
    )

    tags: set[object] = {
        tag
        for check, tag in [
            (is_symmetric, symmetric_tag),
            (is_hermitian, hermitian_tag),
            (is_diagonal, diagonal_tag),
            (is_lower_triangular, lower_triangular_tag),
            (is_upper_triangular, upper_triangular_tag),
            (is_positive_semidefinite, positive_semidefinite_tag),
            (is_negative_semidefinite, negative_semidefinite_tag),
            (is_semidefinite, semidefinite_tag),
            (has_unit_diagonal, unit_diagonal_tag),
            (is_tridiagonal, tridiagonal_tag),
            (is_circulant, circulant_tag),
            (is_partial_isometry, partial_isometry_tag),
        ]
        if check(operator)
    }
    dim_bound = min(operator.in_size(), operator.out_size())
    lo, hi = rank_range(operator)
    # verify that adding a rank tag wouldn't be redundant
    if lo > 0 or hi < dim_bound:
        tags.add(RankRangeTag(lo, hi))
    return frozenset(tags)


transpose_tags_rules = []


for tag in (
    symmetric_tag,
    hermitian_tag,
    unit_diagonal_tag,
    diagonal_tag,
    positive_semidefinite_tag,
    negative_semidefinite_tag,
    semidefinite_tag,
    tridiagonal_tag,
    circulant_tag,
    partial_isometry_tag,
):

    @transpose_tags_rules.append
    def _(tags: frozenset[object], tag=tag):
        if tag in tags:
            return tag


@transpose_tags_rules.append
def _(tags: frozenset[object]):
    if lower_triangular_tag in tags:
        return upper_triangular_tag


@transpose_tags_rules.append
def _(tags: frozenset[object]):
    if upper_triangular_tag in tags:
        return lower_triangular_tag


# Rank bounds are invariant under transposition. Multiple rank tags are combined into
# the single tightest one.
transpose_tags_rules.append(_combine_rank_tags)


def transpose_tags(tags: frozenset[object]):
    """Lineax uses "tags" to declare that a particular linear operator exhibits some
    property, e.g. symmetry.

    This function takes in a collection of tags representing a linear operator, and
    returns a collection of tags that should be associated with the transpose of that
    linear operator.

    **Arguments:**

    - `tags`: a `frozenset` of tags.

    **Returns:**

    A `frozenset` of tags.
    """
    if symmetric_tag in tags:
        return tags
    new_tags = []
    for rule in transpose_tags_rules:
        out = rule(tags)
        if out is not None:
            new_tags.append(out)
    return frozenset(new_tags)


invert_tags_rules = []


for tag in (
    symmetric_tag,
    hermitian_tag,
    diagonal_tag,
    lower_triangular_tag,
    upper_triangular_tag,
    positive_semidefinite_tag,
    negative_semidefinite_tag,
    semidefinite_tag,
    circulant_tag,
    partial_isometry_tag,
):

    @invert_tags_rules.append
    def _(tags: frozenset[object], tag=tag):
        if tag in tags:
            return tag


@invert_tags_rules.append
def _(tags: frozenset[object]):
    if unit_diagonal_tag in tags and (
        diagonal_tag in tags
        or lower_triangular_tag in tags
        or upper_triangular_tag in tags
    ):
        return unit_diagonal_tag


# Rank bounds are invariant under (pseudo)inversion.
invert_tags_rules.append(_combine_rank_tags)


# tridiagonal_tag intentionally absent: inverse of tridiagonal matrix generally dense.


def invert_tags(
    tags: frozenset[object], dim_bound: int | None = None
) -> frozenset[object]:
    """Lineax uses "tags" to declare that a particular linear operator exhibits some
    property, e.g. symmetry.

    This function takes in a collection of tags representing a linear operator, and
    returns a collection of tags that should be associated with the (pseudo)inverse
    of that linear operator.

    Most structural properties are preserved by inversion (symmetric, diagonal,
    triangular, positive/negative semidefinite, partial isometry).  Notable exceptions:

    - `tridiagonal_tag` is **not** preserved — the inverse of a tridiagonal matrix
      is generally dense.
    - `unit_diagonal_tag` is only preserved when the operator is also diagonal or
      triangular.
    - `lower_triangular_tag` and `upper_triangular_tag` are not preserved when the
      rank tags give a maximum rank below `dim_bound` — the pseudoinverse of a
      rank-deficient triangular operator is generally not triangular.

    **Arguments:**

    - `tags`: a `frozenset` of tags.
    - `dim_bound`: the bound on the operator's rank given by its shape,
        `min(in_size, out_size)`, if known. Without it, whether a maximum rank from the
        rank tags is below full rank is not known, and the triangular tags are kept.

    **Returns:**

    A `frozenset` of tags.
    """
    new_tags = []
    for rule in invert_tags_rules:
        out = rule(tags)
        if out is not None:
            new_tags.append(out)
    rank_tag = _combine_rank_tags(tags)
    if (
        dim_bound is not None
        and rank_tag is not None
        and rank_tag.hi is not None
        and rank_tag.hi < dim_bound
    ):
        return frozenset(new_tags) - {lower_triangular_tag, upper_triangular_tag}
    return frozenset(new_tags)
