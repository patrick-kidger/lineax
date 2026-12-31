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

import importlib.metadata

from . import internal as internal
from ._determinant import (
    determinant as determinant,
    slogdet as slogdet,
)
from ._inv_quad import inv_quad as inv_quad
from ._operator import (
    AbstractLinearOperator as AbstractLinearOperator,
    AbstractTaggedLinearOperator as AbstractTaggedLinearOperator,
    AddLinearOperator as AddLinearOperator,
    CirculantLinearOperator as CirculantLinearOperator,
    ComposedLinearOperator as ComposedLinearOperator,
    conj as conj,
    diagonal as diagonal,
    DiagonalLinearOperator as DiagonalLinearOperator,
    DivLinearOperator as DivLinearOperator,
    first_column as first_column,
    FunctionLinearOperator as FunctionLinearOperator,
    has_unit_diagonal as has_unit_diagonal,
    IdentityLinearOperator as IdentityLinearOperator,
    is_circulant as is_circulant,
    is_diagonal as is_diagonal,
    is_full_rank as is_full_rank,
    is_hermitian as is_hermitian,
    is_lower_triangular as is_lower_triangular,
    is_negative_semidefinite as is_negative_semidefinite,
    is_partial_isometry as is_partial_isometry,
    is_positive_semidefinite as is_positive_semidefinite,
    is_semidefinite as is_semidefinite,
    is_symmetric as is_symmetric,
    is_tridiagonal as is_tridiagonal,
    is_unitary as is_unitary,
    is_upper_triangular as is_upper_triangular,
    JacobianLinearOperator as JacobianLinearOperator,
    linearise as linearise,
    materialise as materialise,
    MatrixLinearOperator as MatrixLinearOperator,
    max_rank as max_rank,
    min_rank as min_rank,
    MulLinearOperator as MulLinearOperator,
    NegLinearOperator as NegLinearOperator,
    PyTreeLinearOperator as PyTreeLinearOperator,
    rank_range as rank_range,
    TaggedLinearOperator as TaggedLinearOperator,
    TangentLinearOperator as TangentLinearOperator,
    trace as trace,
    tridiagonal as tridiagonal,
    TridiagonalLinearOperator as TridiagonalLinearOperator,
)
from ._preconditioner import (
    normal_nystrom_preconditioner as normal_nystrom_preconditioner,
    nystrom_preconditioner as nystrom_preconditioner,
)
from ._solution import RESULTS as RESULTS, Solution as Solution
from ._solve import (
    AbstractDirectLinearSolver as AbstractDirectLinearSolver,
    AbstractLinearSolver as AbstractLinearSolver,
    invert as invert,
    linear_solve as linear_solve,
)
from ._solver import (
    AbstractSketchingSolver as AbstractSketchingSolver,
    AutoLinearSolver as AutoLinearSolver,
    BiCGStab as BiCGStab,
    CG as CG,
    Cholesky as Cholesky,
    Circulant as Circulant,
    Diagonal as Diagonal,
    GMRES as GMRES,
    HEVD as HEVD,
    LSMR as LSMR,
    LU as LU,
    Normal as Normal,
    NormalCG as NormalCG,
    NystromHEVD as NystromHEVD,
    QR as QR,
    RandomisedHEVD as RandomisedHEVD,
    RandomisedSVD as RandomisedSVD,
    SVD as SVD,
    Triangular as Triangular,
    Tridiagonal as Tridiagonal,
)
from ._tags import (
    circulant_tag as circulant_tag,
    diagonal_tag as diagonal_tag,
    full_rank_tag as full_rank_tag,
    hermitian_tag as hermitian_tag,
    invert_tags_rules as invert_tags_rules,
    lower_triangular_tag as lower_triangular_tag,
    MaxRankTag as MaxRankTag,
    MinRankTag as MinRankTag,
    negative_semidefinite_tag as negative_semidefinite_tag,
    partial_isometry_tag as partial_isometry_tag,
    positive_semidefinite_tag as positive_semidefinite_tag,
    RankRangeTag as RankRangeTag,
    RankTag as RankTag,
    semidefinite_tag as semidefinite_tag,
    symmetric_tag as symmetric_tag,
    tags_from_checks as tags_from_checks,
    transpose_tags as transpose_tags,
    transpose_tags_rules as transpose_tags_rules,
    tridiagonal_tag as tridiagonal_tag,
    unit_diagonal_tag as unit_diagonal_tag,
    unitary_tag as unitary_tag,
    upper_triangular_tag as upper_triangular_tag,
)


__version__ = importlib.metadata.version("lineax")
