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

from .base import (
    AbstractLinearOperator as AbstractLinearOperator,
    AbstractTaggedLinearOperator as AbstractTaggedLinearOperator,
    conj as conj,
    diagonal as diagonal,
    first_column as first_column,
    has_adjoint_pseudoinverse as has_adjoint_pseudoinverse,
    has_unit_diagonal as has_unit_diagonal,
    in_dtype as in_dtype,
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
    linearise as linearise,
    maps_complex_to_real as maps_complex_to_real,
    maps_real_to_complex as maps_real_to_complex,
    materialise as materialise,
    matmat as matmat,
    max_rank as max_rank,
    min_rank as min_rank,
    partition as partition,
    rank_range as rank_range,
    split_sum as split_sum,
    tridiagonal as tridiagonal,
)
from .binary import (
    AddLinearOperator as AddLinearOperator,
    ComposedLinearOperator as ComposedLinearOperator,
    trace as trace,
)
from .core import (
    FunctionLinearOperator as FunctionLinearOperator,
    JacobianLinearOperator as JacobianLinearOperator,
    MatrixLinearOperator as MatrixLinearOperator,
    PyTreeLinearOperator as PyTreeLinearOperator,
    try_structured_materialise as try_structured_materialise,
)
from .structured import (
    CirculantLinearOperator as CirculantLinearOperator,
    DiagonalLinearOperator as DiagonalLinearOperator,
    IdentityLinearOperator as IdentityLinearOperator,
    TridiagonalLinearOperator as TridiagonalLinearOperator,
)
from .wrapper import (
    DivLinearOperator as DivLinearOperator,
    MulLinearOperator as MulLinearOperator,
    NegLinearOperator as NegLinearOperator,
    TaggedLinearOperator as TaggedLinearOperator,
    TangentLinearOperator as TangentLinearOperator,
)
