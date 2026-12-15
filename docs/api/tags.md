# Tags

Lineax offers a way to "tag" linear operators as exhibiting certain properties, e.g. that they are positive semidefinite.

If a linear operator is known to have a particular property, then this can be used to dispatch to a more efficient implementation, e.g. when solving a linear system.

Generally speaking, tags are an *optional* tool that can be used to improve your run time and/or compile time, by statically telling the linear solvers what properties they may assume about your system. However, if misused then you may find that the wrong result is silently returned.

In this way they are analogous to flags like `scipy.linalg.solve(..., assume_a="pos")`.

!!! Example

    ```python
    # Some rank-2 JAX array.
    matrix = ...
    # Some rank-1 JAX array.
    vector = ...

    # Declare that this matrix is positive semidefinite.
    operator = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)

    # This tag is used to dispatch to a maximally-efficient linear solver.
    # In this case, a Cholesky solver is used:
    solution = lx.linear_solve(operator, vector)

    # Whether operators are tagged can be checked:
    assert lx.is_positive_semidefinite(operator)
    ```

!!! Warning

    Be careful, only the tag is actually checked, not the actual value of the matrix:
    ```python
    # Not a positive semidefinite matrix
    matrix = jax.numpy.array([[1, 2], [3, 4]])

    operator = lx.MatrixLinearOperator(matrix, lx.positive_semidefinite_tag)
    lx.is_positive_semidefinite(operator)  # True
    lx.linear_solve(operator, vector)  # Returns the wrong solution!
    ```

Tags describe the operator as a matrix, i.e. acting on its flattened input and output (as returned by `operator.as_matrix()`). The one thing that *is* checked is whether a tag is possible for an operator of that shape: an error is raised when the operator is constructed if a symmetric, Hermitian or (semi)definite operator has different input and output structures, or if a diagonal, tridiagonal or circulant operator is not square.

Of the built-in operators: [`lineax.MatrixLinearOperator`][], [`lineax.PyTreeLinearOperator`][], [`lineax.JacobianLinearOperator`][], [`lineax.FunctionLinearOperator`][], [`lineax.TaggedLinearOperator`][] directly support a `tags` argument that mark them as having certain characteristics:
```python
operator = lx.MatrixLinearOperator(matrix, lx.symmetric_tag)
```

You can pass multiple tags at once:
```python
operator = lx.MatrixLinearOperator(matrix, (lx.symmetric_tag, lx.unit_diagonal_tag))
```

Other linear operators can be wrapped into a [`lineax.TaggedLinearOperator`][] if necessary:
```python
operator = lx.MatrixLinearOperator(...)
symmetric_operator = operator + operator.T
lx.is_symmetric(symmetric_operator)  # False
symmetric_operator = lx.TaggedLinearOperator(symmetric_operator, lx.symmetric_tag)
lx.is_symmetric(symmetric_operator)  # True
```

Some linear operators are known to exhibit certain properties by construction, and need no additional tags:
```python
lx.is_symmetric(lx.DiagonalLinearOperator(...))  # True
lx.is_positive_semidefinite(lx.IdentityLinearOperator(...))  # True
```

## List of available tags

::: lineax.symmetric_tag

Marks that an operator is symmetric. (As a matrix, $A = A^\intercal$.) For real operators this coincides with `lineax.hermitian_tag`.

---

::: lineax.hermitian_tag

Marks that an operator is Hermitian (self-adjoint). (As a matrix, $A = A^*$, the conjugate transpose.) For real operators this coincides with `lineax.symmetric_tag`.

---

::: lineax.diagonal_tag

Marks that an operator is diagonal. (As a matrix, it must have zeros in the off-diagonal entries.)

For example, the default solver for [`lineax.linear_solve`][] uses this to dispatch to [`lineax.Diagonal`][] as the solver.

---

::: lineax.tridiagonal_tag

Marks that an operator is tridiagonal. (As a square matrix, it must have zeros everywhere except on the main diagonal and the diagonals immediately above and below it.)

For example, the default solver for [`lineax.linear_solve`][] uses this to dispatch to [`lineax.Tridiagonal`][] as the solver.

---

::: lineax.circulant_tag

Marks that an operator is circulant. (As a square matrix $A$ of size $n$, then each column is the previous one rolled downwards, wrapping around: $A_{ij} = c_{(i - j) \bmod n}$, where the vector $c$ is the first column.)

For example, the default solver for [`lineax.linear_solve`][] uses this to dispatch to [`lineax.Circulant`][] as the solver.

---

::: lineax.unit_diagonal_tag

Marks that an operator has $1$ for every diagonal element. (As a matrix $A$, then it must have $A_{ii} = 1$ for all $i$.) Note that the whole matrix need not be diagonal.

For example, [`lineax.Triangular`][] uses this to cheapen its solve.

---

::: lineax.lower_triangular_tag

Marks that an operator is lower triangular. (As a matrix $A$, then it must have $A_{ij} = 0 for all $i < j$.) Note that the diagonal may still have nonzero entries.

For example, the default solver for [`lineax.linear_solve`][] uses this to dispatch to [`lineax.Triangular`][] as the solver.

---

::: lineax.upper_triangular_tag

Marks that an operator is upper triangular. (As a matrix $A$, then it must have $A_{ij} = 0 for all $i > j$.) Note that the diagonal may still have nonzero entries.

For example, the default solver for [`lineax.linear_solve`][] uses this to dispatch to [`lineax.Triangular`][] as the solver.

---

::: lineax.positive_semidefinite_tag

Marks that an operator is positive **semidefinite**.

For example, the default solver for [`lineax.linear_solve`][] uses this to dispatch to [`lineax.Cholesky`][] as the solver.

---

::: lineax.negative_semidefinite_tag

Marks that an operator is negative **semidefinite**.

For example, the default solver for [`lineax.linear_solve`][] uses this to dispatch to [`lineax.Cholesky`][] as the solver.

---

::: lineax.semidefinite_tag

Marks that an operator is positive or negative **semidefinite**, without committing to which. This is for operators whose sign is not known statically -- for example after multiplying a `positive_semidefinite_tag` operator by a scalar whose sign is only known at runtime.

For example, the default solver for [`lineax.linear_solve`][] uses this to dispatch to [`lineax.Cholesky`][] as the solver, which resolves the sign from the matrix diagonal. ([`lineax.CG`][] accepts it too, and does not need the sign at all.)

---

::: lineax.partial_isometry_tag

Marks that an operator is a **partial isometry** (i.e. every singular value is zero or one, or equivalently, an operator's adjoint is its pseudoinverse: $A A^\mathrm{H} A = A$). This includes orthogonal/unitary matrices, matrices with orthonormal columns or rows, orthogonal projectors, and permutation and selection matrices.

For example, [`lineax.linear_solve`][] uses this to skip factorising the operator altogether, since the pseudoinverse of a partial isometry is its conjugate transpose, and [`lineax.slogdet`][] uses it to return `logabsdet = 0` without factorising.

A partial isometry may be singular (e.g. a projector), which a solver that assumes full rank (such as the default `lineax.AutoLinearSolver(well_posed=True)`) would report. So with such a solver, this shortcut is only taken if the operator is also tagged full rank, e.g. with [`lineax.unitary_tag`][]; otherwise the solver runs as usual. With such a solver, a partial isometry that is also tagged semidefinite raises an error at trace time, unless it is tagged full rank, as then it could only be `±I`.

---

::: lineax.unitary_tag

Marks that an operator is **unitary** (orthogonal, if real), or more generally a full-rank partial isometry: a square unitary matrix, or a matrix with orthonormal columns or rows. This is a bundle of [`lineax.partial_isometry_tag`][] and [`lineax.full_rank_tag`][], and is flattened into them when passed as a tag, e.g. `tags=(lx.unitary_tag, lx.symmetric_tag)`.

With it, [`lineax.linear_solve`][] and [`lineax.slogdet`][] skip factorising the operator under any solver, including the default one.

---

::: lineax.full_rank_tag

Marks that an operator has **full rank**, i.e. rank `min(in_size, out_size)`. This is a shorthand for `lineax.RankRangeTag(lo=None)` (see below).

Some solvers that handle rank deficiency (e.g. [`lineax.SVD`][], [`lineax.HEVD`][]) check this claim against their `rcond` cutoff, and raise if it fails. See [`lineax.RankRangeTag`][] for details.

---

::: lineax.MaxRankTag

---

::: lineax.MinRankTag

---

::: lineax.RankTag

---

::: lineax.RankRangeTag
    options:
      members: false
