# linear_solve

This is the main entry point.

::: lineax.linear_solve

## invert

A convenience function for obtaining the inverse of an operator as a [`lineax.FunctionLinearOperator`][].

::: lineax.invert

## inv_quad

The inverse quadratic form (or dual Hermitian form) $x^\mathrm{H} A^\dagger x$ of a Hermitian operator, which is cheaper to differentiate than a solve followed by an inner product.

::: lineax.inv_quad

## null_space and row_space

These describe which part of a vector $x$ affects $Ax$. The null space (with basis $Z$) holds the directions that $A$ ignores, i.e. $AZ = 0$. The row space (with basis $Y$) holds those orthogonal to them, i.e. $Z^\mathrm{H} Y = 0$, and $AY$ has the same rank as $A$. Both functions return an orthonormal basis, as a linear operator that is applied directly from a solver's factorisation.

For example, use the null space to solve a least-squares problem subject to linear constraints, i.e. minimise $\lVert Ax - b \rVert$ such that $Cx = d$:

```python
x0 = lx.linear_solve(C, d, lx.QR()).value  # One solution to the constraints...
Z = lx.null_space(C)                       # ...and every direction that keeps them.
z = lx.linear_solve(A @ Z, b - A.mv(x0), lx.QR()).value
x = x0 + Z.mv(z)
```

Everything here can be differentiated, with respect to `C` as well.

??? info "Rank-deficient operators"

    If the operator may be rank-deficient then use `solver=lx.AutoLinearSolver(well_posed=False)`. The dimension of the subspace is then only known at runtime, but the shape of the basis must be known in advance, so there may be extra columns, which are zero:

    ```python
    operator = lx.MatrixLinearOperator(jnp.array([[1., 1.], [1., 1.]]))
    solver = lx.AutoLinearSolver(well_posed=False)
    lx.null_space(operator, solver).as_matrix()  # [[0, -0.707], [0, 0.707]]
    ```

    To avoid these, declare the rank if you know it, here with `tags=lx.RankTag(1)`. Otherwise, any operator composed with the basis is rank-deficient too: in the example above, the solve with `A @ Z` would also need `solver=lx.AutoLinearSolver(well_posed=False)`.

??? info "Derivatives"

    Derivatives just work for anything that does not depend on which orthonormal basis is used, like $x$ above or the projections $ZZ^\mathrm{H}$ and $YY^\mathrm{H}$ (for which this gives the [Golub-Pereyra](https://doi.org/10.1137/0710036) formula). Unlike when differentiating an SVD, they stay finite if singular values are repeated.

    The derivative of a basis itself is a matter of convention, as any rotation of it is also a basis. We use the one that does not rotate it within the subspace: $Z^\mathrm{H} \dot{Z} = 0$ and $Y^\mathrm{H} \dot{Y} = 0$. (The exception is the row space of a wide operator with [`lineax.unitary_tag`][], for which $Y$ is simply $A^\mathrm{H}$.)

::: lineax.null_space

---

::: lineax.row_space
