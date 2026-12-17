# linear_solve

This is the main entry point.

::: lineax.linear_solve

## invert

A convenience function for obtaining the inverse of an operator as a [`lineax.FunctionLinearOperator`][].

::: lineax.invert

## inverse_quadratic_form

The inverse quadratic form (or dual Hermitian form) $x^\mathrm{H} A^\dagger x$ of a Hermitian operator, which is cheaper to differentiate than a solve followed by an inner product.

::: lineax.inverse_quadratic_form

## null_space and row_space

Lazy orthonormal bases for the null space and row space of an operator, read off a direct solver's factorisation, with derivatives that stay finite at repeated singular values.

::: lineax.null_space

---

::: lineax.row_space
