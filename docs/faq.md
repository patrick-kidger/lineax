# FAQ

## How does this differ from `jax.numpy.solve`, `jax.scipy.{...}` etc.?

Lineax offers several improvements. Most notably:

- Several new solvers. For example, [`lineax.QR`][] has no counterpart in core JAX. (And it is much faster than `jax.numpy.linalg.lstsq`, which is the closest equivalent, and uses an SVD decomposition instead.)

- Several new operators. For example, [`lineax.JacobianLinearOperator`][] has no counterpart in core JAX.

- A consistent API. The built-in JAX operations all differ from each other slightly, and are split across `jax.numpy`, `jax.scipy`, and `jax.scipy.sparse`.

- Numerically stable gradients. The existing JAX implementations will sometimes return `NaN`s!

- Some faster compile times and run times in a few places.

Most of these are because JAX aims to mimic the existing NumPy/SciPy APIs. (I.e. it's not JAX's fault that it doesn't take the approach that Lineax does!)

## How do I represent a {lower, upper} triangular matrix?

Typically: create a full matrix, with the {lower, upper} part containing your values, and the converse {upper, lower} part containing all zeros. Then use, e.g., `operator = lx.MatrixLinearOperator(matrix, lx.lower_triangular_tag)`.

This is the most efficient way to store a triangular matrix in JAX's ndarray-based programming model.

## What about other operations from linear algebra? (Eigenvalues, matrix exponentials, etc.)

See [`jax.numpy.linalg`](https://jax.readthedocs.io/en/latest/jax.numpy.html#module-jax.numpy.linalg) and [`jax.scipy.linalg`](https://jax.readthedocs.io/en/latest/jax.scipy.html#module-jax.scipy.linalg).

## How do I solve multiple systems of equations (i.e. `AX = B`)?

Solvers implemented in Lineax target single systems of linear equations (i.e., `Ax = b`), however, using `jax.vmap` or `equinox.filter_vmap`, it can solve multiple systems with minimal effort.

```python
multi_linear_solve = eqx.filter_vmap(lx.linear_solve, in_axes=(None, 1))
#  or    
multi_linear_solve = jax.vmap(lx.linear_solve, in_axes=(None, 1))
```

## How do I reuse a factorisation across multiple solves?

In most cases, under `jax.jit`, you don't need to do anything: XLA will detect the repeated computation and perform it only once.

```python
@jax.jit
def solve_twice(matrix, vector):
    operator = lx.MatrixLinearOperator(matrix)
    # The LU decomposition is only computed once.
    x = lx.linear_solve(operator, vector, lx.LU()).value
    return lx.linear_solve(operator, jnp.tanh(x), lx.LU()).value
```

The main exceptions are loops (e.g. `jax.lax.scan`) and solves that aren't in the same `jax.jit`. For these, see [`lineax.AbstractLinearSolver.init`][].

## Why do I get an error when differentiating a linear solve, even with `throw=False`?

Differentiating a linear solve needs further linear solves. For example, for `x = A^{-1} b`, reverse-mode autodiff solves `A^T g = ct`, where `ct` is the derivative of the rest of your computation with respect to `x`. This can fail even if the original solve succeeds. As there is nowhere to return its `result`, it always raises an error.

With an iterative solver, first try increasing `max_steps`, using a preconditioner, or loosening the tolerances. To investigate further, you can run the solve for the backward pass yourself:

```python
x = lx.linear_solve(operator, vector, solver).value
ct = jax.grad(rest_of_computation)(x)
solution = lx.linear_solve(operator.T, ct, solver, throw=False)
solution.result  # whether it succeeded
solution.stats  # e.g. the number of steps
solution.value  # the gradient with respect to `vector`
```

If the original solve did not converge, then the derivative is also incorrect, as it assumes that `x` is the exact solution.

If you really want to ignore these errors, then set the environment variable `EQX_ON_ERROR=off`. This turns off every runtime error raised through Equinox, not only those from derivatives, so incorrect results will not be reported.

## How do I compute a Gaussian log-likelihood (e.g. the log marginal likelihood of a Gaussian process)?

For a covariance operator `op` (e.g. tagged with [`lineax.positive_semidefinite_tag`][]) and a vector `y`:

```python
-0.5 * (lx.inv_quad(op, y) + lx.slogdet(op)[1] + y.size * jnp.log(2 * jnp.pi))
```

Under `jax.jit`, the factorisation is computed once and shared between both terms.

## How do I solve a system in which some of the inputs and outputs are real, and others are complex?

Most solvers need the inputs and outputs of the operator to be either all real or all complex. Otherwise, use [`lineax.LSMR`][], or solve for the real and imaginary parts with an equivalent real operator. [`lineax.Normal`][] also works if its inner operator is real and nonsingular, e.g. `lx.Normal(lx.Cholesky())` for a real FFT.

If the inputs are real and the outputs are complex, then split the outputs. This gives the real solution with the smallest residual.

```python
split = lambda x: (jax.tree.map(jnp.real, x), jax.tree.map(jnp.imag, x))
real_operator = lx.FunctionLinearOperator(
    lambda x: split(operator.mv(x)), operator.in_structure()
)
solution = lx.linear_solve(real_operator, split(vector), lx.QR()).value
```

If the inputs are complex and the outputs are real, then split the inputs. There are usually many solutions, and this gives the one with the smallest norm.

```python
real = jax.eval_shape(lambda x: jax.tree.map(jnp.real, x), operator.in_structure())
real_operator = lx.FunctionLinearOperator(
    lambda x: operator.mv(jax.tree.map(jax.lax.complex, *x)), (real, real)
)
real, imag = lx.linear_solve(real_operator, vector, lx.QR()).value
solution = jax.tree.map(jax.lax.complex, real, imag)
```

Sometimes you know that the real and complex parts do not affect each other, e.g. because the operator is block diagonal. Then you can declare every input and output to be complex instead, and likewise make the whole vector complex. Afterwards, take the real part of each solution that should be real.

A product of such operators can still be real, and then it is supported by every solver as usual. For example, if `P` is a Fourier transform of real inputs, then `P.H @ (D @ P)` is a real operator.

!!! warning

    `P.H` only returns the real part of its result, so any imaginary part of the product is silently discarded. In this example the imaginary part is zero if the entries of `D` for each pair of conjugate frequencies are also conjugates, like the eigenvalues of a real matrix. Otherwise the result may not be what you intended, and Lineax may also make incorrect deductions from any tags on `P` and `D`, e.g. about the rank of the product. So take care not to change or discard only one of a pair of eigenvalues.
