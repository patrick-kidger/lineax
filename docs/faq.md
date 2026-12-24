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
    solver = lx.LU()
    # The LU decomposition is only computed once.
    x = lx.linear_solve(operator, vector, solver).value
    return lx.linear_solve(operator, jnp.tanh(x), solver).value
```

This might not happen inside a loop such as `jax.lax.scan`, and cannot happen outside of JIT or across separate JIT-compiled functions. To be safe, in these cases call [`lineax.AbstractLinearSolver.init`][] yourself (before the loop, if there is one) and pass the result as `lx.linear_solve(..., state=...)`. For example, the chord method:

```python
@jax.jit
def chord(x):
    # Find a root of `fn`, using only the Jacobian at the initial guess.
    operator = lx.MatrixLinearOperator(jax.jacfwd(fn)(x))
    solver = lx.LU()
    # Compute the LU decomposition once, before the loop.
    state = solver.init(operator, options={})

    def step(x, _):
        dx = lx.linear_solve(operator, fn(x), solver, state=state).value
        return x - dx, None

    x, _ = jax.lax.scan(step, x, length=20)
    return x
```

For a real-world use of this, see [`optimistix.Chord`](https://github.com/patrick-kidger/optimistix/blob/main/optimistix/_solver/newton_chord.py).

If all of your vectors are available upfront then use `jax.vmap` instead, as above.

## How do I compute a Gaussian log-likelihood (e.g. the log marginal likelihood of a Gaussian process)?

For a covariance operator `op` (e.g. tagged with [`lineax.positive_semidefinite_tag`][]) and a vector `y`:

```python
-0.5 * (lx.inv_quad(op, y) + lx.slogdet(op)[1] + y.size * jnp.log(2 * jnp.pi))
```

Under `jax.jit`, the factorisation is computed once and shared between both terms.
