# Preconditioners

[`lineax.CG`][] accepts a preconditioner as `options={"preconditioner": M}`, where `M` is a positive definite operator that approximates the inverse of the operator. [`lineax.nystrom_preconditioner`][] builds one for an operator `A + D`, where `A` is positive semidefinite with quickly decaying eigenvalues (e.g. a kernel matrix, or the Gram matrix `Jᴴ J` of a Jacobian) and `D` is a positive diagonal shift (e.g. noise variances or damping), from a low-rank approximation of the rescaled `D^{-1/2} A D^{-1/2}` computed with [`lineax.NystromHEVD`][]. [`lineax.normal_nystrom_preconditioner`][] builds a square root of it, for [`lineax.Normal`][] with `CG` on a tall operator whose normal operator is `A + D`. See also the [example](../examples/nystrom_preconditioner.ipynb).

::: lineax.nystrom_preconditioner

---

::: lineax.normal_nystrom_preconditioner
