# Solvers

If you're not sure what to use, then pick [`lineax.AutoLinearSolver`][] and it will automatically dispatch to an efficient solver depending on what structure your linear operator is declared to exhibit. (See the [tags](./tags.md) page.)

??? abstract "`lineax.AbstractLinearSolver`"

    ::: lineax.AbstractLinearSolver
        options:
            members:
                - init
                - compute
                - transpose
                - conj
                - assume_full_rank

??? abstract "`lineax.AbstractDirectLinearSolver`"

    ::: lineax.AbstractDirectLinearSolver
        options:
            members:
                - slogdet

::: lineax.AutoLinearSolver
    options:
        members:
            - __init__
            - select_solver

---

::: lineax.LU
    options:
        members:
            - __init__

## Least squares solvers

These are capable of solving ill-posed linear problems.

::: lineax.QR
    options:
        members:
            - __init__

---

::: lineax.SVD
    options:
        members:
            - __init__

---

::: lineax.HEVD
    options:
        members:
            - __init__

---

::: lineax.Normal
    options:
        members:
            - __init__

---

::: lineax.LSMR
    options:
        members:
            - __init__


#### Diagonal and Circulant

In addition to these, [`lineax.Diagonal`][] and [`lineax.Circulant`][] with `well_posed=False` (below) also support ill-posed problems.

#### RandomisedSVD and RandomisedHEVD

In addition to these, [`lineax.RandomisedSVD`][] and [`lineax.RandomisedHEVD`][] (below) also support ill-posed problems.

## Sketching solvers

These sketch the operator: they apply it to a few random vectors, and decompose only its projection onto the space that the results span. So they use only matrix-vector products, and suit operators that are declared to be low-rank, with a [`lineax.MaxRankTag`][]. Like the least squares solvers above, they support ill-posed problems.

With a `target_rank` below the declared rank, they solve with a lower-rank approximation of the operator instead: see the warning in [`lineax.AbstractSketchingSolver`][].

??? abstract "`lineax.AbstractSketchingSolver`"

    ::: lineax.AbstractSketchingSolver
        options:
            members: false
            inherited_members: false

::: lineax.RandomisedSVD
    options:
        members:
            - __init__

---

::: lineax.RandomisedHEVD
    options:
        members:
            - __init__

## Iterative solvers

These solvers use only matrix-vector products, and do not require instantiating the whole matrix. This makes them good when used alongside e.g. [`lineax.JacobianLinearOperator`][] or [`lineax.FunctionLinearOperator`][], which only provide matrix-vector products.

!!! warning

    Note that [`lineax.BiCGStab`][] and [`lineax.GMRES`][] may fail to converge on some (typically non-sparse) problems.

::: lineax.CG
    options:
        members:
            - __init__

---

::: lineax.BiCGStab
    options:
        members:
            - __init__

---

::: lineax.GMRES
    options:
        members:
            - __init__

#### LSMR

In addition to these, [`lineax.LSMR`][] (above) is also an iterative method.

#### RandomisedSVD and RandomisedHEVD

[`lineax.RandomisedSVD`][] and [`lineax.RandomisedHEVD`][] (above) are not iterative, but also use only matrix-vector products.

## Structure-exploiting solvers

These require special structure in the operator. (And will throw an error if passed an operator without that structure.) In return, they are able to solve the linear problem much more efficiently.

::: lineax.Cholesky
    options:
        members:
            - __init__

---

::: lineax.Diagonal
    options:
        members:
            - __init__

---

::: lineax.Triangular
    options:
        members:
            - __init__

---

::: lineax.Tridiagonal
    options:
        members:
            - __init__

---

::: lineax.Circulant
    options:
        members:
            - __init__

#### CG

In addition to these, [`lineax.CG`][] also requires special structure (positive or negative definiteness).
