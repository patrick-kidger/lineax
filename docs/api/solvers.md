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
                - slogdet_jvp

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

#### RandomisedSVD, RandomisedHEVD and NystromHEVD

In addition to these, [`lineax.RandomisedSVD`][], [`lineax.RandomisedHEVD`][] and [`lineax.NystromHEVD`][] (below) also support ill-posed problems.

## Sketching solvers

These solvers sketch the operator: they apply it to a set of probe vectors (random, unless passed as `probes`) and decompose only a small matrix built from the results, without materialising the operator. [`lineax.RandomisedSVD`][] uses products with both the operator and its adjoint; [`lineax.RandomisedHEVD`][] needs only matrix-vector products, as its operator is Hermitian, and [`lineax.NystromHEVD`][] needs only one per probe vector instead of two, as its operator is also semidefinite. They are well suited to ill-posed problems with highly rank-deficient operators, whose rank can be declared with [`lineax.MaxRankTag`][]. With a smaller `target_rank`, they instead solve with a low-rank approximation of the operator. For details, including why derivatives with respect to the operator are not supported for these approximations, see [`lineax.AbstractSketchingSolver`][].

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

---

::: lineax.NystromHEVD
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

#### RandomisedSVD, RandomisedHEVD and NystromHEVD

[`lineax.RandomisedSVD`][], [`lineax.RandomisedHEVD`][] and [`lineax.NystromHEVD`][] (above) are not iterative, but also avoid materialising the operator.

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
