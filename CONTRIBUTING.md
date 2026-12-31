# Contributing

Contributions (pull requests) are very welcome! Here's how to get started.

---

### Before you start

- Search existing issues and pull requests, including closed ones.
- For new features, new examples or API changes, please open an issue first.
- Fixes for edge cases are welcome, but please give a concrete example of how a user could run into the problem in a real workflow. "Found by auditing the code" isn't enough by itself.

---

### Which branch to target

**New features** always go to `dev`, never `main`. The documentation is built from `main`, so it would otherwise describe features that aren't released yet. If there is currently no `dev` branch, please say so in your pull request and we can create one for you to target.

**Everything else** should also start from and target `dev` if [`dev` is ahead of `main`](https://github.com/patrick-kidger/lineax/compare/main...dev), as code may have moved or already been fixed there. Otherwise, use `main`. While `dev` is ahead, the exceptions are:

- Documentation fixes for released features may target either branch, unless they would conflict with `dev`.
- Fixes for very severe bugs may target `main`. Please ask in an issue first.

---

### The abstract/final pattern

Where possible, we follow the [abstract/final pattern](https://docs.kidger.site/equinox/pattern/): every class is either abstract (it can be subclassed, but not instantiated) or final (it can be instantiated, but not subclassed). In practice:

1. **Every method is either abstract or final.** Never re-implement a method that is already concrete in a superclass. If subclasses need to vary part of a concrete method, move that part into its own abstract method.
2. **`super()` is banned.** Share code through a helper function, or by wrapping another object (as `Normal` wraps an inner solver).
3. **Never subclass a concrete class.** Create a shared abstract base class instead.
4. **Avoid `hasattr`, `getattr` and `typing.Protocol` as far as possible.** Declare what you need on an abstract base class, and check for it with `isinstance`.

For example, `SVD` and `RandomisedSVD` differ only in how they compute the decomposition:

```python
# Bad: subclasses a concrete class, and overrides a concrete method.
class SVD(AbstractDirectLinearSolver):
    def init(self, operator, options):
        ...  # Compute the SVD, then check the rank.

class RandomisedSVD(SVD):
    def init(self, operator, options):
        ...

# Good: `init` is final, and only the abstract `_svd` varies.
class AbstractSVD(AbstractDirectLinearSolver):
    @abc.abstractmethod
    def _svd(self, operator): ...

    def init(self, operator, options):
        u, s, vt = self._svd(operator)
        ...  # Check the rank.

class SVD(AbstractSVD):
    def _svd(self, operator): ...

class RandomisedSVD(AbstractSVD):
    def _svd(self, operator): ...
```

Likewise for attributes, use `eqx.AbstractVar` rather than looking them up dynamically:

```python
# Bad: any unrelated `tags` attribute would match, and a typo would go unnoticed.
tags = getattr(operator, "tags", frozenset())

# Good
class AbstractTaggedLinearOperator(AbstractLinearOperator):
    tags: eqx.AbstractVar[frozenset[object]]

if isinstance(operator, AbstractTaggedLinearOperator):
    tags = operator.tags
```

#### The exception: `functools.singledispatch`

Functions of an operator, such as `lx.is_symmetric` or `lx.rank_range`, use `functools.singledispatch`. These follow the method resolution order (MRO) of the operator's class, and have a default implementation that you may override by registering your own for a particular operator type. The default should be valid for any operator (e.g. a property check returns `False` if the property isn't known to hold), or else raise an error.

The equivalent of `super()` is still banned here: an implementation must not call the one that it overrides, for example through `.dispatch(...)`, `.registry` or `.__wrapped__`. Move the shared logic into an ordinary function that both can call:

```python
# Bad
@lx.rank_range.register(MyOperator)
def _(operator):
    lo, hi = lx.rank_range.dispatch(lx.AbstractLinearOperator)(operator)
    return lo, min(hi, operator.k)

# Good: the default `rank_range` also calls `resolve_rank_range`.
@lx.rank_range.register(MyOperator)
def _(operator):
    return lx.internal.resolve_rank_range(operator, 0, operator.k)
```

Calling the same function on a *different* operator is fine, e.g. a wrapper returning `is_symmetric(operator.operator)`.

#### Some less obvious details

- `__check_init__` may be defined at several levels of a class hierarchy. Equinox runs every one of them, so this isn't overriding, and doesn't need `super()`. Use it for validation that all subclasses should share.
- With multiple inheritance, one base class may implement a method that another declares as abstract. List the implementing class first, or the abstract method takes precedence: this is why we have `class RandomisedSVD(AbstractSketchingSolver, AbstractSVD)`, and not the other way round. Two base classes must not both implement the same method.

---

### Getting started

[We assume that you have `uv` installed.](https://docs.astral.sh/uv/) Now fork the library on GitHub. Then clone and install the library:

```bash
git clone https://github.com/your-username-here/lineax.git
cd lineax
uv run prek install  # Creates a local venv + installs dependencies + installs pre-commit hooks.
```

---

### If you're making changes to the code

Now make your changes. Make sure to include additional tests if necessary (paying attention to typical testing conventions); bug fixes need a test that fails without the fix. Next verify that the test files relevant to your change pass, for example:

```bash
uv run python -m pytest tests/test_operator.py
```

The full test suite (`uv run python -m tests`) takes over an hour, so you can leave that to CI.

Then push your changes back to your fork of the repository:

```bash
git push
```

Finally, open a pull request on GitHub, against the [right branch](#which-branch-to-target)!

AI tools are fine, but please say if you used them. You should understand the change, have checked it yourself, and be able to answer review questions about it.

---

### If you're making changes to the documentation

Make your changes. You can then build the documentation by doing

```bash
uv run mkdocs serve
```

You can then see your local copy of the documentation by navigating to `localhost:8000` in a web browser.
