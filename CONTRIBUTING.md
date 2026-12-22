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
