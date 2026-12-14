# Example plugin

An installable package that adds one solver to SchedEval: `insertion-descent`, a descent by
random insertion moves that restarts when it stops improving. `pyproject.toml` declares the entry
point that SchedEval reads, and `src/schedeval_example_plugin/__init__.py` holds the solver.

From the root of a clone of the repository:

```bash
uv run --with . --with ./examples/plugin schedeval solvers show insertion-descent
```

The [extending guide](https://schedeval.ahmedgad.com/extending/) explains each part, and
`tests/test_examples.py` checks the plugin as the suite checks the built-in solvers.
