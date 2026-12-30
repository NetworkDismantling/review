# Instructions for coding agents

Network Dismantling Bench (`ndbench`): dismantling algorithms of many authors behind one Python interface, with C++ modules, evaluated
in the same way. It comes from the review *Robustness and resilience of complex networks* (Nature Reviews Physics, 2024). Its users are
researchers who compare algorithms and publish the results, so correct and reproducible results come before everything else.

This is the only file with instructions for agents. `CLAUDE.md` and `.github/copilot-instructions.md` refer to it.

## Where to read more

| Before you... | Read |
|---|---|
| use the commands, the syntax of the methods, or the results | [docs/usage.md](docs/usage.md) |
| add or change a method or a reinsertion | [docs/adding-a-method.md](docs/adding-a-method.md) |
| change the registry, the runner, the storage, the dismantlers or the C++ core | [docs/architecture.md](docs/architecture.md) |
| compare with old results, or ask why something differs from the review | [CHANGES.md](CHANGES.md) |
| work on GDM or CoreGDM | [network_dismantling/GDM/README.md](network_dismantling/GDM/README.md) |

## Commands

```bash
pixi run install-local          # Compile and install. Again after changes to C++, or if Python modules are added, moved or deleted
pixi run test                   # All the tests. For some of them: pixi run python -m pytest tests/test_runner.py
pixi run ndbench --help         # run, methods, plot, table, convert, import, compare
pixi run ndbench compare -m GND --random 100 -o FILE.csv    # Same removals as the program of the authors?
pixi run -e docs docs --serve   # The website of the documentation. Without --serve, only build it
pixi run clean-build            # After an upgrade of the environment. Then install again
```

Add `-e gdl` after `run` for PyTorch (GDM and CoreGDM), also for the tests.

## Layout

| Path | Content |
|---|---|
| `network_dismantling/<method>/python_interface.py` | Declaration and function of a method. Found automatically |
| `network_dismantling/<method>/native/` | Its C++ code, module `_native` |
| `network_dismantling/<method>/original/` | The program of the authors, only for `ndbench compare` |
| `network_dismantling/greedy_reinsertion/` | The reinsertion methods |
| `network_dismantling/heuristics/` | Node heuristics, also computed again after each removal |
| `network_dismantling/registry.py`, `_sorters.py` | Methods, parameters, variants and their text form. Decorators |
| `network_dismantling/runner.py`, `dismantler.py` | Scheduling of the runs. Command `ndbench run` |
| `network_dismantling/cli.py`, `common/cli_arguments.py` | Commands, and the arguments that they share |
| `network_dismantling/common/` | Code shared by the methods: dismantlers, metrics, loading, storage |
| `network_dismantling/utils/` | Commands that nothing else imports |
| `src/core/` | C++ library shared by the methods |
| `examples/external_method/` | Template of a method in another repository |
| `website/` | It makes a website of the documentation, with a page for each method |
| `dataset/`, `results/` | Networks. Results, ignored by git |

## Rules

Results:

- A method is what its authors published. Do not improve it, and do not change its defaults, its removal rule or its reinsertion. If
  something looks wrong, report it.
- A change must not alter the removals of a method, unless this is its purpose. Check it before and after, on several networks: with
  `ndbench compare` if the method has an `original/` folder. If they change, say it in CHANGES.md.
- Never invent numbers, citations or results. Each must come from the code, from a run or from the literature.
- Runs with different thresholds, or made with a different number of threads, are not comparable.
- Do not modify or delete results. The stores only grow, and never are inside the package.

Code:

- The C++ core and `common/` know no method. The code of a method stays in its folder, and adding one changes no
  other code.
- Min-Sum (`decycler/`) is GPLv2 only: its C++ module must not include or link the core, that is GPLv3. Keep the license and the
  citation of the authors with their code.
- Vertices are indices from 0. Results identify the nodes with `static_id`. Some of the original programs count from 1.
- Sizes are numbers of nodes, not fractions. Only the threshold is a fraction.
- One name for each concept, in the code, the options and the documentation. An option in more commands is defined in
  `cli_arguments.py`.
- Messages go to `logging`. `print` is only for the output of a command.
- Prefer the libraries already in use (graph-tool, NumPy, SciPy, pandas, PyArrow) to new code. No changes to imported modules at run
  time.
- Everything is in English. Four spaces, lines up to 120 characters, type hints. Docstrings with arguments, returned values and
  exceptions for what others call. Comments say why.
- `import numpy` before `import torch`: on macOS the opposite order may abort the process.

Tests:

- pytest, in `tests/`. A new behaviour or a fixed bug has its test. Use `tmp_path` for files.
- Compiled code is checked against a simple and independent implementation, on networks of many kinds (disconnected, complete, star,
  random, with self-loops and parallel edges): see `tests/test_dismantlers.py`.

Repository:

- It is public. No personal paths, credentials, unpublished results or data without a license.
- Ask before decisions on the architecture, on the data or on what a method does.

## Documentation

Update it in the same change: `README.md` (installation and first use), `docs/` (the rest), `CHANGES.md` (what users must know, results
above all). Do not repeat the same content in two files: link it. A new file is added to `PAGES` in `website/build.py`. Here there is only
what every session needs.
