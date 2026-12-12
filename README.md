# ML learning playground

Personal exercises for learning machine learning with Python and Autograd.
Work in WSL at `/home/shakthi/documents/ml`.

## Run your current exercise

```bash
cd /home/shakthi/documents/ml
uv run poe start
```

No manual environment activation is needed. `uv` uses the project's `.venv`.
The active exercise is selected in **pyproject.toml**:

```toml
[tool.poe.tasks]
start = "python exercises/logistic_regression/digit_classification.py"
```

When you write another script, change that one path and keep running
`uv run poe start`. Paths are relative to this project root. `poe` is the
task runner; its tasks are the equivalent of scripts in package.json.
Extra arguments can be passed after the task name.

## Commands

| Command | Purpose |
| --- | --- |
| `uv sync` | Install the locked project and development dependencies |
| `uv run poe start` | Run the exercise selected in pyproject.toml |
| `uv run poe format` | Format all Python files with Ruff |
| `uv run poe format-check` | Check formatting without changing files |
| `uv run poe simulator` | Start the existing fare simulator |
| `uv run poe test` | Run the existing simulator tests |
| `uv add package-name` | Add a dependency to the project |
| `uv run python exercises/optimization/basic_algo.py` | Run a particular file directly |

`pyproject.toml` declares dependencies and tasks. `uv.lock` records exact
versions; keep both in Git. `.venv` is local and ignored. Existing additional
packages were preserved during migration; `uv sync --inexact` also keeps
undeclared packages, while plain `uv sync` matches the declared dependencies.

## Layout

```text
exercises/
  optimization/         Gradient descent and Newton exercises
  linear_regression/    Taxi, rice, student debt, power plant, and other exercises
  logistic_regression/  Spam classification exercises
  neural_networks/      Power-plant network and future neural-network exercises
src/ml_playground/      Shared data/model helpers, installed into .venv
data/                   Source datasets
models/                 Saved model parameters
apps/fare-simulator/    Existing interactive simulator
notes/                  Learning notes and journal
archives/               Existing simulator snapshot and retired requirement files
```

Exercise names use `snake_case.py`. Exercises stay ordinary scripts with lists,
loops, and comments. Put only reusable helpers in `src/ml_playground` and import
them with, for example, `from ml_playground.power_plant_data import load_training_data`.
The shared package is installed in editable mode, so helper edits take effect immediately.
Dataset/model paths are resolved from the checkout rather than the terminal directory.
This is a local learning project; the source dataset is not bundled into a wheel.

## Formatting

Ruff uses the settings in pyproject.toml: four-space indentation, double quotes,
and an 88-character target line length. `uv run poe format` works from the terminal.
WSL LazyVim uses the project's `.venv/bin/ruff` for Python formatting on save;
restart Neovim after the setup change. VS Code's WSL window has project settings
for format on save; install the recommended Python and Ruff extensions there.

## Migration notes

The old `initial/` files were grouped by topic and renamed with underscores.
`initial/main.py` is now `exercises/optimization/optimization_playground.py`.
`logistics-regression-algorithm-practice.py` is now
`exercises/logistic_regression/logistic_regression_autograd.py`.
The shared power-plant helpers moved to `src/ml_playground/`.
The old requirements files are retained under `archives/legacy_requirements/`;
pyproject.toml and uv.lock are now the dependency source of truth.
Algorithms and unfinished exercises remain as they were, apart from formatting,
imports, and paths required by the move. The simulator tests do not validate every
learning exercise. Existing Git history and uncommitted work are retained.

## Current exercise: digit logistic regression

`uv run poe start` runs `exercises/logistic_regression/digit_classification.py`.
The starter loads the digit dataset, reserves test examples, and prints two
training images plus their pixel values. It then trains your logistic regression model and saves its parameters.
Read [the problem statement](notes/digit_classification.md) and
[the dataset notes](data/digits/README.md). Scikit-learn handles only data loading
and splitting; your classifier will use plain Python and Autograd.

## Save and reuse the digit model

`uv run poe start` trains and then saves the 64 weights, base, input scaling,
and probability convention to `models/digit-logistic-regression.json`.
A later successful training run replaces that saved model.

```bash
uv run poe predict                 # all test images
uv run poe predict --limit 10      # first 10 test images
uv run poe predict --test-index 5  # inspect one image
uv run poe predict --image pixels.json
```

Prediction only loads the saved parameters; it does not retrain or update them.
By default it evaluates the entire held-out test set, reporting correct/incorrect
counts, accuracy, and each mistake. `--limit N` tests the first N images.
`--test-index N` still lets you inspect a single image when needed.
For your own input, `pixels.json` must contain 64 raw pixel values or eight lists
of eight values. Use values from 0 to 16, with 0 as background and 16 as the strongest
stroke. The loader divides them by 16 exactly once, just like the training loader.
PNG/JPEG resizing and conversion are not part of this command.
The output reports the probability of digit 1 and the predicted digit (cutoff 0.5).
