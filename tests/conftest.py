"""Load the notebook's own code, so the tests check exactly what runs in Colab.

The fixture executes the code cells of six_degrees_of_moma.ipynb, in order, up to the design
check that precedes the long training runs. Cells that only download saved results, write EDA
outputs or run the full baselines are skipped. The real data is downloaded on first use, like in
the notebook.
"""
import os
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "six_degrees_of_moma.ipynb"
OLD_NB_DIR = ROOT / "old_version_notebooks"

# First lines of the code cells that the tests skip, and of the cell they stop before.
SKIP = ("# The raw data:", "# How our counts relate", "# Coverage and sparsity per decade",
        "# Artist-curator relationships", "# Overview figure:", "# Collection acquisitions before",
        "# Run every baseline", "# Cold-start baselines:", "# Saved results of every run",
        "# Leak check:")
STOP = "# Design check"


def run_notebook(stop=STOP, skip=SKIP):
    """Execute the notebook's code cells until one starting with `stop`; return the namespace."""
    os.chdir(ROOT)
    ns = {"display": lambda *a, **k: None, "__name__": "__notebook__"}
    for cell in nbformat.read(NOTEBOOK, as_version=4).cells:
        if cell.cell_type != "code":
            continue
        if cell.source.startswith(stop):
            return ns
        if not cell.source.startswith(skip):
            exec(compile(cell.source, NOTEBOOK.name, "exec"), ns)
    raise AssertionError(f"stop marker {stop!r} not found in {NOTEBOOK.name}")


def run_cell(ns, marker):
    """Execute the one code cell whose first line starts with `marker` in namespace `ns`. Used for
    helper cells that sit after the stop marker and need nothing from the analysis cells."""
    cells = [c.source for c in nbformat.read(NOTEBOOK, as_version=4).cells
             if c.cell_type == "code" and c.source.startswith(marker)]
    assert len(cells) == 1, f"{len(cells)} cells start with {marker!r}"
    exec(compile(cells[0], NOTEBOOK.name, "exec"), ns)
    return ns


@pytest.fixture(scope="session")
def notebook():
    """Everything up to the training runs: data, snapshots, metrics, baselines, models, training."""
    return run_notebook()


@pytest.fixture(scope="session")
def base(notebook):
    """Data, snapshots, metrics and baselines (the same namespace as `gnn`)."""
    return notebook


@pytest.fixture(scope="session")
def gnn(notebook):
    """Features, graphs, models and training (the same namespace as `base`)."""
    return notebook
