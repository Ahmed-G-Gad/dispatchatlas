"""An experiment whose only run never returns, for the test that kills its supervising process.

Run as ``python -m tests.experiments.supervised <directory> <marker>``. The pid
of this process is written beside the marker before the experiment starts.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dispatchatlas.experiments import FamilySource, SolverSpec, run
from tests.experiments.solvers import registry, tiny_experiment


def main(directory: str, marker: str) -> None:
    """Run the experiment in ``directory``. Its solver writes its pids to ``marker``."""
    experiment = tiny_experiment(
        "orphans",
        solvers=(SolverSpec("test-nested", parameters={"marker": marker, "seconds": 120.0}),),
        instances=(FamilySource("flow-shop", (1,), {"jobs": 3, "machines": 2}),),
        replicates=1,
        backend="process",
    )
    Path(marker + ".supervisor").write_text(str(os.getpid()), encoding="ascii")
    run(experiment, Path(directory), registry=registry())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
