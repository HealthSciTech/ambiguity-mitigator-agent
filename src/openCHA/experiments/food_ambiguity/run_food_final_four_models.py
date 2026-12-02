"""Compatibility entry point for the true-POMDP final-model stage.

The historical implementation consumed known-context evidence. That behavior
is no longer the primary food method. This wrapper delegates to
``run_food_pomdp_sweep.py --stage-b-only`` and therefore refuses to run until
a genuine condition-elicitation Stage A file exists.
"""

from __future__ import annotations

import sys

from openCHA.experiments.food_ambiguity.run_food_pomdp_sweep import main


if __name__ == "__main__":
    if "--stage-a-only" not in sys.argv and "--stage-b-only" not in sys.argv:
        sys.argv.insert(1, "--stage-b-only")
    main()
