# Legacy food experiment

This directory preserves source snapshots associated with the 487-row food
results in `results/release_v1/food_safety_task/`.

The matching historical `FoodSafetyTask` implementation is not available in
this repository, so these files are provenance artifacts rather than a
reproduction claim. In particular, the archived standardizer mixed `OK` and
`NOT_OK` positive-class conventions in its row-level confusion columns.

The adjacent `run_food_known_context_sweep.py` is also a historical
known-context runner. It is not the reported method. The reported food
experiment is the condition-elicitation POMDP described in the parent
directory's `README.md`.
