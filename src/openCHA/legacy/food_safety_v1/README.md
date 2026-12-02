# Archived food-safety v1 source

These files are retained only for provenance of the frozen `release_v1`
artifacts. They are an incomplete historical snapshot:

- the experiment imported a `FoodSafetyTask`;
- the available task snapshot defines `FoodAmbiguityTask`;
- the controller expects methods absent from that snapshot.

For that reason, this directory is deliberately outside the executable
`openCHA.tasks` package. Do not use it to regenerate or extend the reported
results. The reported food experiment is the condition-elicitation POMDP
described under `openCHA/experiments/food_ambiguity/`. Any retained
known-context implementation is historical and is not part of the reported
evaluation.
