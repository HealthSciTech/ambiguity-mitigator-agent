# Food-safety ambiguity experiment

## Reported method

The reported experiment uses the condition-elicitation POMDP implemented in
`run_food_pomdp_sweep.py` and `FoodAmbiguityTask`. The Agent begins with the
ambiguous food query, retrieves safety-relevant condition hypotheses from the
complete FoodSafetyKG, and selects clarification questions by expected
information gain.

For the controlled benchmark, `patient_context` is hidden from hypothesis
construction, question selection, and downstream generation. It is used only
by the simulation oracle to answer the selected clarification questions and by
the evaluator to identify the reference decision. In a live application, the
answers would come from the user.

The controller updates the hypothesis weights after every answer and stops
when a relevant condition is confirmed, all active risk hypotheses have been
eliminated, or no remaining question has positive information gain. The
downstream model receives the clarified record and returns `OK` or `NOT_OK`.

## Frozen evaluation

The reviewer release contains five models crossed with Agent, Basic, and RaR
under `results/release_v1/food_safety_task/`. Each full-test file contains 487
benchmark rows. Food ground truth is anchored to
`src/openCHA/data/food_safety/food_ambiguity_dataset.csv` by row index. Missing
or unparseable predictions are retained in the 487-case denominator and scored
as incorrect. The missing-output count is reported separately.

Recompute the full-test metrics, repeated-generation classification metrics,
and predictive entropy with:

```bash
python evaluation/evaluate_final_report.py
python evaluation/uncertainty_entropy.py
```

The repeated-generation analysis uses 500 generations for one `OK` probe and
one `NOT_OK` probe per model and configuration. Entropy measures consistency,
not correctness.

## Live replication

The reported runner is:

```bash
python src/openCHA/experiments/food_ambiguity/run_food_pomdp_sweep.py --help
```

Live execution requires a Neo4j database containing the complete FoodSafetyKG
and credentials for the requested commercial model providers. A new model call
is a replication rather than a byte-identical regeneration because hosted
models and stochastic outputs can change. Live runs must write outside
`results/release_v1/`.

`run_food_known_context_sweep.py` is retained only as provenance for an older
known-context experiment and is not the reported Agent workflow.
