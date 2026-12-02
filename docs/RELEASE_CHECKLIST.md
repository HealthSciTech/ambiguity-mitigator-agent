# Release checklist

Complete every item before creating the final manuscript-linked archival
release. The current repository is a review-stage companion to the submitted
manuscript.

## Required artifacts

- [x] Full-test diagnosis outputs: five models x Agent, Basic, and RaR.
- [x] Full-test food outputs: five models x Agent, Basic, and RaR.
- [x] Agent diagnosis repeated-generation outputs: five models x two probes x
  500 repetitions.
- [x] Basic diagnosis repeated-generation outputs: five models x two probes x
  500 repetitions, including the exact predicted string.
- [x] RaR diagnosis repeated-generation outputs: five models x two probes x
  500 repetitions, including the exact predicted string.
- [ ] Frozen per-output clinical-category assignments for the Basic and RaR
  diagnosis repetitions used to calculate manuscript Table 3 category entropy.
- [x] Agent food repeated-generation outputs.
- [ ] Corrected Basic/RaR food repeated-generation outputs using probes 5 and
  98 for all five models.

The diagnosis repetition files are stored at:

```text
results/release_v1/diagnostic_ambiguity_task/uncertainty/<model>__basic.csv
results/release_v1/diagnostic_ambiguity_task/uncertainty/<model>__rar.csv
```

Each file contains 1,000 rows and the two manuscript probe identifiers (`0`
and `98`), with 500 repetitions per probe. These files reproduce `K` and exact
entropy. To reproduce category entropy, add the frozen category assignment for
each prediction as `predicted_category`; do not remap the outputs with a new
model or substitute a new run.

## Required checks

- [ ] `python reproduce_results.py --release-only` exits successfully
  without `--allow-partial`.
- [x] Table 1 and Table 2 are recomputed from row-level outputs.
- [ ] Every Table 3 entropy cell is recomputed from released run-level outputs;
  exact-string cells pass, category cells await the frozen mapping.
- [ ] Table 4 classification and entropy cells are recomputed from released
  run-level outputs using the same two probe rows for every configuration.
- [x] Figure 1 means and population standard deviations are recomputed.
- [ ] Deposit the manuscript Basic/RaR food uncertainty files based on probes 5
  and 98. The probe-0 development files are quarantined under `results/legacy/`.
- [x] Record the review pre-release licensing status: OpenCHA-derived portions
  retain MIT; newly authored materials remain all rights reserved pending
  author agreement.
- [x] Remove `.DS_Store` and `__pycache__` files from the review pre-release.
- [ ] Push the reviewed package to the exact URL in the manuscript and create a
  versioned archival release.

## Provenance fixed to the manuscript

- UMLS release: 2025AA.
- USDA release: FoodData Central full CSV, 18 December 2025.
- DxSxKG and FoodSafetyKG reported counts are documented in their READMEs.
- ICD-10-CM assignments are recorded as checked by the authors against UMLS
  2025AA.
- The 11 broader diagnostic categories are identified as derived from the
  corresponding UMLS hierarchy.
- The reported food condition-elicitation runner is included.
