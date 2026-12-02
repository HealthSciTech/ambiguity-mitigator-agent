# Manuscript tables

This file is an index, not a second hand-edited copy of the reported numbers.
The canonical recomputed tables are generated from the frozen row-level
outputs and written to:

- `results/release_v1/metrics/TABLES.md`
- `results/release_v1/metrics/table1_diagnosis_full.csv`
- `results/release_v1/metrics/table2_food_full.csv`
- `results/release_v1/metrics/table3_diagnosis_uncertainty.csv`
- `results/release_v1/metrics/table4_food_uncertainty.csv`
- `results/release_v1/analysis_out/recall5_overall.csv`
- `results/release_v1/analysis_out/between_model_variation/`

Regenerate the full-test tables and the between-model analysis from the
repository root with:

```bash
python evaluation/evaluate_final_report.py
python evaluation/recall5_overall.py
python evaluation/table5_between_model_variation.py
```

The evaluator anchors food labels to `dietary_safety_test.csv`, scores missing
predictions as incorrect, scores diagnosis abstentions as incorrect in overall
metrics, and reports selective diagnosis metrics separately.

Available repeated-generation analyses are regenerated with:

```bash
python evaluation/uncertainty_entropy.py --allow-partial
```

The review pre-release contains all diagnosis repetition files and reproduces
the exact-string columns of Table 3, but the frozen Basic/RaR category
assignments needed for category entropy are pending. It contains the five Agent
food repetition files for Table 4; the corrected Basic/RaR files using probes 5
and 98 are also pending. The probe-0 development files are quarantined under
`results/legacy/`. The strict command exits non-zero by design until both
pending artifact sets are deposited.

ICD-10 mappings were checked by the authors against UMLS 2025AA. The 11
broader diagnostic categories were derived from the corresponding UMLS
hierarchy. The
`gold_icd10_map.json` file from the auxiliary evaluator is not part of this
release because it is unused by the supplied scripts and does not match the
frozen author-checked lookup.
