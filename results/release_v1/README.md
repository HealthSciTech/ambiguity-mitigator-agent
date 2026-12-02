# release_v1

Frozen row-level outputs used for the manuscript analyses. Do not overwrite
these files; write new experiments under `results/working/`.

This is a review-stage release for the submitted manuscript, not the final
archival deposit. The release verifier protects the included artifacts, while
the strict analysis check separately reports the pending Table 3 category
assignments and corrected Table 4 Basic/RaR probe files.

## Integrity check

From the repository root:

```bash
python src/openCHA/experiments/verify_release.py
```

`release_manifest.json` records the SHA-256 digest and byte size of every
frozen release artifact except the manifest itself.

## Recompute reported analyses

```bash
python evaluation/evaluate_final_report.py
python evaluation/recall5_overall.py
python evaluation/table5_between_model_variation.py
python evaluation/uncertainty_entropy.py --allow-partial
```

The command audits the available pre-release fields. The Basic/RaR diagnosis uncertainty
files are present and reproduce the exact-string counts and entropies in Table
3, but they do not contain the frozen per-output clinical-category assignments
used for the category-entropy cells. Running without `--allow-partial` is the
final-release check and fails until the pending artifacts are deposited.

The available Basic/RaR food uncertainty files use probes 0 and 98 and have
been moved to `results/legacy/table4_probes_0_98/` for provenance. They do not
correspond to the revised manuscript Table 4, which uses probes 5 and 98. The
ten corrected files must be deposited here before the final
manuscript-linked archival release. Until then, generated Table 4 audits contain
only the five available Agent rows.

## Contents

- `diagnostic_ambiguity_task/`: 15 full-test result files plus the released
  repeated-generation probes for all three configurations.
- `food_safety_task/`: 15 full-test result files plus the Agent
  repeated-generation probes; corrected Basic/RaR probes are pending.
- `food_safety_task/provenance/`: historical run provenance; files labelled
  `known_context` are not the reported condition-elicitation method.
- `metrics/`: generated manuscript tables and integrity findings.
- `analysis_out/`: generated Recall@5 and between-model summaries.
- `release_manifest.json`: integrity hashes.

## Scoring conventions

- Diagnosis abstentions are incorrect in overall metrics and excluded only
  from selective metrics.
- Literal Exact@1 and Recall@5 compare normalized diagnosis strings.
- ICD-10 agreement uses the author-checked UMLS 2025AA assignments frozen in
  `diagnosis_lookup_release_v1.csv`; category agreement uses the same lookup's
  11 broader diagnostic categories derived from the corresponding UMLS
  hierarchy.
- Food labels are anchored to `dietary_safety_test.csv`; missing or invalid
  outputs are retained in the 487-case denominator and scored as incorrect.
- Food uses `NOT_OK` as the positive class.
- False-negative and false-positive rates are class-conditional.
- Predictive entropy is computed separately for the exact output string and
  the mapped clinical category.

See `REPRODUCIBILITY.md` and `docs/RELEASE_CHECKLIST.md` for remaining release
requirements.
