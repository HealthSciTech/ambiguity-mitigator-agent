# Legacy diagnostic utilities

These files are retained for provenance only.

- `test_locked_gpt4_run_agentic.py` is an older reproduction runner.
- `generate_candidate_icd_mapping.py` is the development-time candidate
  generator for normalizing varied diagnosis strings. Candidate values are
  not authoritative without the UMLS and author checks documented for the
  frozen release.

The frozen release uses ICD-10-CM assignments checked by the authors against
UMLS 2025AA and 11 broader diagnostic categories derived from the corresponding
UMLS hierarchy. This directory is
retained as historical development provenance; the manuscript evaluator reads
only the frozen lookup under `src/openCHA/data/`.
That limitation is disclosed in the repository reproducibility statement.
