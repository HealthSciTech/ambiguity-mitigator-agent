# Diagnosis mapping provenance

The secondary ICD-10-CM and broad-category analyses use the frozen table
`diagnosis_lookup_release_v1.csv`. It contains 2,022 unique diagnosis strings
observed among the reference diagnoses and model outputs in the frozen
evaluation release.

## ICD-10-CM assignments

The authors checked the final ICD-10-CM assignments against the UMLS 2025AA
Metathesaurus before calculating the reported outcomes. The corresponding
UMLS extraction pipeline resolves diagnosis terminology to CUIs and retains
ICD-10-CM identifiers from the UMLS records. Raw UMLS files are licensed and
are therefore not redistributed; the release name, source hashes and
reconstruction procedure are documented in the DxSxKG README.

The `provenance` value `UMLS_2025AA_author_checked` records this review. The
`independently_verified` value remains `false` because the table was not
adjudicated by an independent clinical coding panel.

## Broader diagnostic categories

For category-level evaluation, diagnoses were assigned to one of 11 broader
diagnostic categories derived from the corresponding UMLS hierarchy:

- Upper Respiratory Infection
- Lower Respiratory
- Cardiovascular
- Urinary Tract
- Neurological/Psychiatric
- Endocrine/Metabolic
- Musculoskeletal
- Dermatological
- Haematological
- Dental
- Other

The frozen category assignment is applied identically to reference and
predicted diagnosis strings across every model and comparison method.

## Development and evaluation separation

The legacy directory retains the development-time candidate generator used to
normalize varied free-text diagnosis strings. Candidate output is not read
directly by the evaluator. The evaluation scripts use only the frozen,
author-checked lookup in this directory, ensuring that a given normalized
diagnosis string always receives the same ICD-10-CM code and broader category.
