# Data card

This directory contains the benchmark inputs required by the experiment
runners. The evaluator and release verifier do not modify these files.

## Dataset summary

| Dataset | File or split | Rows | Origin |
|---|---|---:|---|
| Symptom diagnosis | `train_patient_dx_symptoms.csv` | 7,258 | Derived from synthetic Synthea records |
| Symptom diagnosis | `val_patient_dx_symptoms.csv` | 2,082 | Derived from synthetic Synthea records |
| Symptom diagnosis | `test_patient_dx_symptoms.csv` | 1,034 | Derived from synthetic Synthea records |
| Symptom diagnosis | `check_patient_dx_symptoms.csv` | 10 | Small development/diagnostic subset |
| Food safety | `food_ambiguity_dataset.csv` | 487 | Constructed for this study |
| Diagnosis reference | `diagnosis_lookup_release_v1.csv` | 2,022 | Reconstructed from frozen release rows |

## Symptom-diagnosis benchmark

The benchmark was generated from
[Synthea](https://github.com/synthetichealth/synthea), an open-source
synthetic patient population simulator. It contains synthetic records rather
than real patient data.

Each row contains:

- an opaque synthetic record identifier (`PATIENT`);
- the diagnosis label (`PATHOLOGY`);
- the complete synthetic symptom list;
- the visible and masked symptom subsets; and
- the generated patient conversation.

The benchmark clarification harness answers questions using
`FULL_SYMPTOMS`. This is an oracle simulation for controlled evaluation, not a
record of live patient interaction.

No synthetic patient appears in more than one train/validation/test split.
DxSxKG relations are extracted from UMLS 2025AA. Benchmark splits are used for
terminology alignment and evaluation only and do not contribute graph
relations; in particular, the held-out test partition does not contribute
relations to the graph.

The source cohort was generated on 24 August 2025 (UTC) from Synthea commit
`c807432` with the CSV and symptom exporters enabled. The run simulated Florida
residents aged 0–90 years using all disease modules, a 10-year history,
generation seed 404 and reference date 24 August 2025. The committed CSVs and
their recorded hashes preserve the evaluated patient assignments and symptom
partitions.

## Food-safety benchmark

`food_safety/food_ambiguity_dataset.csv` contains 487 authored binary queries.
Each row provides:

- the ambiguous food query;
- the supplied patient condition;
- a fully specified query;
- a label explanation; and
- the binary decision.

The Ambiguity Mitigation Agent initially receives only `ambiguous_query`.
Within that configuration, `patient_context` is retained as a hidden oracle
field: it is used to simulate answers to clarification questions and for
evaluation, but is not exposed to hypothesis construction, question selection,
or the downstream response model. In the frozen food-safety evaluation, Direct
prompting and RaR receive the fully specified `query`, including patient
context, and therefore serve as context-available prompting controls rather
than matched-input ablations of clarification.

The food benchmark is paired with the FoodSafetyKG rule registry described in
the manuscript. The benchmark is a controlled computational evaluation and is
not a clinical validation study.

## Diagnosis reference mapping

`diagnosis_lookup_release_v1.csv` stores the frozen mapping used for the
secondary diagnosis outcomes. The authors checked the ICD-10-CM assignments
against UMLS 2025AA before calculating the reported outcomes. Diagnoses were
also grouped into 11 broader diagnostic categories derived from the
corresponding UMLS hierarchy. These
mappings were not independently clinician-adjudicated; accordingly, the
`independently_verified` field remains `false` while the provenance field
records UMLS 2025AA and author review. See
`symptom_diagnosis/MAPPING_PROVENANCE.md`.

## Privacy

The symptom records are synthetic. A repository scan found no email addresses,
telephone numbers, credentials, or direct real-patient identifiers. The
`PATIENT` value is used only as an opaque synthetic row identifier.

Do not add real patient records or direct identifiers to this repository.

## External licensed data

UMLS Metathesaurus files are not included. Users must obtain a license and
download UMLS 2025AA directly from the
[U.S. National Library of Medicine](https://www.nlm.nih.gov/research/umls/index.html).
Generated UMLS vocabulary exports and Neo4j databases are excluded from Git.

## Information required for the final public deposit

Before assigning a public archival DOI, the authors should record:

- the final citation for the Synthea-derived benchmark;
- the license selected by the authors for the transformed benchmark CSVs;
- the license selected by the authors for the constructed food benchmark;
- the final repository/DOI accession; and
- the corresponding-author contact for controlled-access questions, if any.

These are authorship and data-governance decisions and must not be inferred by
the software.
