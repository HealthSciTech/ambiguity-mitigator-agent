# Suggested manuscript availability statements

These statements should be updated with the final archival DOI, dataset
accession information and corresponding-author contact before publication.

## Code availability

The source code used to construct the knowledge graphs, run the ambiguity
experiments, and reproduce the reported metrics is available in the project
repository. OpenCHA-derived components retain the upstream MIT License. Newly
authored materials in the review pre-release remain all rights reserved pending
author agreement. The repository includes a pinned Python environment, frozen
row-level predictions, SHA-256 manifests, and a one-command review workflow
(`python reproduce_results.py --allow-partial`). The command becomes fully
strict once all manuscript uncertainty artifacts listed in
`docs/RELEASE_CHECKLIST.md` have been deposited.
Licensed UMLS source files and API credentials are not redistributed.

## Data availability

The symptom-diagnosis benchmark was derived from synthetic Synthea records;
it contains no real patient records. The food-safety benchmark was constructed
for this study from authored dietary-query templates and the rule sources
described in the manuscript. Frozen benchmark inputs and row-level predictions
are included for peer review, subject to confirmation of the final
redistribution and citation metadata recorded in `src/openCHA/data/README.md`.
UMLS Metathesaurus files are available separately from the U.S. National
Library of Medicine under the UMLS license and must be obtained by each user.
