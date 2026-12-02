# Reproducibility and limitations

## Reproduction status

`results/release_v1/` is the immutable evidence package for the currently
available manuscript analyses. Verify those bytes and recalculate the
available metrics from the frozen row-level predictions with:

```bash
python evaluation/evaluate_final_report.py
python evaluation/recall5_overall.py
python evaluation/uncertainty_entropy.py --allow-partial
python evaluation/table5_between_model_variation.py
```

The partial flag is required for the review pre-release for two disclosed
reasons. First, the released Basic/RaR diagnosis repetitions preserve the exact
predicted strings but not the frozen per-output clinical-category assignments
used for Table 3. Second, the corrected Basic/RaR food repetitions using probes
5 and 98 for Table 4 are pending. Remove the flag only after both artifact sets
are deposited; the strict command is designed to fail when a required
uncertainty field or configuration is absent.

`verify_release.py` checks the release manifest, all 30 primary result files,
the committed metrics, and the reconstructed diagnosis lookup. It performs no
network or database calls.

New runs go to `results/working/`. Supported runners do not overwrite
`results/release_v1/`.

## Why live LLM reruns are not exact

The repository freezes model IDs, prompts, Stage A evidence, outputs, and
hashes. It cannot freeze a commercial provider's serving infrastructure.
Provider aliases or snapshots may change, and generative APIs may return
different valid responses even when the prompt is unchanged. A live rerun is
therefore a replication attempt, not a byte-for-byte regeneration guarantee.

Reviewers should use the offline verifier for exact reported metrics and the
live runners to inspect execution behavior.

## Diagnosis benchmark

- Full test size: 1,034 rows.
- Clarification answers are simulated from hidden full symptoms.
- Hidden diagnosis labels are used only for evaluation.
- The five final models share the same GPT-5.5 inner ambiguity stage; the
  reported model name refers to the final ranking model.
- Frozen Agent state distribution: 435 ANSWER, 564 PARTIAL, 35 ABSTAIN.
- Clarification turns average 1.58 and range from 0 to 4.

Release compatibility retains two historical behaviors:

1. Alternative lexical mappings for a vague symptom may be treated as
   simultaneously present.
2. LLM-suggested expansion concepts may be inserted into the present-symptom
   set.

These switches are recorded by the controller. They should be disabled for a
new prospective clinical study, but changing them would define a new method.

The diagnosis belief is a normalized deterministic elimination weight under a
uniform prior. It is not a calibrated disease probability.

## ICD/category reference

Returned and reference diagnosis names were assigned a single ICD-10-CM code
in a frozen lookup checked by the authors against UMLS 2025AA. For
category-level evaluation, the 11 broader diagnostic categories were derived
from the corresponding UMLS hierarchy. The mappings were not independently
clinician-adjudicated, so the committed lookup marks
`independently_verified=false` while recording UMLS 2025AA and author review
as provenance.

ICD/category metrics are secondary reference-mapping agreement metrics, not
agreement with independently verified clinical ground truth.

## Diagnosis exact-match correction

Historical Basic/RaR files sometimes treated related diagnosis names as exact
matches. The released primary-result flags and `evaluate_release.py` now both
apply literal case-insensitive, whitespace-trimmed name equality for Exact@1
and Recall@5.

## Food benchmark

- Full test size: 487 rows.
- `NOT_OK` is the positive class.
- The Agent initially receives the ambiguous food query. The frozen Direct and
  RaR food controls receive the fully specified query including patient context,
  as described in Supplementary Methods A.7.
- The hidden patient condition is used only by the simulation oracle to answer
  clarification questions and by the evaluator for scoring.
- The condition-elicitation controller constructs graph-supported condition
  hypotheses, selects condition-family or leaf-condition questions by
  information gain, and applies deterministic belief updates and stopping.
- The downstream response model receives the resulting evidence bundle, not
  the hidden oracle field.
- Every Agent file has 487 valid binary predictions.

An internal ABSTAIN is not a missing final prediction. Reported views are:

- **Overall accuracy:** final binary accuracy across all 487 rows.
- **Selective accuracy:** accuracy after excluding internal ABSTAIN rows.
- **Abstain-penalized accuracy:** full denominator, with internal ABSTAIN rows
  counted incorrect.

Direct prompting and RaR are context-available prompting controls and cannot
request additional user information. RaR uses the published implementation
adapted to the task-specific input and output schema.

The GPT-5.5 source runner predated the current manifest schema. Its provider,
requested ID, Stage A hash, prompt hash, source-output hash, and metrics are
known, but no provider-returned snapshot ID was stored. The release manifest
states this instead of inventing an identifier.

Files or runners labeled `known_context` are retained only as historical
artifacts. They are not implementations of the reported condition-elicitation
POMDP and must not be used to reproduce or interpret the reported method.

## Knowledge-graph reconstruction

The reported FoodSafetyKG integrates the USDA FoodData Central full CSV release
dated 18 December 2025, UMLS 2025AA, and the committed guideline-rule registry.
The smaller 714-node/5,016-relation build is only a development smoke test and
is not the graph described in the manuscript.

The symptom–diagnosis graph requires licensed UMLS source files. Exact graph
reconstruction additionally requires UMLS 2025AA and the frozen mapping files.
The expected archive name, source hashes, and graph counts are recorded in the
knowledge-graph READMEs and Supplementary Methods.

## Uncertainty probes

Uncertainty files repeat only two selected cases. They are stability probes,
not estimates of population-level robustness or calibration.

The manuscript reports the number of distinct exact outputs and predictive
entropy over exact strings and mapped clinical categories for diagnosis. For
food safety it reports binary predictive entropy separately for the `NOT_OK`
and `OK` probes. Entropy measures consistency rather than correctness.

## Data and licensing

UMLS source files, credentials, and generated databases must never be
committed. The original citation and redistribution permission for each
committed benchmark CSV must be confirmed before the final archival release.
Newly authored materials in the review pre-release remain all rights reserved;
see `LICENSE` and `src/openCHA/data/README.md`.
