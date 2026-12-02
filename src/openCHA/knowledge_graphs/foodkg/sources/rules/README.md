# Authored Food-Safety Rules

This directory contains rule and mapping files created for the FoodSafetyKG
research pipeline. They are included for inspection and reproducibility; they
are not clinical guidelines and are not intended for direct patient-care use.

## Relationship to the builder

The executable curated rules are currently represented primarily by Python
constants in:

```text
scripts/build_foodkg_general.py
```

CSV files in this directory are supporting authoring or mapping resources.
They are not loaded simply because they are present. Only files explicitly
passed with a supported option such as `--rules-csv` or `--extra-rules` are
considered by that code path.

`property_risky_for.csv` is the canonical property-to-condition support file.
A byte-identical historical copy named `property_risky_for_complete.csv` was
removed to avoid implying that two different rule versions are active.

## Included resources

Files in this directory may describe:

- condition normalization and aliases;
- food phrase and food alias mappings;
- food-to-ingredient mappings;
- ingredient-to-property mappings;
- allergen mappings;
- property-to-condition risk rules;
- nutrient-threshold rules; and
- food phrases derived from permitted training or validation data.

Each committed file must contain no API keys, passwords, protected health
information, raw UMLS rows, or raw USDA exports.

## Provenance requirements

For each rule file, document:

- whether it was manually authored or programmatically derived;
- its author/reviewer and version date;
- the clinical or scientific references consulted; and
- whether benchmark training or validation data were used.

Rules derived from benchmark data must identify the split used. Test-set
labels or answers must not be used to construct rules evaluated on the same
test set.

## Interpretation

`RISKY_FOR` can mean avoidance, restriction, substitution, or individualized
review. It does not always represent an absolute contraindication.

`SAFE_FOR` supports consumption only under the rule's assumptions. It does
not guarantee safety for every patient, portion, preparation, medication
regimen, or combination of conditions.

Evidence-strength fields are not calibrated probabilities.

When a rule changes, update its provenance, regenerate the graph, rerun the
integrity check and evaluation, and record the repository commit used.
