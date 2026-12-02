# Generated output

This directory is populated by the commands in the parent
[`README.md`](../README.md). Generated CSV, JSON, and text reports are ignored
by Git because they are large and may contain UMLS-derived terminology.

The final build creates `output/kg/` with:

- `kg_nodes.csv`
- `kg_has_symptom.csv`
- `kg_isa.csv`
- `kg_manifest.json`

Run `scripts/check_coverage.py --splits train val` after every rebuild. A
nonzero exit status means the graph does not cover its construction splits.
Inspect held-out coverage separately; do not add test-only edges to force it to
pass.
