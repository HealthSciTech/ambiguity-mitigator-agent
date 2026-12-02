# Historical food replication input

`stage_a_known_context.csv` is a frozen 487-row input from an older
known-context experiment. Its SHA-256 is:

```text
4ec8d24baac20d8d541c7ec097d8c67dd8d721467717b5eb75eaee73c07d44ca
```

This file is retained only for historical provenance. It does not implement
the reported condition-elicitation POMDP and must not be used to describe or
reproduce that method. It is not required to recompute the published metrics,
which are calculated directly from the 15 canonical Agent/Basic/RaR CSVs in
the parent directory.

Live commercial-model calls are replications and are not expected to reproduce
the frozen prediction bytes exactly. The release manifest provides integrity
hashes for both the canonical results and this optional replication input.
