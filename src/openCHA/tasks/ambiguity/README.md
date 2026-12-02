# Ambiguity tasks

## Diagnostic

`diagnostic_ambiguity_task.py` owns KG retrieval, deterministic belief
updates, information gain, stopping, and state assignment.

`agentic_ambiguity_controller.py` adds LLM-based ambiguity description,
release-v1-compatible hypothesis expansion, question rephrasing, and evidence
serialization. In benchmark mode, answers come from hidden symptoms. A live
system must supply real user answers through the task's `triage_start` and
`triage_answer` interface.

## Food

The reported food experiment uses a condition-elicitation POMDP. It starts
from an ambiguous food query, retrieves graph-supported condition hypotheses,
selects condition-family or leaf-condition questions by information gain, and
updates the active hypotheses from the answers. During benchmark evaluation,
the hidden condition is used only by the simulation oracle; a live system
would obtain each answer from the user.

The known-context task and runner retained in this repository export are
historical artifacts. They are not the reported method. The final public
deposit will synchronize this package with the condition-elicitation
implementation and its runner.
