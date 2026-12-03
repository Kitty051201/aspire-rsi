# Iteration notes

Historical notes describe the experiments at the time they were written. References to retained artifacts and untouched test states may predate later testing or cleanup. This code-only repository contains the selected final branches, not the referenced raw runs.

Per-round changes are summarized below from the retained policy revisions and preparation scripts.


## Round-by-round changes

B0: RGB-D body/handle localization, local depth refinement, sequential IK and native affordance scoring.

RSI1: used the observed green/teal appearance instead of relying on the nominal blue asset description; separated tall cups from shallow bowls; aligned the wrist camera above the observed cup before selecting its attached handle. The 4 mm approach threshold and native scoring were retained.

The task title describes pouring. The retained affordance runner evaluates the released benchmark's correct-part grasp predicate, so grasp success alone is not evidence of a completed liquid pour.
