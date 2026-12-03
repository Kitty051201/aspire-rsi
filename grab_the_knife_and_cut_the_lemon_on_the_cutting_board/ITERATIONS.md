# Iteration notes

Historical notes describe the experiments at the time they were written. References to retained artifacts and untouched test states may predate later testing or cleanup. This code-only repository contains the selected final branches, not the referenced raw runs.

Per-round changes are summarized below from the retained policy revisions and preparation scripts.


## Retained baseline

Only the baseline branch is retained. It uses RGB-D body/handle localization, local wrist-depth refinement, GraspNet/PCA candidates, a 4 mm final approach, and independent native affordance scoring. The archive includes an initial B0 and a B0_corrected run; no separately retained later RSI policy is available. The task title's cutting action is not established by correct-part grasp contact alone.
