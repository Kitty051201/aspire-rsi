# Iteration notes

Historical notes describe the experiments at the time they were written. References to retained artifacts and untouched test states may predate later testing or cleanup. This code-only repository contains the selected final branches, not the referenced raw runs.

Per-round changes are summarized below from the retained policy revisions and preparation scripts.


## Round-by-round changes

| Round | Issue and change |
|---|---|
| B0 | RGB-D part segmentation and GraspNet/PCA grasp candidates. Some viewpoints selected unrelated or incomplete handle masks. |
| RSI1 | Selected a low narrow extension attached to the observed pan body; refined the contact location with local wrist RGB-D and a 4 mm final-approach gate. No optical-flow tracker was added in this branch. |
| L1 baseline | Reused the L0 RSI1 policy, changing the official suite/state configuration to L1. |
| L2 baseline | Reused the L0 RSI1 policy, changing the official suite/state configuration to L2. |

Native correct-part gripper contact is the scoring criterion recorded by these runners; it does not demonstrate full subsequent stove placement.
