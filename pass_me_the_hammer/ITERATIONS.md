# Iteration notes

Historical notes describe the experiments at the time they were written. References to retained artifacts and untouched test states may predate later testing or cleanup. This code-only repository contains the selected final branches, not the referenced raw runs.

Per-round changes are summarized below from the retained policy revisions and preparation scripts.


## Round-by-round changes

| Round | Issue and change |
|---|---|
| B0 | RGB-D part segmentation, GraspNet/PCA candidates and incremental IK execution; broad semantic handle masks did not reliably identify the intended grasp location. |
| RSI1 | Located the neck behind the observed thick head; tightened final approach to 4 mm; added fresh wrist RGB-D fallback when external view was occluded. |
| RSI2 | Added local reopen/regrasp offsets along and across the shaft plus perpendicular jaw orientations, reducing repeated full approaches to the same point. |
| RSI3 | Anchored grasp location to the measured head-to-shaft width transition rather than a fraction of visible object length, which varies under cropping. |
| RSI4 | Shifted contact farther along the observed straight shaft to make room for the finger body; expanded longitudinal local regrasp search. |
| L1 baseline | Reused the L0 RSI4 policy with the official L1 states and native scoring. |
| L2 baseline | Reused the L0 RSI4 policy with the official L2 states and native scoring. |

The retained scoring predicate checks correct-part gripper contact. Task-title handover completion is not inferred from that predicate.
