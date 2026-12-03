# Iteration notes

Historical notes describe the experiments at the time they were written. References to retained artifacts and untouched test states may predate later testing or cleanup. This code-only repository contains the selected final branches, not the referenced raw runs.

## .

Black-bowl task: state 0 development only; official obstacle_avoidance_L0 task 0.
Effective baseline: rsi1/series/RSI1/development/state_0, a normal completed rerun of unchanged B0.py (identical policy bytes). It failed scene identification at 0 steps. The GPU-OOM attempt under baseline/ is excluded from baseline comparison; completed does not mean task success.
RSI2: confidence filtering resolved stove/bowls/plate identities; bottle identity remained unresolved.
RSI3: select low-confidence perfume bottle jointly with observed white-box support; perception passed, downward CGN candidates all rejected.
RSI4: public RGB-D rim-pinch candidates; bowl physically lifted, high-camera verification failed.
RSI5: lower confidence only for held-object verification; verification still failed.
RSI6: verify after an 8cm probe lift, before high carry; pickup verified, carry endpoint IK failed.
RSI7: precheck approach/carry/place IK for each rim candidate, select a reachable landing-side grasp, reduce overhead height from obstacle-top+16cm to +12cm; retain probe-lift verification.
Final RSI7: valid episode, program_ok=true, native task_success=true, safe_task_success=true, any_violation=false, 953 controls, no finalization errors. Environment stopped when bowl-on-plate goal became true, before a separate open-and-retreat sequence.
Full artifacts retained per state; both videos verified decodable, 954 frames at20fps. One successful state0 run does not establish multi-layout robustness.
ROUND | controls | safe_task_success | forbidden_contact | policy_status
RSI1 | 0 | False | False | scene_identity_unresolved
RSI2 | 0 | False | False | scene_identity_unresolved
RSI3 | 0 | False | False | reachable_downward_grasp_unavailable
RSI4 | 626 | False | False | lift_unverified
RSI5 | 626 | False | False | lift_unverified
RSI6 | 626 | False | False | transport_failed
RSI7 | 953 | True | False | native_terminated

Development states1-9 extension (no heldout states10-49 evaluated):
RSI8: unchanged RSI7 policy evaluated across states1-9; see original per-state evidence.
RSI9: for bowls wider than the8cm gripper, always build explicit rim candidates even if CGN has reachable tilted candidates; states1/2 passed.
RSI10: retain lower-confidence bowl candidates and select by stove-support relation; state4 pickup was real but merged SAM mask with stove caused a false negative.
RSI11: preserve the above fixes; verify held-body RGB-D points in a motion-registered body region, excluding merged support geometry. Fixed policy passed ALL states1-9 with zero forbidden contacts. All runtime files and nine policy snapshots verified unchanged;18 videos decoded; no scoring or physical initial-state modification.
RSI11 steps: state1=941, state2=1095, state3=1074, state4=933, state5=949, state6=916, state7=1083, state8=1080, state9=1072.
These are development results, one run per state; not heldout/generalization results. Native goal termination can occur on supported placement before separate opening/retreat.
